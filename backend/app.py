from flask import Flask, jsonify, request, g
from flask_cors import CORS
import firebase_admin
from firebase_admin import credentials, firestore, auth
import os
import json
import math
from datetime import datetime, timezone, timedelta

try:
    import joblib
except ImportError:
    joblib = None

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": os.environ.get("SMARTCARE_ALLOWED_ORIGINS", "http://127.0.0.1:5500,http://localhost:5500,http://127.0.0.1:5501,http://localhost:5501").split(",")}})

# Firebase connection (keeps the existing Firestore collection and routes)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KEY_PATH = os.path.join(BASE_DIR, "serviceAccountKey.json")
MODEL_PATH = os.path.join(BASE_DIR, "hospital_model.pkl")

# Production: set FIREBASE_SERVICE_ACCOUNT_JSON as a Render environment
# variable containing the complete service-account JSON. Local development
# can continue using backend/serviceAccountKey.json (never commit that file).
if not firebase_admin._apps:
    service_account_json = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
    if service_account_json:
        try:
            cred = credentials.Certificate(json.loads(service_account_json))
        except (json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError("FIREBASE_SERVICE_ACCOUNT_JSON is not valid service-account JSON.") from exc
    elif os.path.isfile(KEY_PATH):
        cred = credentials.Certificate(KEY_PATH)
    else:
        raise RuntimeError("Firebase credentials missing. Set FIREBASE_SERVICE_ACCOUNT_JSON or add backend/serviceAccountKey.json locally.")
    firebase_admin.initialize_app(cred)

db = firestore.client()
hospital_collection = db.collection("hospitals")
print("Firebase Firestore connected successfully!")

# Load the trained Kaggle quality model if the file is present.
quality_artifact = None
if joblib is not None and os.path.isfile(MODEL_PATH):
    try:
        quality_artifact = joblib.load(MODEL_PATH)
        print("SmartCare hospital quality model loaded successfully!")
    except Exception as exc:
        print(f"WARNING: Could not load hospital_model.pkl: {exc}")
else:
    print("WARNING: hospital_model.pkl not found; recommendations will use live factors only.")

# Hospitals not updated within this period are placed after recently updated hospitals.
STALE_AFTER_DAYS = 7

def find_hospital(hospital_id):
    target = str(hospital_id)
    for doc in hospital_collection.stream():
        data = doc.to_dict() or {}
        stored_id = str(data.get("id", doc.id))
        if target == stored_id or target == str(doc.id):
            data.setdefault("id", stored_id)
            return doc, data
    return None, None

def get_review_summary(hospital_id):
    """Return the real average, count and newest review entries for a hospital."""
    try:
        docs = list(reviews_collection.where("hospital_id", "==", str(hospital_id)).stream())
        entries = []
        ratings = []
        for doc in docs:
            item = safe_doc(doc.to_dict())
            item["id"] = doc.id
            value = numeric(item.get("rating"), None)
            if value is not None and 1 <= value <= 5:
                ratings.append(value)
                entries.append(item)
        entries.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
        average = round(sum(ratings) / len(ratings), 2) if ratings else None
        return average, len(ratings), entries[:3]
    except Exception as exc:
        print(f"Review summary unavailable for hospital {hospital_id}: {exc}")
        return None, 0, []

def get_all_hospitals():
    hospitals = []
    for doc in hospital_collection.stream():
        data = doc.to_dict() or {}
        data.setdefault("id", str(doc.id))
        average, count, latest_reviews = get_review_summary(data["id"])
        data["average_rating"] = average
        data["review_count"] = count
        data["latest_reviews"] = latest_reviews
        hospitals.append(data)
    return hospitals

def parse_updated_at(value):
    if not value:
        return None
    if hasattr(value, "to_datetime"):
        value = value.to_datetime()
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)

def haversine_km(lat1, lon1, lat2, lon2):
    radius = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(a))

def numeric(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default

def get_quality_prediction(hospital):
    """Predict CMS-like historical quality rating from matching quality fields."""
    if not quality_artifact:
        return None
    model = quality_artifact.get("model")
    columns = quality_artifact.get("feature_columns", [])
    if model is None or not columns:
        return None

    # Map the fields that may exist on a SmartCare hospital record.
    source = dict(hospital)
    if "Emergency Services" not in source and "emergency" in source:
        source["Emergency Services"] = "Yes" if source["emergency"] else "No"

    row = {}
    provided_quality_fields = 0
    for col in columns:
        value = source.get(col)
        if value is not None and str(value).strip() != "":
            provided_quality_fields += 1
            row[col] = str(value)
        else:
            row[col] = "Unknown"

    # Avoid presenting a fabricated-looking prediction when none of the
    # model's quality indicators are supplied for a new local hospital.
    if provided_quality_fields == 0:
        return None

    import pandas as pd
    frame = pd.DataFrame([row], columns=columns)
    try:
        prediction = float(model.predict(frame)[0])
        return max(1.0, min(5.0, prediction))
    except Exception as exc:
        print(f"Quality prediction skipped for {hospital.get('name', 'hospital')}: {exc}")
        return None

def review_score(hospital):
    rating = hospital.get("average_rating")
    if rating is None:
        rating = hospital.get("review_average", hospital.get("rating"))
    if rating is not None:
        return max(0.0, min(5.0, numeric(rating))) / 5.0 * 100.0
    return 0.0

def availability_score(hospital, mode):
    beds = max(0.0, numeric(hospital.get("available_beds", hospital.get("beds", 0))))
    icu = max(0.0, numeric(hospital.get("icu_beds", hospital.get("icu", 0))))
    doctors = max(0.0, numeric(hospital.get("doctors", 0)))
    # A bounded, transparent score; no claim that this is a clinical capacity model.
    if mode == "emergency":
        return min(100.0, (min(beds, 20) / 20 * 65) + (min(icu, 10) / 10 * 35))
    return min(100.0, (min(doctors, 20) / 20 * 50) + (min(beds, 20) / 20 * 50))

def recency_details(hospital, now):
    updated = parse_updated_at(hospital.get("updated_at"))
    if updated is None:
        return False, None
    age_days = max(0.0, (now - updated).total_seconds() / 86400.0)
    return age_days <= STALE_AFTER_DAYS, age_days

def recommendation_payload(hospital, user_lat, user_lng, mode, specialty, now):
    h = dict(hospital)
    hlat = numeric(h.get("lat", h.get("latitude")), None)
    hlng = numeric(h.get("lng", h.get("longitude")), None)
    distance = None
    if hlat is not None and hlng is not None:
        distance = haversine_km(user_lat, user_lng, hlat, hlng)

    # Distance score falls linearly to zero at 50 km.
    distance_points = 0.0 if distance is None else max(0.0, 100.0 * (1.0 - distance / 50.0))
    availability_points = availability_score(h, mode)
    reviews_points = review_score(h)
    quality_rating = get_quality_prediction(h)
    quality_points = (quality_rating / 5.0 * 100.0) if quality_rating is not None else 50.0
    fresh, age_days = recency_details(h, now)

    if mode == "emergency":
        weights = {"distance": 0.30, "availability": 0.40, "reviews": 0.10, "quality": 0.10, "recency": 0.10}
    else:
        weights = {"distance": 0.25, "availability": 0.20, "reviews": 0.20, "quality": 0.20, "recency": 0.15}

    specialty_match = True
    if mode == "opd" and specialty:
        specialties = h.get("specialties", [])
        if isinstance(specialties, str):
            specialties = [x.strip() for x in specialties.split(",")]
        specialty_match = any(str(s).casefold() == specialty.casefold() for s in specialties)
        if not specialty_match:
            return None

    score = (
        distance_points * weights["distance"]
        + availability_points * weights["availability"]
        + reviews_points * weights["reviews"]
        + quality_points * weights["quality"]
        + (100.0 if fresh else 0.0) * weights["recency"]
    )

    h["distance_km"] = round(distance, 2) if distance is not None else None
    h["predicted_quality_rating"] = round(quality_rating, 2) if quality_rating is not None else None
    h["review_average"] = h.get("average_rating")
    h["review_count"] = int(h.get("review_count", 0) or 0)
    h["recommendation_score"] = round(score, 2)
    h["data_is_recent"] = fresh
    h["update_age_days"] = round(age_days, 1) if age_days is not None else None
    h["recommendation_note"] = (
        "Recently updated hospital information."
        if fresh else "Outdated or missing update timestamp; ranked after recently updated hospitals."
    )
    h["specialty_match"] = specialty_match
    return h


# --- Authentication and authorization ---
users_collection = db.collection("users")
doctors_collection = db.collection("doctors")
reviews_collection = db.collection("reviews")
appointments_collection = db.collection("appointments")

def api_error(message, status=400):
    return jsonify({"success": False, "error": message}), status

def current_user(required=True, allow_missing=False):
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        if required:
            raise PermissionError("A valid Firebase login is required.")
        return None
    try:
        decoded = auth.verify_id_token(header.split(" ", 1)[1])
        uid = decoded["uid"]
        snap = users_collection.document(uid).get()
        profile = snap.to_dict() if snap.exists else None
        if not profile and not allow_missing:
            raise PermissionError("User profile is not registered. Please create your profile first.")
        profile = profile or {"role": "patient", "active": True, "email": decoded.get("email", "")}
        if profile.get("active", True) is False:
            raise PermissionError("This account is disabled.")
        return {**profile, "uid": uid, "email": decoded.get("email", profile.get("email", ""))}
    except PermissionError:
        raise
    except Exception:
        raise PermissionError("Firebase login expired or invalid. Please sign in again.")

def require_roles(*roles):
    def decorator(fn):
        from functools import wraps
        @wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                user = current_user()
                if user.get("role") not in roles:
                    return api_error("You do not have permission for this action.", 403)
                g.user = user
                return fn(*args, **kwargs)
            except PermissionError as exc:
                return api_error(str(exc), 401)
        return wrapper
    return decorator

def require_hospital_access(hospital_id):
    user = g.user
    if user.get("role") == "admin":
        return True
    return user.get("role") == "staff" and str(user.get("hospital_id")) == str(hospital_id)

def safe_doc(data):
    return {k: v for k, v in (data or {}).items() if not k.startswith("_")}

@app.route("/api/auth/bootstrap-admin", methods=["POST"])
def bootstrap_admin():
    # One-time safe bootstrap: only the UID explicitly configured by the project owner can become admin.
    expected_uid = os.environ.get("SMARTCARE_ADMIN_UID", "").strip()
    if not expected_uid:
        return api_error("Set SMARTCARE_ADMIN_UID in the backend environment before admin setup.", 503)
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        return api_error("Firebase login is required.", 401)
    try:
        decoded = auth.verify_id_token(header.split(" ", 1)[1])
        if decoded.get("uid") != expected_uid:
            return api_error("This account is not the configured main administrator.", 403)
        uid = decoded["uid"]
        profile = {"uid": uid, "email": decoded.get("email", ""), "name": str((request.get_json(silent=True) or {}).get("name", "Main Admin"))[:100],
                   "role": "admin", "active": True, "created_at": datetime.now(timezone.utc).isoformat()}
        users_collection.document(uid).set(profile, merge=True)
        return jsonify({"success": True, "profile": profile})
    except Exception:
        return api_error("Could not verify Firebase account.", 401)

@app.route("/api/auth/profile", methods=["GET", "POST"])
def auth_profile():
    try:
        user = current_user(allow_missing=(request.method == "POST"))
    except PermissionError as exc:
        return api_error(str(exc), 401)
    ref = users_collection.document(user["uid"])
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        # Patients may create/update their own basic profile; role is never accepted from client.
        existing = ref.get().to_dict() or {}
        role = existing.get("role", "patient")
        if role not in ("patient", "staff", "admin"):
            role = "patient"
        profile = {"uid": user["uid"], "email": user.get("email", ""),
                   "name": str(body.get("name", existing.get("name", "")))[:100],
                   "role": role, "active": existing.get("active", True),
                   "created_at": existing.get("created_at", datetime.now(timezone.utc).isoformat()),
                   "updated_at": datetime.now(timezone.utc).isoformat()}
        if role == "staff": profile["hospital_id"] = existing.get("hospital_id")
        ref.set(profile, merge=True)
        return jsonify({"success": True, "profile": profile})
    return jsonify({"success": True, "profile": user})

@app.route("/api/admin/staff", methods=["POST", "GET", "DELETE"])
@require_roles("admin")
def manage_staff():
    if request.method == "GET":
        items = []
        hospital_names = {str(h.get("id")): h.get("name", "Hospital") for h in get_all_hospitals()}
        for snap in users_collection.where("role", "==", "staff").stream():
            item = safe_doc(snap.to_dict())
            item["hospital_name"] = hospital_names.get(str(item.get("hospital_id")), "Hospital unavailable")
            items.append(item)
        return jsonify({"success": True, "staff": items})
    if request.method == "DELETE":
        body = request.get_json(silent=True) or {}
        uid = str(body.get("uid", "")).strip()
        if not uid:
            return api_error("Staff UID is required.")
        ref = users_collection.document(uid)
        snap = ref.get()
        if not snap.exists or (snap.to_dict() or {}).get("role") != "staff":
            return api_error("Staff account not found.", 404)
        try:
            auth.update_user(uid, disabled=True)
        except auth.UserNotFoundError:
            pass
        ref.set({"active": False, "disabled_at": datetime.now(timezone.utc).isoformat()}, merge=True)
        return jsonify({"success": True, "message": "Staff account deactivated."})
    body = request.get_json(silent=True) or {}
    email = str(body.get("email", "")).strip().lower()
    password = str(body.get("password", ""))
    name = str(body.get("name", "")).strip()
    hospital_id = str(body.get("hospital_id", "")).strip()
    if not email or not name or not hospital_id or len(password) < 8:
        return api_error("name, email, hospital_id and a password of at least 8 characters are required.")
    _, hospital = find_hospital(hospital_id)
    if not hospital:
        return api_error("Assigned hospital was not found.", 404)
    try:
        fb_user = auth.create_user(email=email, password=password, display_name=name)
        profile = {"uid": fb_user.uid, "email": email, "name": name, "role": "staff",
                   "hospital_id": hospital_id, "active": True,
                   "created_at": datetime.now(timezone.utc).isoformat()}
        users_collection.document(fb_user.uid).set(profile)
        return jsonify({"success": True, "staff": profile}), 201
    except Exception as exc:
        return api_error(f"Could not create staff account: {str(exc)}", 400)


@app.route("/api/admin/summary", methods=["GET"])
@require_roles("admin")
def admin_summary():
    """Live dashboard totals sourced from Firestore, not browser localStorage."""
    staff_count = sum(1 for d in users_collection.where("role", "==", "staff").stream() if (d.to_dict() or {}).get("active", True))
    patient_count = sum(1 for d in users_collection.where("role", "==", "patient").stream() if (d.to_dict() or {}).get("active", True))
    appointment_count = sum(1 for _ in appointments_collection.stream())
    review_count = sum(1 for _ in reviews_collection.stream())
    hospital_count = sum(1 for _ in hospital_collection.stream())
    doctor_count = sum(1 for _ in doctors_collection.stream())
    return jsonify({"success": True, "summary": {"hospitals": hospital_count, "staff": staff_count, "patients": patient_count, "appointments": appointment_count, "reviews": review_count, "doctors": doctor_count}})

@app.route("/api/admin/admins", methods=["GET"])
@require_roles("admin")
def manage_admins():
    # Additional administrator creation is intentionally disabled for now.
    admins = []
    for snap in users_collection.where("role", "==", "admin").stream():
        item = safe_doc(snap.to_dict())
        item.setdefault("uid", snap.id)
        admins.append(item)
    admins.sort(key=lambda item: str(item.get("created_at", "")))
    return jsonify({"success": True, "admins": admins})

@app.route("/api/doctors", methods=["GET", "POST"])
def doctors_api():
    if request.method == "GET":
        hospital_id = request.args.get("hospital_id")
        query = doctors_collection.where("hospital_id", "==", str(hospital_id)) if hospital_id else None
        docs = query.stream() if query else doctors_collection.stream()
        return jsonify({"success": True, "doctors": [{"id": d.id, **safe_doc(d.to_dict())} for d in docs]})
    try:
        user = current_user()
    except PermissionError as exc:
        return api_error(str(exc), 401)
    if user.get("role") not in ("staff", "admin"):
        return api_error("Only hospital staff or admin can add doctors.", 403)
    body = request.get_json(silent=True) or {}
    hospital_id = str(body.get("hospital_id", user.get("hospital_id", "")))
    if user.get("role") == "staff" and hospital_id != str(user.get("hospital_id")):
        return api_error("Staff can manage doctors only for their assigned hospital.", 403)
    _, hospital = find_hospital(hospital_id)
    if not hospital: return api_error("Hospital not found.", 404)
    required = ["name", "specialty"]
    if any(not str(body.get(k, "")).strip() for k in required): return api_error("Doctor name and specialty are required.")
    try:
        experience = max(0, int(body.get("experience", 0)))
    except (TypeError, ValueError):
        return api_error("Experience must be a number.")
    data = {"hospital_id": hospital_id, "name": str(body["name"]).strip(),
            "specialty": str(body["specialty"]).strip(),
            "qualification": str(body.get("qualification", "")).strip(),
            "experience": experience,
            "timings": str(body.get("timings", "")).strip(),
            "available": bool(body.get("available", True)),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat()}
    ref = doctors_collection.document(); ref.set(data)
    return jsonify({"success": True, "doctor": {"id": ref.id, **data}}), 201

@app.route("/api/doctors/<string:doctor_id>", methods=["PUT", "DELETE"])
@require_roles("staff", "admin")
def doctor_detail(doctor_id):
    ref = doctors_collection.document(doctor_id); snap = ref.get()
    if not snap.exists: return api_error("Doctor not found.", 404)
    old = snap.to_dict() or {}; hospital_id = str(old.get("hospital_id", ""))
    if not require_hospital_access(hospital_id): return api_error("You cannot modify doctors at another hospital.", 403)
    if request.method == "DELETE":
        ref.delete(); return jsonify({"success": True, "message": "Doctor deleted."})
    body = request.get_json(silent=True) or {}
    allowed = {k: body[k] for k in ("name", "specialty", "qualification", "experience", "timings", "available") if k in body}
    if "experience" in allowed:
        try: allowed["experience"] = max(0, int(allowed["experience"]))
        except (TypeError, ValueError): return api_error("Experience must be a number.")
    allowed["updated_at"] = datetime.now(timezone.utc).isoformat(); ref.update(allowed)
    return jsonify({"success": True, "doctor": {"id": doctor_id, **old, **allowed}})

@app.route("/api/reviews", methods=["GET", "POST"])
def reviews_api():
    if request.method == "GET":
        hospital_id = request.args.get("hospital_id")
        try:
            viewer = current_user()
            if viewer.get("role") == "staff":
                assigned = str(viewer.get("hospital_id", ""))
                if hospital_id and str(hospital_id) != assigned: return api_error("You can view reviews only for your assigned hospital.", 403)
                hospital_id = assigned
            elif viewer.get("role") == "admin":
                if not hospital_id:
                    docs = reviews_collection.stream()
                    return jsonify({"success": True, "reviews": [{"id": d.id, **safe_doc(d.to_dict())} for d in docs]})
            elif not hospital_id:
                return api_error("Specify a hospital_id to view public hospital reviews.", 400)
        except PermissionError:
            if not hospital_id: return api_error("Specify a hospital_id to view public hospital reviews.", 400)
        docs = reviews_collection.where("hospital_id", "==", str(hospital_id)).stream()
        return jsonify({"success": True, "reviews": [{"id": d.id, **safe_doc(d.to_dict())} for d in docs]})
    try: user = current_user()
    except PermissionError as exc: return api_error(str(exc), 401)
    if user.get("role") != "patient": return api_error("Only patients can submit reviews.", 403)
    body = request.get_json(silent=True) or {}; hospital_id = str(body.get("hospital_id", ""))
    try: rating = int(body.get("rating"))
    except (TypeError, ValueError): return api_error("Rating must be between 1 and 5.")
    if not 1 <= rating <= 5: return api_error("Rating must be between 1 and 5.")
    _, hospital = find_hospital(hospital_id)
    if not hospital: return api_error("Hospital not found.", 404)
    # One review per authenticated patient per hospital; patient cannot overwrite another user's review.
    existing = list(reviews_collection.where("hospital_id", "==", hospital_id).where("patient_uid", "==", user["uid"]).limit(1).stream())
    if existing: return api_error("You have already reviewed this hospital.", 409)
    data = {"hospital_id": hospital_id, "patient_uid": user["uid"],
            "patient_name": str(user.get("name", "Patient"))[:100], "rating": rating,
            "comment": str(body.get("comment", "")).strip()[:1000],
            "created_at": datetime.now(timezone.utc).isoformat()}
    ref = reviews_collection.document(); ref.set(data)
    return jsonify({"success": True, "review": {"id": ref.id, **data}}), 201

@app.route("/api/appointments", methods=["GET", "POST"])
def appointments_api():
    try: user = current_user()
    except PermissionError as exc: return api_error(str(exc), 401)
    if request.method == "GET":
        if user.get("role") == "patient":
            query = appointments_collection.where("patient_uid", "==", user["uid"])
        elif user.get("role") == "staff":
            query = appointments_collection.where("hospital_id", "==", str(user.get("hospital_id")))
        elif user.get("role") == "admin": query = appointments_collection
        else: return api_error("Not authorized.", 403)
        return jsonify({"success": True, "appointments": [{"id": d.id, **safe_doc(d.to_dict())} for d in query.stream()]})
    if user.get("role") != "patient": return api_error("Only patients can book appointments.", 403)
    body = request.get_json(silent=True) or {}; hospital_id = str(body.get("hospital_id", "")); doctor_id = str(body.get("doctor_id", ""))
    _, hospital = find_hospital(hospital_id)
    doctor_snap = doctors_collection.document(doctor_id).get() if doctor_id else None
    if not hospital or not doctor_snap or not doctor_snap.exists: return api_error("Select a valid hospital and doctor.")
    doctor = doctor_snap.to_dict() or {}
    if str(doctor.get("hospital_id")) != hospital_id: return api_error("Selected doctor does not belong to this hospital.", 400)
    appointment_date = str(body.get("appointment_date", ""))
    appointment_time = str(body.get("appointment_time", ""))
    if not appointment_date or not appointment_time:
        return api_error("Appointment date and time are required.")
    try:
        if datetime.strptime(appointment_date, "%Y-%m-%d").date() < datetime.now().date():
            return api_error("Appointment date cannot be in the past.")
    except ValueError:
        return api_error("Appointment date must use YYYY-MM-DD format.")
    if doctor.get("available") is False:
        return api_error("This doctor is currently unavailable.", 409)
    data = {"patient_uid": user["uid"], "patient_name": str(user.get("name", "Patient")),
            "patient_email": user.get("email", ""), "hospital_id": hospital_id,
            "hospital_name": hospital.get("name", ""), "doctor_id": doctor_id,
            "doctor_name": doctor.get("name", ""), "specialty": doctor.get("specialty", ""),
            "appointment_date": str(body.get("appointment_date", "")),
            "appointment_time": str(body.get("appointment_time", "")),
            "reason": str(body.get("reason", "")).strip()[:1000], "status": "pending",
            "created_at": datetime.now(timezone.utc).isoformat()}
    ref = appointments_collection.document(); ref.set(data)
    return jsonify({"success": True, "appointment": {"id": ref.id, **data}}), 201

@app.route("/api/appointments/<string:appointment_id>", methods=["PATCH"])
@require_roles("staff")
def update_appointment(appointment_id):
    ref = appointments_collection.document(appointment_id); snap = ref.get()
    if not snap.exists: return api_error("Appointment not found.", 404)
    data = snap.to_dict() or {}; hospital_id = str(data.get("hospital_id", ""))
    if not require_hospital_access(hospital_id): return api_error("You cannot update appointments for another hospital.", 403)
    status = str((request.get_json(silent=True) or {}).get("status", "")).strip().lower()
    current_status = str(data.get("status", "pending")).strip().lower()
    if status not in ("confirmed", "cancelled", "completed"):
        return api_error("Invalid appointment status.")
    if current_status in ("completed", "cancelled"):
        return api_error("This appointment is already closed and cannot be changed.", 409)
    if current_status == "pending" and status == "completed":
        return api_error("Confirm the appointment before marking it completed.", 409)
    ref.update({"status": status, "updated_at": datetime.now(timezone.utc).isoformat()})
    return jsonify({"success": True, "status": status})


# GET all hospitals
@app.route("/api/hospitals", methods=["GET"])
def get_hospitals():
    hospital_list = get_all_hospitals()
    return jsonify({"success": True, "count": len(hospital_list), "hospitals": hospital_list})

# GET one hospital
@app.route("/api/hospitals/<string:hospital_id>", methods=["GET"])
def get_hospital(hospital_id):
    doc, hospital = find_hospital(hospital_id)
    if not hospital:
        return jsonify({"error": "Hospital not found"}), 404
    return jsonify(hospital)

# ADD hospital
@app.route("/api/hospitals", methods=["POST"])
@require_roles("admin")
def add_hospital():
    data = request.get_json(silent=True) or {}
    for field in ["id", "name", "address"]:
        if field not in data or data[field] in ("", None):
            return jsonify({"success": False, "error": f"{field} is required"}), 400
    doc, existing = find_hospital(data["id"])
    if existing:
        return jsonify({"success": False, "error": "Hospital already exists"}), 409
    try:
        data["id"] = str(data["id"])
        data["available_beds"] = int(data.get("beds", data.get("available_beds", 0)))
        data["icu_beds"] = int(data.get("icu", data.get("icu_beds", 0)))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Bed counts must be numbers"}), 400
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    hospital_collection.document(data["id"]).set(data)
    return jsonify({"success": True, "message": "Hospital added successfully", "hospital": data}), 201

# UPDATE hospital
@app.route("/api/hospitals/<string:hospital_id>", methods=["PUT"])
@require_roles("admin", "staff")
def update_hospital(hospital_id):
    if not require_hospital_access(hospital_id):
        return api_error("Staff can update only their assigned hospital.", 403)
    data = request.get_json(silent=True) or {}
    doc, existing = find_hospital(hospital_id)
    if not existing:
        return jsonify({"success": False, "error": "Hospital not found"}), 404
    # Do not allow a staff request to reassign or rename the hospital identity.
    data.pop("id", None)
    data.pop("hospital_id", None)
    updated = {**existing, **data}
    updated["id"] = str(hospital_id)
    try:
        updated["available_beds"] = int(updated.get("beds", updated.get("available_beds", 0)))
        updated["icu_beds"] = int(updated.get("icu", updated.get("icu_beds", 0)))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Bed counts must be numbers"}), 400
    updated["updated_at"] = datetime.now(timezone.utc).isoformat()
    doc.reference.set(updated)
    return jsonify({"success": True, "message": "Hospital updated successfully", "hospital": updated})

# DELETE hospital
@app.route("/api/hospitals/<string:hospital_id>", methods=["DELETE"])
@require_roles("admin")
def delete_hospital(hospital_id):
    doc, hospital = find_hospital(hospital_id)
    if not hospital:
        return jsonify({"success": False, "error": "Hospital not found"}), 404
    doc.reference.delete()
    return jsonify({"success": True, "message": "Hospital deleted successfully"})

# Emergency hospitals (existing route)
@app.route("/api/emergency", methods=["GET"])
def emergency_hospitals():
    result = [h for h in get_all_hospitals() if h.get("emergency") is True]
    return jsonify({"success": True, "hospitals": result})

# AI-assisted real-time recommendations
# Example: /api/recommendations?lat=12.97&lng=77.59&mode=emergency
# OPD example: /api/recommendations?lat=12.97&lng=77.59&mode=opd&specialty=Cardiology
@app.route("/api/recommendations", methods=["GET"])
def get_recommendations():
    try:
        user_lat = float(request.args.get("lat"))
        user_lng = float(request.args.get("lng"))
    except (TypeError, ValueError):
        return jsonify({"success": False, "error": "Provide valid lat and lng query parameters."}), 400
    if not (-90 <= user_lat <= 90 and -180 <= user_lng <= 180):
        return jsonify({"success": False, "error": "Latitude or longitude is out of range."}), 400

    mode = request.args.get("mode", "emergency").strip().lower()
    if mode not in ("emergency", "opd"):
        return jsonify({"success": False, "error": "mode must be emergency or opd."}), 400
    specialty = request.args.get("specialty", "").strip()
    now = datetime.now(timezone.utc)

    hospitals = get_all_hospitals()
    if mode == "emergency":
        hospitals = [h for h in hospitals if h.get("emergency") is True]

    ranked = []
    for hospital in hospitals:
        item = recommendation_payload(hospital, user_lat, user_lng, mode, specialty, now)
        if item is not None:
            ranked.append(item)

    # Freshly updated hospitals always appear before stale/missing-update hospitals.
    ranked.sort(key=lambda h: (
        not h["data_is_recent"],
        -h["recommendation_score"],
        h["distance_km"] if h["distance_km"] is not None else float("inf")
    ))

    return jsonify({
        "success": True,
        "mode": mode,
        "count": len(ranked),
        "model_loaded": quality_artifact is not None,
        "stale_after_days": STALE_AFTER_DAYS,
        "hospitals": ranked
    })

# Health check
@app.route("/api/health")
def health():
    return jsonify({
        "status": "healthy",
        "message": "Firebase API is working",
        "quality_model_loaded": quality_artifact is not None
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", debug=os.environ.get("SMARTCARE_DEBUG", "0") == "1", port=int(os.environ.get("PORT", "5000")))
