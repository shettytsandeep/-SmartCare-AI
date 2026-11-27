# SMARTCARE AI

## Project layout
- `frontend/index.html` — browser application
- `backend/app.py` — Flask API
- `backend/requirements.txt` — Python dependencies
- `backend/hospital_model.pkl` — trained quality model

## Local run
1. Keep your Firebase Admin service-account file at `backend/serviceAccountKey.json`. Never commit it.
2. Open a terminal in `backend`.
3. Install dependencies: `python -m pip install -r requirements.txt`
4. Start API: `python app.py`
5. Open `frontend/index.html` using VS Code Live Server (port 5500 is allowed by default CORS).

## Security notes
- Do not commit `serviceAccountKey.json` or `.env`.
- Admin bootstrap requires `SMARTCARE_ADMIN_UID` to be set to the main administrator's Firebase Auth UID before using the bootstrap flow.
- Staff authorization is checked by the Flask backend against the Firestore user profile and assigned `hospital_id`.
- Hospital availability is displayed as reported data. Verify it with hospitals before real-world clinical use.

## Current implementation
Firebase Authentication and Firestore; hospital directory; doctor management; patient appointment requests; staff appointment status updates; patient reviews; review aggregates and latest feedback on hospital cards; hospital recommendations with distance, availability, reviews, quality model output when compatible fields exist, and update freshness.

This package has passed static Python compilation and JavaScript syntax checks. Live Firebase workflows still need to be tested in the user's environment.
