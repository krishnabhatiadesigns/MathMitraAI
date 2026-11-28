# MathMitra

MathMitra is a mathematics learning platform prototype focused on diagnosing
learning needs and guiding students toward conceptual understanding.

## Current milestone

The initial foundation includes:

- A React + TypeScript + Vite frontend.
- A FastAPI backend with health and curriculum-profile endpoints.
- A structured curriculum-profile seed that distinguishes available metadata
  from curriculum content that has not yet been reviewed or implemented.
- A prototype fractions knowledge graph with prerequisites.
- A transparent adaptive assessment that can route a missed target question
  to a prerequisite concept.
- Student-facing diagnostic demo results and prerequisite recommendations.
- Synthetic misconception dataset with Decision Tree and Random Forest
  comparison, held-out evaluation, joblib export, and uncertainty-aware API
  inference.
- Groq tutor integration with reviewed offline fallback, targeted practice,
  visual fraction explanation, and honest unavailable-video messaging.
- SQLite persistence for users and assessment history.
- Secure PBKDF2-SHA256 password hashing and signed bearer tokens.
- Student registration, login, protected profile access, and dashboard APIs.
- Backend smoke tests for the API.
- Role-aware React teacher dashboard connected to registered account data.
- Added algebra concept and linear-equation prototype content.
- Added teacher class creation and student enrollment APIs.
- Added international concept mappings, class progress and teacher interventions.
- Added Apify-backed YouTube companion search with valid embed IDs, compatibility
  ranking and cached unverified results.
- Added Tesseract OCR upload checking for solution photos and screenshots.

This is a working prototype foundation, not a complete learning product.
A trained synthetic misconception prototype, Groq tutor, student persistence,
teacher role protection and demo dashboards are implemented. Real validated
curriculum coverage, full teacher class operations and curated videos remain
pending. The curriculum profiles and question bank are prototype examples,
not claims of official syllabus coverage.

## Run locally

### Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

The API is available at `http://127.0.0.1:8000`; interactive API documentation
is at `http://127.0.0.1:8000/docs`.

Run backend tests from the workspace root:

```powershell
python -m pytest backend\tests
```

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Vite proxies `/api` requests to the local FastAPI server.

## Next milestone
Expand reviewed question content and real, consented/approved-labelled
response data, then validate misconception predictions before any educational
use.
