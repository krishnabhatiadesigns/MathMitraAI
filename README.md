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
- Added authenticated per-line OCR transcription with editable LaTeX, KaTeX
  previews, bounding boxes, and conservative symbolic step verification.
- Added Socratic hint levels, SymPy-checked topic examples, confidence capture,
  and a persisted student Bug Bank.
- Added routed learning and teacher workspaces, topic-level class summaries,
  misconception-pattern tiles, and a code-checked remedial worksheet flow.
- Expanded the prototype question chain to 32 uniquely identified items with
  difficulty and misconception tags; answer checks pass, but educator review
  remains pending.

This is a working prototype foundation, not a complete learning product.
A synthetic-only misconception classifier, Groq tutor, student persistence,
teacher class progress/intervention workflows and demo dashboards are
implemented. Real teacher-labeled ML evidence and human-reviewed curriculum
coverage remain pending. The curriculum profiles and question bank are
prototype examples, not claims of official syllabus coverage.
OCR exact-match performance on real handwritten work has not been measured;
the generated-image OCR test uses a mocked provider and is not an accuracy
claim. Question answer keys have programmatic checks, but the question bank is
explicitly marked pending educator review.

Dataset integration is reproducible through `ml/dataset_ingestion.py`.
Local GSM8K, CROHME23, MathWriting and DrawEduMath manifests are indexed for
reasoning or OCR evidence. The supplied CoLearn archive adds 692 Math
question/solution records with paired image references; these are not
misconception labels or verified answer ground truth. The downloaded nanote
text set is expression data only. DrawEduMath model predictions and external
answers are not teacher misconception labels. The separate CoLearn Hugging
Face repository is gated, and MAP requires Kaggle authorization.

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
