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
- SetFit misconception-classifier training and API inference, explicitly marked
  experimental because the current examples are synthetic only.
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
  Uni-MuMER 3B is the only OCR engine and runs in a separate local service.
- Added Socratic hint levels, SymPy-checked topic examples, confidence capture,
  and a persisted student Bug Bank.
- Added routed learning and teacher workspaces, topic-level class summaries,
  misconception-pattern tiles, and a code-checked remedial worksheet flow.
- Expanded the prototype question chain to 32 uniquely identified items with
  difficulty and misconception tags; answer checks pass, but educator review
  remains pending.

This is a working prototype foundation, not a complete learning product.
The misconception API can use a SetFit model trained on synthetic demonstration
examples; it is not validated on student responses. Run the
[Colab training and evaluation notebook](ml/training/setfit_misconception_training_colab.ipynb)
to train and evaluate the synthetic demo model. SymPy checks supported
mathematical transformations, and the optional Groq-hosted LLM provides
Socratic hints; neither replaces educator review. Student persistence, teacher
class progress/intervention workflows and demo dashboards are implemented.
Real teacher-labeled ML evidence and human-reviewed curriculum coverage remain
pending. The curriculum profiles and question bank are prototype examples, not
claims of official syllabus coverage.
Uni-MuMER 3B was evaluated on a fixed 100-image CROHME/MathWriting test sample.
It scored 0/100 exact LaTeX-string matches (CER 0.7882), or 33/100 exact
matches (CER 0.2016) after removing whitespace and one outer `$` pair. This
small public-data result is not representative accuracy evidence. OCR
transcriptions still require learner confirmation. Question answer keys have
programmatic checks, but the question bank is explicitly marked pending
educator review.

Dataset integration is reproducible through `ml/dataset_ingestion.py`.
Local GSM8K, CROHME23, MathWriting and DrawEduMath manifests are indexed for
reasoning or OCR evidence. The supplied CoLearn archive has a 692-row Math
index and a 1,000-row STEM index (Math, Physics, Chemistry), with paired image
references. Exploratory text-only solution retrieval and Bloom-metadata
classification results are documented in `docs/dataset_integration.md`; these
are not verified answer ground truth, misconception labels, or measures of
reasoning quality. The downloaded nanote text set is expression data only.
DrawEduMath model predictions and external answers are not teacher
misconception labels. The separate CoLearn Hugging Face repository is gated,
and MAP requires Kaggle authorization.
The competition `root_code` classifier is available only as a separate,
teacher-only experimental preview; its labels are unverified and it is not the
live diagnostic classifier.

## Run locally

### Backend

```powershell
cd backend
if (-not (Test-Path ..\.env)) { Copy-Item ..\.env.example ..\.env }
# Keep the local .env file private; it is ignored by Git.
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

The API is available at `http://127.0.0.1:8000`; interactive API documentation
is at `http://127.0.0.1:8000/docs`.

The backend's SetFit dependency is installed with `requirements.txt`. SetFit
downloads its small pretrained sentence encoder the first time you train; for
the current tiny synthetic demo, run training in Google Colab rather than on a
low-power device. The API returns `insufficient evidence` until the model is
available at `ml/artifacts/setfit_misconception_classifier`.

### Uni-MuMER 3B OCR service

The OCR service downloads the public Uni-MuMER 3B checkpoint on first start.
Use a CUDA GPU with at least 12 GiB of VRAM (tested on a Colab T4). The
checkpoint is about 8.1 GB. Start the service from the workspace root:

```powershell
py -3.12 -m venv .venv-unimumer
.\.venv-unimumer\Scripts\Activate.ps1
python -m pip install -r backend\requirements-unimumer.txt
$env:UNIMUMER_MODEL_ID="phxember/Uni-MuMER-Qwen2.5-VL-3B"
python -m uvicorn backend.unimumer_service.app:app --host 127.0.0.1 --port 8002
```

Keep the service bound to localhost. The backend calls
`UNIMUMER_OCR_URL` (default `http://127.0.0.1:8002/recognize`); image data is
processed in memory. Start the service in a separate terminal before using
OCR. See the [Colab OCR benchmark](ml/colab_unimumer_ocr_benchmark.ipynb) for
the reproducible held-out evaluation.

For a demo using Colab instead of a GPU server, open and run
[`ml/colab_unimumer_ocr_api.ipynb`](ml/colab_unimumer_ocr_api.ipynb) with a GPU
runtime. Set its temporary HTTPS URL as `UNIMUMER_OCR_URL` and its generated
key as `UNIMUMER_OCR_API_KEY` in the backend host's environment. Keep the
runtime connected; its URL changes after restart and Colab may disconnect.
The frontend must call the MathMitra backend, not the Colab tunnel directly.
This setup is for demos, not always-on production use.

Run backend tests from the workspace root:

```powershell
python -m pytest backend\tests ml
```

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

Vite proxies `/api` requests to the local FastAPI server.

Run frontend checks from `frontend`:

```powershell
npm test -- --run
npm run build
```

For production, set `MATHMITRA_ENV=production` and provide a unique
`MATHMITRA_SECRET_KEY` with at least 32 characters through the deployment
platform's secret manager. Do not copy a development secret into production.

## Day 1 validation status

- Backend suite: **74 passed, 0 failed, 0 skipped**.
- Frontend production build: **passed**.
- Frontend tests: **3 passed, 0 failed**.
- SymPy conformance benchmark: **16/16 statuses matched** in a 16-case curated
  set; this is not real-student or OCR-transcribed performance.
- Uni-MuMER 3B formula sample: **33/100 formatting-insensitive exact matches**,
  CER **0.2016** on a small bounded sample; strict LaTeX-string exact match was
  0/100 (CER 0.7882).

## Remaining work

### External evidence and approval

- Collect genuine, permission-confirmed, de-identified Class 6-8 student
  solutions and teacher-reviewed misconception labels.
- Obtain a compatible real-handwriting OCR dataset with independently reviewed
  line-level transcriptions, not only PDF text files or weak page-line
  alignments.
- Validate the question bank and curriculum mappings with qualified educators,
  and publish an explicit review status for all added content.
- Do not present synthetic, weakly aligned or unverified labels as real
  student accuracy until an independent review and holdout exist.

### OCR and AI evaluation

- Fine-tune or benchmark OCR using a GPU runtime after line crops and reference
  LaTeX/text have been manually verified.
- Measure line-level exact match and character error rate on genuine
  handwritten solutions.
- Finish the PDF weak-supervision workflow only as an experimental baseline;
  it is not verified training data.
- Run end-to-end OCR, transcription confirmation, SymPy verification and
  misconception analysis on real reviewed handwriting.

### ML and product validation

- Replace or supplement the synthetic misconception training labels with
  teacher-reviewed, learner-/question-disjoint data.
- Complete grouped backbones and cross-validation, including abstention
  thresholds and class-aware metrics.
- Finish independent SymPy and OCR regressions in CI.
- Validate deployment configuration, secrets, database migrations, startup
  commands and repeatable browser workflows.
- Add final demo walkthrough, data-privacy disclosure and competition
  presentation evidence.
