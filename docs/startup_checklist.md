# MathMitra Day 2 Startup Checklist

Run commands from the workspace root unless a command explicitly changes
directory.

## Prerequisites

- Windows with Python 3.13 for the FastAPI/backend environment.
- Python 3.12 x64 and a CUDA GPU with at least 12 GiB VRAM for the optional
  Uni-MuMER 3B OCR service.
- Node.js and npm for the frontend.
- No `.env` file is required for local development fallback mode.
- A private `.env` may be copied from `.env.example` only after credentials are
  available. Never commit real credentials.

## Backend

```powershell
cd C:\Users\USER\OneDrive\Desktop\MathMitra
python -m venv .venv-backend
.\.venv-backend\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health
```

The local SQLite database is `backend\mathmitra.db`. Do not change
`MATHMITRA_DATABASE_URL` to PostgreSQL for demo without deployment approval.

## Frontend

```powershell
cd C:\Users\USER\OneDrive\Desktop\MathMitra\frontend
npm install
npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173`. Vite proxies `/api` to port 8000.

## Uni-MuMER 3B OCR

The OCR service is optional for the core demo but required for an OCR upload.
The checkpoint is downloaded from Hugging Face on first start:

```powershell
py -3.12 -m venv .venv-unimumer
.\.venv-unimumer\Scripts\Activate.ps1
python -m pip install -r backend\requirements-unimumer.txt
$env:UNIMUMER_MODEL_ID="phxember/Uni-MuMER-Qwen2.5-VL-3B"
python -m uvicorn backend.unimumer_service.app:app --host 127.0.0.1 --port 8002
```

Health check:

```powershell
Invoke-RestMethod http://127.0.0.1:8002/health
```

For a Colab-hosted demo, run
[`ml/colab_unimumer_ocr_api.ipynb`](../ml/colab_unimumer_ocr_api.ipynb) with a
GPU runtime. Set its printed HTTPS URL and API key as `UNIMUMER_OCR_URL` and
`UNIMUMER_OCR_API_KEY` in the backend host's settings. Keep the runtime
connected; Colab can disconnect and its temporary URL changes after restart.
Never put the OCR key in frontend code or expose the tunnel without the key.

Keep the service on `127.0.0.1`; do not expose it publicly. If it is
unavailable, the backend returns a clear 503 response. The benchmark and its
small public-data result are documented in
`ml\colab_unimumer_ocr_benchmark.ipynb` and `docs\testing.md`.

## External integrations

- `GROQ_API_KEY`: optional; absent credentials use the reviewed offline tutor
  fallback.
- `GROQ_MODEL`: optional; defaults to `openai/gpt-oss-20b`.
- `APIFY_API_TOKEN`: optional for YouTube search; unavailable search data is
  intentionally not represented as a verified video.
- `MATHMITRA_SECRET_KEY`: development fallback is local-only. Set a unique
  random secret of at least 32 characters in production.

## Day 2 validation

```powershell
python -m pytest backend\tests -q
cd frontend
npm test -- --run
npm run build
```
