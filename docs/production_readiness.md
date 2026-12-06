# Production Readiness

## Database

Set `MATHMITRA_DATABASE_URL` to a PostgreSQL URL, for example:

```text
postgresql+psycopg://user:password@host:5432/mathmitra
```

The SQLAlchemy models are migration-ready, but a managed deployment should use
Alembic migrations instead of direct table creation before the first release.

## Required environment

- `MATHMITRA_SECRET_KEY`: unique long random secret.
- `MATHMITRA_DATABASE_URL`: SQLite for local prototype or PostgreSQL for deployment.
- `GROQ_API_KEY`: optional; the reviewed fallback is used when absent.
- `GROQ_MODEL`: optional Groq model ID.
- SetFit is the only classifier on the active misconception API path. Train
  the explicitly synthetic demo with
  `python ml/training/train_setfit_misconception_model.py --synthetic-demo`;
  the API returns `insufficient evidence` until the model is present under
  `ml/artifacts/setfit_misconception_classifier`. The current model scores are
  uncalibrated and must not be used as real-learner accuracy.
- SymPy checks only supported, confirmed transformations; unsupported math is
  marked unverifiable.
- `APIFY_API_TOKEN`: backend-only Apify token used for YouTube searches.
- `APIFY_YOUTUBE_ACTOR_ID`: Apify actor ID, default `streamers/youtube-scraper`.
- OCR uses only Uni-MuMER 3B through a separate HTTP service on port 8002. It
  downloads an approximately 8.1 GB checkpoint on first start and needs a
  CUDA GPU with at least 12 GiB VRAM for the tested configuration. Install
  `backend/requirements-unimumer.txt`; configure `UNIMUMER_MODEL_ID`,
  `UNIMUMER_OCR_URL`, and `UNIMUMER_OCR_API_KEY` as needed. A Colab tunnel is
  available for demos in `ml/colab_unimumer_ocr_api.ipynb`; its runtime and
  URL are temporary, so it is not production hosting.
- The backend can rasterize uploaded PDFs with PyMuPDF (up to 10 pages and
  20 MB per upload); page images are processed in memory and not retained.
- Uni-MuMER 3B returns no calibrated confidence score. Learners must review
  and confirm each transcription. On a fixed 100-image held-out
  CROHME/MathWriting sample, it scored 0/100 exact LaTeX-string matches (CER
  0.7882); a supplementary whitespace- and outer-math-delimiter-insensitive
  score was 33/100 exact (CER 0.2016). This small public-data result is not
  evidence of real-student or production accuracy.
- OCR images are processed in memory; no image files are retained. If the
  service is reachable through a tunnel, set `UNIMUMER_OCR_API_KEY` and keep
  the key only on the backend, never in frontend code.
- For local development, copy `.env.example` to `.env`. The backend loads that
  root-level file before database initialization; it is git-ignored. Empty
  optional credentials intentionally leave their integrations unavailable.

## Deployment checklist

- Replace CORS localhost origins.
- Use HTTPS and secure secret storage.
- Set `MATHMITRA_ENV=production` and configure `MATHMITRA_SECRET_KEY` through
  the deployment platform; never rely on the development fallback.
- Enable database migrations and backups.
- Add token refresh and account recovery.
- Add rate limits, audit logs and monitoring.
- Review all AI-generated mathematical output.
- Test role permissions and class isolation.
- Review privacy and safeguarding obligations.
- Apply a data-sharing/privacy review before enabling Apify YouTube search,
  because the search query may be sent to a third-party service.
