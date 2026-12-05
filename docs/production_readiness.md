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
- OCR uses only the UniMERNet checkpoint through a separate Python 3.10 CPU
  service. Install `backend/requirements-unimernet.txt`, set
  `UNIMERNET_MODEL_PATH` to the local checkpoint directory, and keep the
  service on `127.0.0.1:8001` (or configure `UNIMERNET_OCR_URL`).
- The backend can rasterize uploaded PDFs with PyMuPDF (up to 10 pages and
  20 MB per upload); page images are processed in memory and not retained.
- UniMERNet currently returns no calibrated confidence score. Learners must
  review and confirm each transcription; the 100-formula evaluation scored
  21% normalized exact match and CER 0.4802 on a small balanced sample.
- OCR images are processed in memory by both services; no image files are
  retained. Do not expose the internal OCR service publicly.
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
