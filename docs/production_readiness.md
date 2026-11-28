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
- `APIFY_API_TOKEN`: backend-only Apify token used for YouTube searches.
- `APIFY_YOUTUBE_ACTOR_ID`: Apify actor ID, default `streamers/youtube-scraper`.
- OCR requires one backend-only provider configuration: `MATHPIX_APP_ID` and
  `MATHPIX_APP_KEY`, `OPENAI_API_KEY` (optionally `OPENAI_VISION_MODEL`), or
  installed Pix2Text with `OCR_PROVIDER=pix2text`.
- OCR images are processed in memory; no image files are retained.

## Deployment checklist

- Replace CORS localhost origins.
- Use HTTPS and secure secret storage.
- Enable database migrations and backups.
- Add token refresh and account recovery.
- Add rate limits, audit logs and monitoring.
- Review all AI-generated mathematical output.
- Test role permissions and class isolation.
- Review privacy and safeguarding obligations.
- Apply a data-sharing/privacy review before enabling Apify YouTube search,
  because the search query may be sent to a third-party service.
