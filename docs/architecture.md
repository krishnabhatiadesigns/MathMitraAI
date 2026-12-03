# MathMitra Architecture

## Runtime

- React 19 + TypeScript + Vite frontend.
- FastAPI + Pydantic + SQLAlchemy backend.
- SQLite for the local prototype, with SQLAlchemy and a PostgreSQL-ready
  `MATHMITRA_DATABASE_URL` configuration for deployment.
- SymPy for conservative symbolic verification of supported mathematical
  transformations.
- SetFit for experimental misconception suggestions from synthetic demo data.
- Groq for optional hosted language-model Socratic hints.
- Static JSON curriculum and question data for transparent prototype content.

## Main flow

1. The frontend requests curriculum profiles and concepts.
2. The assessment API selects reviewed questions for a target concept.
3. Incorrect answers can add prerequisite questions to the active queue.
4. Assessment results calculate a transparent score and mastery band.
5. Authenticated attempts are stored with a user ID and concept ID.
6. Confirmed solution steps can be checked with SymPy; unsupported or
   unconfirmed steps are marked unverifiable.
7. After repeated incorrect attempts, the SetFit model may suggest a
   misconception category; it remains marked experimental and uncertain.
8. The tutor receives only the current subject context and learner question.
9. The response uses hosted Groq or a reviewed fallback; it never exposes the
   API key.

## Data separation

- `curriculum/profiles.json` contains curriculum profile metadata.
- `curriculum/concepts/*.json` contains concept and question prototype data.
- SQLAlchemy models persist users and assessment history.
- Demo endpoints return in-memory, clearly labeled demonstration data.
- The active SetFit misconception artifact, when present, is trained only from
  the synthetic CSV and is not validated on learners.

## Security boundaries

- Passwords use PBKDF2-SHA256 with a random salt.
- Protected routes require a bearer token and verify the backend role.
- The demo is isolated from private user records.
- Groq credentials remain in backend environment variables.
- Real student deployment requires a privacy and safeguarding review.

## Prototype limitations

- No full curriculum coverage is claimed.
- Video recommendations are intentionally empty until reviewed metadata exists.
- The misconception classifier is not validated for real learner behaviour.
- No teacher-reviewed misconception examples are currently available.
- No external educational video is downloaded or redistributed.
- Teacher analytics currently derive from registered prototype records and demo data.
