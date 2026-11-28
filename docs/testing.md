# Testing Status

## Actual automated results

The current suite contains 19 passing tests for health, assessment, authentication,
persistence, role authorization, misconception diagnostics, tutor fallback,
practice, learning paths, demo data, video honesty, algebra content, class
management, international mappings and teacher intervention protection.
It also includes mocked Apify YouTube-search handling and valid-ID embed checks.

Run:

```powershell
python -m pytest backend\tests
```

The current suite validates:

- Health and curriculum endpoints.
- Concept prerequisite relationships.
- Adaptive assessment answers and explanations.
- Registration, login, profile access, and assessment persistence.
- Protected-route authentication.
- Misconception uncertainty and correct-answer handling.
- Tutor fallback behavior.
- Practice and prerequisite learning-path endpoints.
- The no-link video behavior.
- Demo isolation/reset and teacher-role authorization.

The frontend is validated with:

```powers
cd frontend
npm run build
```

## Synthetic ML evaluation

Actual held-out evaluation stored in `ml/artifacts/misconception_evaluation.json`:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Decision Tree | 57.14% | 48.00% | 50.00% | 44.76% |
| Random Forest | 71.43% | 70.00% | 70.00% | 66.67% |

These numbers are from the small synthetic dataset. They are not evidence of
real student performance or clinical/educational validity.

## Manual verification still required

- Register and log in in a real browser.
- Complete a diagnostic assessment while logged in.
- Verify the student dashboard changes after completion.
- Exercise the teacher dashboard with a teacher account.
- Test the Groq key and fallback without exposing the key.
- Capture genuine screenshots and performance observations.
