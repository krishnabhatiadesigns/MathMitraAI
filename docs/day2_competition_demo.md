# MathMitra Competition Demonstration

## Architecture in 60 seconds

MathMitra is a React and FastAPI learning prototype. The frontend collects
student interactions. SQLite stores accounts, assessment history, mastery,
Bug Bank entries, classes and interventions. The backend loads curriculum
concepts, runs adaptive assessment and practice, and calls a local Uni-MuMER
3B service for formula OCR. Confirmed OCR lines are compared with SymPy; Groq is
optional and offline tutor fallbacks remain available.

The important boundaries are:

- OCR transcription is not automatically correct.
- SymPy verifies only supported, confirmed expressions.
- SetFit is a synthetic-only experimental misconception demo.
- Teacher data and curriculum mappings are prototype evidence, not institutional
  approval.

## Live 3–5 minute script

### Minute 1 — Student problem and diagnostic

1. Open the homepage and explain that MathMitra adds prerequisite awareness.
2. Register or log in as a student.
3. Select `Solving linear equations`.
4. Submit a correct answer with confidence and show secure mastery/progress.

### Minute 2 — Hint and OCR

5. Return to the tutor.
6. Ask for a nudge or full worked step and show that fallback works without
   Groq credentials.
7. Upload a simple formula image.
8. Correct the OCR text if necessary and show the confirmation checkbox.

### Minute 3 — Safe verification and teacher view

9. Explain that unconfirmed lines remain unverifiable.
10. Confirm one supported line and show the conservative SymPy feedback.
11. Open the teacher workspace.
12. Create or select a class, show enrolled progress and topic mastery.
13. Select a student, create an intervention and update its status.

### Closing 30 seconds

State that the product demonstrates a complete prototype architecture.
Real-world claims require genuine reviewed content, privacy safeguards and
student participation.

## Feature-to-social-impact

| Feature | Social impact |
|---|---|
| Prerequisite diagnostics | Helps learners find foundational gaps instead of only seeing a wrong mark |
| Editable OCR transcription | Keeps students in control of model output |
| SymPy step verification | Provides conservative mathematical feedback |
| Socratic fallback tutor | Keeps a useful hint experience available offline |
| Bug Bank | Frames mistakes as reviewable learning signals |
| Teacher class and intervention tools | Reduces the distance between assessment data and teacher support |
| Curriculum separation | Allows future review and mapping for different education systems |

## Likely judge questions

**How accurate is the OCR?**

Uni-MuMER 3B scored 33/100 exact matches after formatting-insensitive
normalization (CER 0.2016) on a small held-out CROHME/MathWriting sample.
Strict LaTeX-string exact match was 0/100. This is not representative of real
student handwriting or production accuracy.

**Did you fine-tune OCR today?**

No. No model training is claimed. The project uses the public Uni-MuMER 3B
checkpoint and can be extended only with verified line-level training data.

**How accurate is the misconception classifier?**

The live SetFit artifact is synthetic-only and uncalibrated. It is not
validated on real learners. It reports uncertainty and must not be called a
diagnosis.

**How do you prevent false mathematical verification?**

OCR lines are editable and require confirmation. Unsupported syntax,
unconfirmed transcription remain unverifiable. Manually confirmed lines can be
checked even when OCR confidence is low. SymPy only checks supported
expressions and equations.

**How does this differ from a normal quiz platform?**

It links answers to prerequisites, tracks mistake patterns, verifies supported
steps, provides graduated hints and gives teachers class/topic monitoring and
intervention tools.

**What has not been validated?**

Real classroom learning outcomes, real handwritten OCR accuracy, teacher
review of all questions, official curriculum coverage and institutional-grade
privacy/security review.

## Evidence categories

- Automated software tests: backend, frontend, OCR route and SymPy unit tests.
- SymPy conformance: small hand-authored conformance coverage.
- OCR evaluation: bounded Uni-MuMER 3B formula sample; it does not prove
  real-student OCR accuracy.
- Synthetic ML evaluation: tiny synthetic-only SetFit holdout.
- Real learner validation: not yet available.

## Known limitations and future work

- No verified real-student or teacher-labeled dataset.
- No representative real-handwriting OCR benchmark.
- No official syllabus coverage claim.
- No production database migration/backup system.
- Groq is optional and not independently tested in this session.
- The external YouTube/Apify integration remains unverified.
- Browser UI testing is complete for the main flows, but full mobile-device
  testing and accessibility automation remain open.
