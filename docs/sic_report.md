# MathMitra — SIC Prototype Report

## Problem

Learners often receive a correct answer or completion score without a
prerequisite-aware explanation of what blocked understanding. MathMitra
connects a response to target concepts, prerequisite concepts, explanations,
practice and demonstration dashboards.

## Implemented prototype

- Curriculum profile metadata and shared concept-prerequisite structure.
- Adaptive transparent question queue.
- PBKDF2-SHA256 account security and bearer-token routes.
- SQLite user and assessment-history persistence.
- A SetFit misconception model path with a synthetic-only experimental demo.
- SymPy verification for supported algebraic transformations.
- Uncertainty-aware misconception endpoint.
- Groq tutor integration with reviewed fallback.
- Fraction visual explanation.
- Practice and learning-path APIs.
- Demo student/teacher endpoints and reset.
- Role-protected teacher dashboard API.
- Algebra and linear-equation prototype concept coverage.
- Teacher class creation and student enrollment APIs.
- International concept mappings, mastery evidence records and intervention APIs.

## Evidence shown honestly

The SetFit demo artifact uses 23 synthetic examples and may exist locally after
the explicit synthetic training workflow. Its source dataset contains no
teacher-reviewed learner examples. Do not claim real-student accuracy. Its
reported score is only a tiny synthetic holdout; train or retrain the explicit
demo in Colab with
`python ml/training/train_setfit_misconception_model.py --synthetic-demo`.

## Differentiating demonstration

Demonstrate:

1. An incorrect fraction response.
2. The adaptive prerequisite follow-up.
3. The explanation and mastery band.
4. The tutor fallback.
5. The saved student dashboard when logged in.
6. The demo teacher summary and reset.

## Limitations

Syllabus coverage is not complete. Video companions are not enabled until
verified metadata exists. Real classroom use requires curriculum review,
content accuracy review, privacy review, data safeguards and testing with
consenting participants.
