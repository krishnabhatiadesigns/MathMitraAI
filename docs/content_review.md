# Question Bank Review Status

The fractions-to-linear-equations chain currently contains 32 prototype items:
17 fraction questions and 15 algebra questions. Every item has a difficulty and
misconception-tagged distractors.

The answer-key checks in `backend/app/main.py` currently pass for all 32 items,
and the API test suite checks uniqueness, answer presence, and tags for every
wrong option. These checks do not substitute for a human pedagogical review.
Both question-bank files therefore declare `pending_teacher_review`.

Before classroom use, a mathematics educator should review wording, grade-level
suitability, distractor plausibility, and the intended misconception label. No
question is represented as officially NCERT-approved or teacher-reviewed.
