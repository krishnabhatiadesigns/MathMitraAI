# MathMitra — 5 Minute Demonstration

## 1. Problem — 45 seconds

A wrong answer may come from a conceptual gap, operation error, weak
prerequisite, or insufficient evidence. A platform should not stop at "wrong".

## 2. Prototype flow — 2 minutes

1. Start the adding-fractions diagnostic.
2. Submit an incorrect answer.
3. Show the explanation and prerequisite follow-up.
4. Complete the result and mastery band.
5. Start the local Uni-MuMER 3B service, scan a one-line sample and manually
   confirm the transcription. Its small 100-image test sample scored 33/100
   exact (formatting-insensitive, CER 0.2016); strict LaTeX-string exact match
   was 0/100. Do not present this as production accuracy.
6. Log in and show persistent student progress.

## 3. Intelligence — 1 minute

Explain the separate adaptive engine and experimental SetFit classifier. The
classifier is trained only on synthetic examples and its grouped holdout is
too small for a useful product-accuracy claim. Do not present its score as
real-student performance.

## 4. Tutor and teacher view — 1 minute

Ask the tutor a fraction question. Show the fallback or Groq response, its
uncertainty notice and practice suggestions. Show isolated demo teacher data,
then briefly open the authenticated teacher workspace.

## 5. Honest scope and next phase — 30 seconds

State that SymPy verifies supported algebraic transformations, SetFit provides
an experimental synthetic-only misconception suggestion, and the hosted Groq
LLM provides Socratic hints. The prototype currently covers a fraction concept
group and demonstrates architecture for broader educational stages and
curricula. Next work includes validated content, consented and reviewed
student-response data, teacher records, curated videos and deeper curriculum
mappings.

# MathMitra — 1 Minute Demonstration

1. **Problem (10 seconds):** MathMitra aims to respond to the idea behind a
   student's answer, not only mark it right or wrong.
2. **Diagnostic (20 seconds):** Start the fraction diagnostic, submit a
   common error, and show its explanation followed by prerequisite questions.
3. **Tutor and teacher (20 seconds):** Show one Socratic tutor hint, then the
   clearly labelled teacher demo summary.
4. **Honest scope (10 seconds):** Explain that the curriculum and misconception
   model are prototypes; real teacher-reviewed labels are still pending and
   Uni-MuMER 3B's measured sample is too small for production accuracy claims.
