# MathMitra Prototype User Guide

## Student demo

1. Start the FastAPI backend.
2. Start the Vite frontend.
3. Open `http://127.0.0.1:5173`.
4. Use **Try an adaptive question** to answer fraction questions.
5. Review the explanation and prerequisite recommendation.
6. Use **Ask for an explanation** to test the tutor fallback or configured Groq.

## Account access

Use **Sign in** to log in or register. During registration choose Student or
Teacher, the available NCERT/CBSE prototype profile, and an educational stage.
Other curriculum profiles remain planned and are not selectable as validated
content. Passwords must contain at least eight characters. A teacher account
can create classes and enroll registered students by email.

## End-to-end teacher scenario

1. Register a teacher account and open **Teacher workspace**.
2. Create a class; register a separate student account and enroll that student
   by email.
3. Sign in as the student, complete a diagnostic, then return to the teacher
   account.
4. Review the class topic summary and student detail; create an intervention or
   a remedial worksheet.

Only use test accounts and data. A teacher cannot see students who are not
enrolled in one of that teacher's classes.

## OCR scenario

OCR uses only UniMERNet and requires the separate Python 3.10 CPU OCR service
to be running, with `UNIMERNET_MODEL_PATH` set to the checkpoint directory,
as well as an authenticated account. Upload an image or a PDF of up to 10
pages (20 MB maximum). PDF pages are rendered at 200 DPI and processed in
memory; larger documents must be split into smaller page ranges. Inspect and
correct each transcribed line, and confirm the transcription before step
verification. UniMERNet recognizes formulas, not general handwritten prose,
and does not provide a calibrated confidence score. Treat its transcription
and symbolic checks as assistance, not proof that the handwriting was
recognized correctly. In the current small 100-formula evaluation,
normalized exact match was 21% and CER was 0.4802.

After OCR, confirm each line individually in document order. The line verifier
checks each confirmed transformation, while the optional AI analysis receives
neighboring lines as context and supplies a short Socratic hint. AI hints do
not override the symbolic result or infer certainty from an unverifiable line.

## Tutor scenario

Ask **How do I add 1/4 and 1/2?** Start with **Nudge**, then request a concept
hint or worked step if needed. The Groq response is optional; the reviewed
offline fallback remains available. Do not present an unverified external
answer as a validated curriculum lesson.

## Demo reset

Use **Reset demo progress** in the no-login demonstration section to restore
the sample summary and clear the currently displayed in-progress diagnostic.
The confirmation explicitly notes that database records, including completed
account or anonymous-assessment records, are retained; use only test data in
this prototype.

## Privacy

Do not enter real student identifiers or sensitive health, location or family
information into this prototype. The current prototype requires a formal child
privacy, security and safeguarding review before real deployment.
