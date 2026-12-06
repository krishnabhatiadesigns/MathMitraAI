# Curriculum and Knowledge Strategy

MathMitra separates three reusable layers:

1. **Mathematical concepts**, described independently of a school board.
2. **Curriculum profiles**, which represent an institution or educational
   ecosystem and carry version/review metadata.
3. **Learning objectives and questions**, which map to concepts and can evolve
   across curriculum versions.

The first prototype profile is an initial NCERT/CBSE-aligned metadata example.
It does not claim validated or complete coverage of any academic-year syllabus.
Cambridge, IB, Common Core and college pathways are placeholders for future
content review, not fictional universal curricula.

The fraction concept group demonstrates prerequisite behaviour:

- Understanding fractions
- Equivalent fractions
- Adding fractions with unlike denominators

New content should be added as structured JSON or database records with
curriculum version and content-review status, rather than added as hardcoded
application branches.

## Student class selection

The student profile can persist a selected school class. Classes 6–8 are
available for the initial NCERT/CBSE workflow, but this is not evidence that
their textbook structures have been mapped. The current repository does not
contain a reviewed chapter/subtopic sequence for these grades, so the curriculum
API reports chapter data as pending academic review and returns no chapter
names until a source edition and ordering have been checked. The existing
concept workspace remains available separately and is not presented as an
official NCERT chapter map. Student profiles also retain the last selected
concept so the existing concept workspace can resume at that point.

## Assessment history and revisions

The student score history currently represents completed adaptive concept
assessments already stored by the application; it is not presented as a
curriculum-specific chapter or subtopic test. Prototype formal assessments now
exist only for the existing fraction concept workspace: a 5-question subtopic
test per concept and a clearly labelled 30-question prototype fractions chapter
test. These are not NCERT chapter or subtopic tests and must not be represented
as verified syllabus coverage. A revision attempt is a separate
assessment session linked to its completed source session and includes the
source session's incorrect target-concept questions. The original result is
retained unchanged. Formal five-question subtopic and thirty-question chapter
tests still require reviewed curriculum objectives and question banks.
Question text, expected answers, and explanations are snapshotted for newly
recorded attempts so future question-bank edits do not rewrite their review.
Incorrect responses can also store an optional student reflection, including
whether the learner partially solved the problem. This is separate from the
answer and confidence record and does not delay answer submission. The current
assessment UI supports typed working and authenticated image/PDF working
uploads. Assessment uploads are stored privately during OCR after explicit
student consent and are linked to the assessment only after the answer is
submitted. OCR output remains an unconfirmed draft
until the student reviews and confirms each line; only that corrected
transcription is attached as working evidence. Students can delete an
unsubmitted upload. Original uploads and confirmed transcriptions are available
from the student's saved assessment history. The standalone OCR scan endpoint
continues to process uploads in memory without retaining them.
Supported Bug Bank patterns receive a review date, repeated errors become due
immediately, and revision suggestions only include reviewed questions whose
distractor metadata matches that pattern. Two correct responses to questions
tagged for the same pattern are required before the entry is resolved.
