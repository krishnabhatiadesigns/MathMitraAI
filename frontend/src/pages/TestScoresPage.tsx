import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

type HistoryQuestion = {
  question_id: string;
  prompt: string;
  submitted_answer: string;
  working_text: string | null;
  working_uploads: {
    id: string;
    filename: string;
    content_type: string;
    confirmed_transcription: string | null;
    created_at: string;
  }[];
  correct_answer: string;
  explanation: string;
  correct: boolean;
  confidence: number | null;
  error_category: string | null;
  reflection_category: string | null;
  partial_attempt: boolean | null;
  reflection_note: string | null;
  difficulty: string;
  is_prerequisite: boolean;
};

type HistoryAssessment = {
  assessment_id: string;
  concept_id: string;
  concept_name: string;
  attempted_at: string;
  correct: number;
  total: number;
  score_percent: number;
  mastery_band: string;
  revision_of_id: string | null;
  test_type: "adaptive" | "subtopic_test" | "chapter_test" | "revision" | "bug_bank_practice";
  test_name: string | null;
  questions: HistoryQuestion[];
};

type AssessmentQuestion = {
  id: string;
  concept_id: string;
  difficulty: string;
  prompt: string;
  options: string[];
  visual: string | null;
};

type RevisionSession = {
  assessment_id: string;
  question: AssessmentQuestion;
};

type RevisionAnswer = {
  correct: boolean;
  explanation: string;
  question: AssessmentQuestion | null;
  complete: boolean;
  repeated_mistake: {
    occurrence_id: string;
    entry_id: string;
    concept_id: string;
    category: string;
    occurrence_count: number;
    priority: "medium" | "high" | "critical";
    previous_occurrence_at: string;
  } | null;
};

type ReflectionCategory =
  | "calculation_mistake"
  | "concept_not_understood"
  | "stuck_midway"
  | "answer_not_option"
  | "wrong_formula"
  | "simplification_mistake"
  | "guessed"
  | "other"
  | "not_sure";

const authHeaders = (): Record<string, string> => {
  const token = localStorage.getItem("mathmitra_token");
  return token ? { Authorization: `Bearer ${token}` } : {};
};

export default function TestScoresPage() {
  const [assessments, setAssessments] = useState<HistoryAssessment[]>([]);
  const [selectedAssessmentId, setSelectedAssessmentId] = useState("");
  const [typeFilter, setTypeFilter] = useState<
    "all" | "original" | "revision" | "subtopic_test" | "chapter_test"
  >("all");
  const [performanceFilter, setPerformanceFilter] = useState<"all" | "below75" | "atLeast75">("all");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [workingPreview, setWorkingPreview] = useState<{
    uploadId: string;
    url: string;
    contentType: string;
  } | null>(null);
  const [revision, setRevision] = useState<RevisionSession | null>(null);
  const [revisionSourceId, setRevisionSourceId] = useState("");
  const [repeatedMistake, setRepeatedMistake] =
    useState<RevisionAnswer["repeated_mistake"]>(null);
  const [revisionResult, setRevisionResult] = useState("");
  const [answer, setAnswer] = useState("");
  const [workingText, setWorkingText] = useState("");
  const [confidence, setConfidence] = useState<number | null>(null);
  const [revisionFeedback, setRevisionFeedback] = useState("");
  const [reflectionTarget, setReflectionTarget] = useState<{
    assessment_id: string;
    question_id: string;
  } | null>(null);
  const [reflectionCategory, setReflectionCategory] =
    useState<ReflectionCategory>("not_sure");
  const [partialAttempt, setPartialAttempt] = useState(false);
  const [reflectionNote, setReflectionNote] = useState("");
  const [reflectionSaved, setReflectionSaved] = useState(false);
  const [busy, setBusy] = useState(false);

  async function loadHistory() {
    try {
      const response = await fetch("/api/v1/student/assessments", {
        headers: authHeaders(),
      });
      if (!response.ok) throw new Error("Unable to load your assessment history.");
      const data = (await response.json()) as {
        assessments: HistoryAssessment[];
      };
      setAssessments(data.assessments);
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : "Assessment history is unavailable.");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadHistory();
  }, []);

  useEffect(
    () => () => {
      if (workingPreview) URL.revokeObjectURL(workingPreview.url);
    },
    [workingPreview],
  );

  const filteredAssessments = assessments.filter((assessment) => {
    const typeMatches =
      typeFilter === "all" ||
      (typeFilter === "revision" && (
        assessment.revision_of_id !== null || assessment.test_type === "revision"
      )) ||
      (typeFilter === "subtopic_test" && assessment.test_type === "subtopic_test") ||
      (typeFilter === "chapter_test" && assessment.test_type === "chapter_test") ||
      (typeFilter === "original" && assessment.revision_of_id === null);
    const scoreMatches =
      performanceFilter === "all" ||
      (performanceFilter === "below75" && assessment.score_percent < 75) ||
      (performanceFilter === "atLeast75" && assessment.score_percent >= 75);
    return typeMatches && scoreMatches;
  });
  const selectedAssessment = assessments.find(
    (assessment) => assessment.assessment_id === selectedAssessmentId,
  );

  async function startRevision(assessmentId: string) {
    setError("");
    setRevisionFeedback("");
    setRevisionResult("");
    setBusy(true);
    try {
      const response = await fetch(
        `/api/v1/student/assessments/${assessmentId}/revise`,
        { method: "POST", headers: authHeaders() },
      );
      const data = (await response.json()) as RevisionSession & { detail?: string };
      if (!response.ok) throw new Error(data.detail ?? "Unable to start revision.");
      setRevision(data);
      setRevisionSourceId(assessmentId);
      setAnswer("");
      setWorkingText("");
      setConfidence(null);
      setRepeatedMistake(null);
    } catch (revisionError) {
      setError(revisionError instanceof Error ? revisionError.message : "Unable to start revision.");
    } finally {
      setBusy(false);
    }
  }

  async function showWorkingUpload(
    assessmentId: string,
    upload: HistoryQuestion["working_uploads"][number],
  ) {
    if (workingPreview?.uploadId === upload.id) {
      setWorkingPreview(null);
      return;
    }
    setError("");
    try {
      const response = await fetch(
        `/api/v1/student/assessments/${assessmentId}/working-uploads/${upload.id}/file`,
        { headers: authHeaders() },
      );
      if (!response.ok) throw new Error("Unable to load the private working upload.");
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      setWorkingPreview({ uploadId: upload.id, url, contentType: upload.content_type });
    } catch (previewError) {
      setError(
        previewError instanceof Error
          ? previewError.message
          : "Unable to load the private working upload.",
      );
    }
  }

  async function submitRevisionAnswer() {
    if (!revision || !answer || confidence === null) return;
    setBusy(true);
    setRevisionFeedback("");
    try {
      const response = await fetch("/api/v1/assessments/answer", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({
          assessment_id: revision.assessment_id,
          question_id: revision.question.id,
          response: answer,
          working_text: workingText,
          confidence_before: confidence,
        }),
      });
      const data = (await response.json()) as RevisionAnswer & { detail?: string };
      if (!response.ok) throw new Error(data.detail ?? "Unable to save this revision answer.");
      setRepeatedMistake(data.repeated_mistake);
      setRevisionFeedback(`${data.correct ? "Correct." : "Not quite."} ${data.explanation}`);
      setReflectionTarget(
        data.correct
          ? null
          : {
              assessment_id: revision.assessment_id,
              question_id: revision.question.id,
            },
      );
      setReflectionSaved(false);
      setAnswer("");
      setWorkingText("");
      setConfidence(null);
      if (data.complete) {
        const resultResponse = await fetch(
          `/api/v1/assessments/results/${revision.assessment_id}`,
          { headers: authHeaders() },
        );
        if (!resultResponse.ok) throw new Error("Unable to load the revision result.");
        const result = (await resultResponse.json()) as { correct: number; total: number };
        setRevisionResult(`Revision saved separately: ${result.correct}/${result.total} correct.`);
        setRevision(null);
        await loadHistory();
      } else if (data.question) {
        setRevision({ ...revision, question: data.question });
      }
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : "Unable to submit revision answer.");
    } finally {
      setBusy(false);
    }
  }

  async function saveReflection() {
    if (!reflectionTarget) return;
    setBusy(true);
    try {
      const response = await fetch("/api/v1/assessments/reflection", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({
          ...reflectionTarget,
          reflection_category: reflectionCategory,
          partial_attempt: partialAttempt,
          reflection_note: reflectionNote,
        }),
      });
      if (!response.ok) {
        const data = (await response.json()) as { detail?: string };
        throw new Error(data.detail ?? "Unable to save your reflection.");
      }
      setReflectionTarget(null);
      setReflectionSaved(true);
      setReflectionNote("");
    } catch (reflectionError) {
      setError(reflectionError instanceof Error ? reflectionError.message : "Unable to save your reflection.");
    } finally {
      setBusy(false);
    }
  }

  if (!authHeaders().Authorization) {
    return (
      <main className="workspace-page" id="main-content">
        <p>Sign in to view your private assessment history.</p>
        <Link to="/">Return to MathMitra</Link>
      </main>
    );
  }

  return (
    <main className="workspace-page" id="main-content">
      <header className="workspace-header">
        <Link to="/" className="brand">MathMitra</Link>
        <nav>
          <Link to="/learn">Learning</Link>
          <Link to="/curriculum">My curriculum</Link>
          <Link to="/bug-bank">My Bug Bank</Link>
          <Link to="/">Dashboard</Link>
        </nav>
      </header>
      <section className="workspace-card test-scores-page">
        <p className="eyebrow">Saved assessment history</p>
        <h1>My Test Scores</h1>
        <p>
          These are adaptive concept assessments currently recorded in MathMitra.
          Revision attempts are stored separately from their original scores.
        </p>
        <div className="score-filters">
          <label>
            Attempt type
            <select value={typeFilter} onChange={(event) => setTypeFilter(event.target.value as typeof typeFilter)}>
              <option value="all">All attempts</option>
              <option value="original">Original assessments</option>
              <option value="revision">Revision attempts</option>
              <option value="subtopic_test">Subtopic tests</option>
              <option value="chapter_test">Chapter tests</option>
            </select>
          </label>
          <label>
            Performance
            <select value={performanceFilter} onChange={(event) => setPerformanceFilter(event.target.value as typeof performanceFilter)}>
              <option value="all">All scores</option>
              <option value="below75">Below 75%</option>
              <option value="atLeast75">75% and above</option>
            </select>
          </label>
        </div>
        {loading && <p role="status">Loading assessment history...</p>}
        {error && <p className="workspace-feedback" role="alert">{error}</p>}
        {!loading && assessments.length === 0 && !error && (
          <p>No completed assessments are recorded yet.</p>
        )}
        {filteredAssessments.length > 0 && (
          <ol className="test-score-list">
            {filteredAssessments.map((assessment) => (
              <li key={assessment.assessment_id}>
                <article>
                  <div>
                    <h2>{assessment.concept_name}</h2>
                    <p>
                      {assessment.test_type === "revision"
                        ? "Revision attempt"
                        : assessment.test_type === "subtopic_test"
                          ? "Subtopic test"
                          : assessment.test_type === "chapter_test"
                            ? "Chapter test"
                            : assessment.test_type === "bug_bank_practice"
                              ? "Bug Bank practice"
                              : "Adaptive concept assessment"} ·{" "}
                      {new Date(assessment.attempted_at).toLocaleString()}
                    </p>
                  </div>
                  <strong>{assessment.correct}/{assessment.total} · {assessment.score_percent}%</strong>
                  <div className="workspace-actions">
                    <button
                      type="button"
                      onClick={() => setSelectedAssessmentId(
                        selectedAssessmentId === assessment.assessment_id ? "" : assessment.assessment_id,
                      )}
                    >
                      {selectedAssessmentId === assessment.assessment_id ? "Hide details" : "View details"}
                    </button>
                    {assessment.questions.some((question) => !question.correct && !question.is_prerequisite) && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => void startRevision(assessment.assessment_id)}
                      >
                        Revise incorrect questions
                      </button>
                    )}
                  </div>
                  {selectedAssessment?.assessment_id === assessment.assessment_id && (
                    <ol className="test-score-question-list">
                      {assessment.questions.map((question, index) => (
                        <li key={`${question.question_id}-${index}`}>
                          <strong>{question.prompt}</strong>
                          <span>{question.correct ? "Correct" : "Incorrect"} · {question.difficulty}</span>
                          <p>Your answer: {question.submitted_answer} · Correct answer: {question.correct_answer}</p>
                          {question.working_text && <p>Your working: {question.working_text}</p>}
                          {question.working_uploads.map((upload) => (
                            <div className="saved-working-upload" key={upload.id}>
                              <p>Uploaded working: {upload.filename}</p>
                              {upload.confirmed_transcription && (
                                <p>
                                  Confirmed OCR transcription: {upload.confirmed_transcription}
                                </p>
                              )}
                              <button
                                type="button"
                                onClick={() =>
                                  void showWorkingUpload(assessment.assessment_id, upload)
                                }
                              >
                                {workingPreview?.uploadId === upload.id
                                  ? "Hide original upload"
                                  : "View original upload"}
                              </button>
                              {workingPreview?.uploadId === upload.id && (
                                upload.content_type.startsWith("image/") ? (
                                  <img
                                    className="working-upload-preview"
                                    src={workingPreview.url}
                                    alt={`Uploaded working: ${upload.filename}`}
                                  />
                                ) : (
                                  <iframe
                                    className="working-upload-preview"
                                    src={workingPreview.url}
                                    title={`Uploaded working: ${upload.filename}`}
                                  />
                                )
                              )}
                            </div>
                          ))}
                          {question.confidence !== null && <p>Confidence: {question.confidence}/5</p>}
                          {question.reflection_category && (
                            <p>
                              Reflection: {question.reflection_category.replace(/_/g, " ")}
                              {question.partial_attempt ? " · partially attempted" : ""}
                            </p>
                          )}
                          {question.reflection_note && <p>{question.reflection_note}</p>}
                          {!question.correct && <p>{question.explanation}</p>}
                          {question.is_prerequisite && <small>Prerequisite question</small>}
                        </li>
                      ))}
                    </ol>
                  )}
                </article>
              </li>
            ))}
          </ol>
        )}
        {revision && (
          <section className="workspace-assessment" aria-label="Assessment revision">
            <h2>Revise an incorrect question</h2>
            <p>{revision.question.prompt}</p>
            <div className="answer-grid">
              {revision.question.options.map((option) => (
                <button
                  type="button"
                  key={option}
                  className={answer === option ? "answer-selected" : ""}
                  onClick={() => setAnswer(option)}
                >{option}</button>
              ))}
            </div>
            <label htmlFor="revision-working">Your working (optional)</label>
            <textarea
              id="revision-working"
              value={workingText}
              maxLength={4000}
              onChange={(event) => setWorkingText(event.target.value)}
              placeholder="Write the steps you used to solve the problem."
            />
            <div className="confidence-options" aria-label="Confidence">
              {[1, 2, 3, 4, 5].map((level) => (
                <button
                  type="button"
                  key={level}
                  aria-pressed={confidence === level}
                  onClick={() => setConfidence(level)}
                >{level}</button>
              ))}
            </div>
            <button type="button" disabled={busy || !answer || confidence === null} onClick={() => void submitRevisionAnswer()}>
              Save revision answer
            </button>
            {revisionFeedback && <p role="status">{revisionFeedback}</p>}
            <button type="button" onClick={() => setRevision(null)}>Pause revision</button>
          </section>
        )}
        {reflectionTarget && (
          <section className="assessment-reflection" aria-labelledby="revision-reflection-title">
            <h2 id="revision-reflection-title">What happened while solving this question?</h2>
            <label htmlFor="revision-reflection-category">Choose the closest description</label>
            <select
              id="revision-reflection-category"
              value={reflectionCategory}
              onChange={(event) => setReflectionCategory(event.target.value as ReflectionCategory)}
            >
              <option value="calculation_mistake">I understood the concept but made a calculation mistake.</option>
              <option value="concept_not_understood">I did not understand the concept.</option>
              <option value="stuck_midway">I knew the method but got stuck in the middle.</option>
              <option value="answer_not_option">I reached an answer that was not among the options.</option>
              <option value="wrong_formula">I used the wrong formula or method.</option>
              <option value="simplification_mistake">I made a mistake while simplifying.</option>
              <option value="guessed">I guessed the answer.</option>
              <option value="other">Other.</option>
              <option value="not_sure">I am not sure.</option>
            </select>
            <label className="reflection-partial">
              <input
                type="checkbox"
                checked={partialAttempt}
                onChange={(event) => setPartialAttempt(event.target.checked)}
              />
              I partially solved this question.
            </label>
            <label htmlFor="revision-reflection-note">Optional explanation</label>
            <textarea
              id="revision-reflection-note"
              value={reflectionNote}
              maxLength={1000}
              onChange={(event) => setReflectionNote(event.target.value)}
            />
            <button type="button" disabled={busy} onClick={() => void saveReflection()}>
              Save reflection
            </button>
          </section>
        )}
        {reflectionSaved && <p role="status">Your reflection was saved.</p>}
        {repeatedMistake && (
          <section
            className="repeated-mistake-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="revision-repeat-title"
          >
            <p className="eyebrow">Priority increased · {repeatedMistake.priority}</p>
            <h2 id="revision-repeat-title">We noticed this mistake again!</h2>
            <p>
              This {repeatedMistake.category.replace(/_/g, " ")} pattern has now
              occurred {repeatedMistake.occurrence_count} times.
            </p>
            <div className="workspace-actions">
              <Link to="/bug-bank" onClick={() => setRepeatedMistake(null)}>
                Review Mistake
              </Link>
              <button
                type="button"
                onClick={() => {
                  setRepeatedMistake(null);
                  if (!revision && revisionSourceId) {
                    void startRevision(revisionSourceId);
                  }
                }}
              >
                Practise Now
              </button>
              <button type="button" onClick={() => setRepeatedMistake(null)}>
                Remind Me Later
              </button>
            </div>
          </section>
        )}
        {revisionResult && <p className="workspace-feedback" role="status">{revisionResult}</p>}
      </section>
    </main>
  );
}
