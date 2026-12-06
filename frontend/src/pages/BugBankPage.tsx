import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

type BugBankEntry = {
  id: string;
  concept_id: string;
  concept_name: string;
  error_tag: string;
  first_seen: string;
  last_seen: string;
  next_review_at: string | null;
  count: number;
  status: "persisting" | "improving" | "resolved" | "reappeared";
  priority: "low" | "medium" | "high" | "critical";
};

type BugBankDetails = BugBankEntry & {
  occurrences: {
    source: string;
    question_id: string;
    question_prompt: string;
    response: string;
    expected_answer: string;
    explanation: string;
    working_text: string | null;
    reflection_category: string | null;
    reflection_note: string | null;
    attempt_id: string;
    assessment_id: string;
    error_category: string;
    priority_at_time: string;
    created_at: string;
  }[];
};

type AssessmentQuestion = {
  id: string;
  concept_id: string;
  difficulty: string;
  prompt: string;
  options: string[];
  visual: string | null;
};

type PracticeSession = {
  assessment_id: string;
  question: AssessmentQuestion;
};

type PracticeResponse = {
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

export default function BugBankPage() {
  const [entries, setEntries] = useState<BugBankEntry[]>([]);
  const [details, setDetails] = useState<BugBankDetails | null>(null);
  const [statusFilter, setStatusFilter] = useState("unresolved");
  const [priorityFilter, setPriorityFilter] = useState("all");
  const [error, setError] = useState("");
  const [practice, setPractice] = useState<PracticeSession | null>(null);
  const [answer, setAnswer] = useState("");
  const [workingText, setWorkingText] = useState("");
  const [confidence, setConfidence] = useState<number | null>(null);
  const [practiceFeedback, setPracticeFeedback] = useState("");
  const [reflectionTarget, setReflectionTarget] = useState<{
    assessment_id: string;
    question_id: string;
  } | null>(null);
  const [reflectionCategory, setReflectionCategory] =
    useState<ReflectionCategory>("not_sure");
  const [partialAttempt, setPartialAttempt] = useState(false);
  const [reflectionNote, setReflectionNote] = useState("");
  const [reflectionSaved, setReflectionSaved] = useState(false);
  const [practiceResult, setPracticeResult] = useState("");
  const [repeatAlert, setRepeatAlert] =
    useState<PracticeResponse["repeated_mistake"]>(null);
  const [busy, setBusy] = useState(false);

  async function loadEntries() {
    try {
      const response = await fetch("/api/v1/student/bug-bank", {
        headers: authHeaders(),
      });
      if (!response.ok) throw new Error("Unable to load your Bug Bank.");
      const data = (await response.json()) as { entries: BugBankEntry[] };
      setEntries(data.entries);
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : "Bug Bank unavailable.");
    }
  }

  useEffect(() => {
    void loadEntries();
  }, []);

  const visibleEntries = entries.filter((entry) => {
    const statusMatches =
      statusFilter === "all" ||
      (statusFilter === "unresolved" && entry.status !== "resolved") ||
      (statusFilter === entry.status);
    return statusMatches && (priorityFilter === "all" || entry.priority === priorityFilter);
  });

  async function openEntry(entryId: string) {
    setError("");
    try {
      const response = await fetch(`/api/v1/student/bug-bank/${entryId}`, {
        headers: authHeaders(),
      });
      const data = (await response.json()) as BugBankDetails & { detail?: string };
      if (!response.ok) throw new Error(data.detail ?? "Unable to load mistake details.");
      setDetails(data);
    } catch (loadError) {
      setError(loadError instanceof Error ? loadError.message : "Mistake details unavailable.");
    }
  }

  async function startPractice(entryId: string) {
    setError("");
    setPracticeFeedback("");
    setPracticeResult("");
    setRepeatAlert(null);
    setReflectionTarget(null);
    setBusy(true);
    try {
      const response = await fetch(
        `/api/v1/student/bug-bank/${entryId}/practice`,
        { method: "POST", headers: authHeaders() },
      );
      const data = (await response.json()) as PracticeSession & { detail?: string };
      if (!response.ok) throw new Error(data.detail ?? "Targeted practice is unavailable.");
      setPractice(data);
      setAnswer("");
      setWorkingText("");
      setConfidence(null);
    } catch (startError) {
      setError(startError instanceof Error ? startError.message : "Unable to start practice.");
    } finally {
      setBusy(false);
    }
  }

  async function submitAnswer() {
    if (!practice || !answer || confidence === null) return;
    setBusy(true);
    setError("");
    try {
      const response = await fetch("/api/v1/assessments/answer", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({
          assessment_id: practice.assessment_id,
          question_id: practice.question.id,
          response: answer,
          working_text: workingText,
          confidence_before: confidence,
        }),
      });
      const data = (await response.json()) as PracticeResponse & { detail?: string };
      if (!response.ok) throw new Error(data.detail ?? "Unable to save your answer.");
      setPracticeFeedback(`${data.correct ? "Correct." : "Not quite."} ${data.explanation}`);
      setRepeatAlert(data.repeated_mistake);
      setReflectionTarget(
        data.correct
          ? null
          : {
              assessment_id: practice.assessment_id,
              question_id: practice.question.id,
            },
      );
      setReflectionSaved(false);
      setAnswer("");
      setWorkingText("");
      setConfidence(null);
      if (data.complete) {
        const resultResponse = await fetch(
          `/api/v1/assessments/results/${practice.assessment_id}`,
          { headers: authHeaders() },
        );
        if (!resultResponse.ok) throw new Error("Unable to load your practice result.");
        const result = (await resultResponse.json()) as { correct: number; total: number };
        setPracticeResult(`Practice saved: ${result.correct}/${result.total} correct.`);
        setPractice(null);
        await loadEntries();
        if (details) await openEntry(details.id);
      } else if (data.question) {
        setPractice({ ...practice, question: data.question });
      }
    } catch (submitError) {
      setError(submitError instanceof Error ? submitError.message : "Unable to submit your answer.");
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
        <p>Sign in to view your private Bug Bank.</p>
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
          <Link to="/scores">My Test Scores</Link>
          <Link to="/">Dashboard</Link>
        </nav>
      </header>
      <section className="workspace-card bug-bank-page">
        <p className="eyebrow">Learning from mistakes</p>
        <h1>My Bug Bank</h1>
        <p>Recurring errors remain linked to the questions and attempts where they appeared.</p>
        {error && <p className="workspace-feedback" role="alert">{error}</p>}
        <div className="score-filters">
          <label>
            Status
            <select value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}>
              <option value="unresolved">Unresolved</option>
              <option value="all">All statuses</option>
              <option value="persisting">Persisting</option>
              <option value="improving">Improving</option>
              <option value="reappeared">Reappeared</option>
              <option value="resolved">Resolved</option>
            </select>
          </label>
          <label>
            Priority
            <select value={priorityFilter} onChange={(event) => setPriorityFilter(event.target.value)}>
              <option value="all">All priorities</option>
              <option value="medium">Medium</option>
              <option value="high">High</option>
              <option value="critical">Critical</option>
            </select>
          </label>
        </div>
        {visibleEntries.length === 0 && <p>No mistakes match these filters.</p>}
        <ul className="bug-bank-page-list">
          {visibleEntries.map((entry) => (
            <li key={entry.id}>
              <article>
                <h2>{entry.concept_name}</h2>
                <p>{entry.error_tag.replace(/_/g, " ")} · {entry.priority} priority</p>
                <p>{entry.status} · {entry.count} occurrence{entry.count === 1 ? "" : "s"}</p>
                <p>
                  Last occurrence: {new Date(entry.last_seen).toLocaleDateString()}
                  {entry.next_review_at
                    ? ` · review ${new Date(entry.next_review_at).toLocaleDateString()}`
                    : ""}
                </p>
                <div className="workspace-actions">
                  <button type="button" onClick={() => void openEntry(entry.id)}>View details</button>
                  <button type="button" disabled={busy} onClick={() => void startPractice(entry.id)}>
                    Practise This Mistake
                  </button>
                </div>
              </article>
            </li>
          ))}
        </ul>
        {details && (
          <section className="bug-bank-entry-details" aria-label="Bug Bank entry details">
            <h2>{details.concept_name} · {details.error_tag.replace(/_/g, " ")}</h2>
            <p>{details.priority} priority · {details.status} · {details.count} occurrence(s)</p>
            {details.occurrences.length > 0 ? (
              <ol>
                {details.occurrences.map((occurrence) => (
                  <li key={`${occurrence.question_id}-${occurrence.created_at}`}>
                    <strong>{occurrence.question_prompt}</strong>
                    <span>
                      Answer: {occurrence.response} · {new Date(occurrence.created_at).toLocaleString()}
                    </span>
                    <span>Correct answer: {occurrence.expected_answer}</span>
                    <span>Explanation: {occurrence.explanation}</span>
                    {occurrence.working_text && <span>Working: {occurrence.working_text}</span>}
                    {occurrence.reflection_category && (
                      <span>
                        Reflection: {occurrence.reflection_category.replace(/_/g, " ")}
                        {occurrence.reflection_note ? ` · ${occurrence.reflection_note}` : ""}
                      </span>
                    )}
                    <span>
                      Assessment: {occurrence.assessment_id} · attempt {occurrence.attempt_id}
                    </span>
                  </li>
                ))}
              </ol>
            ) : <p>No detailed occurrences are available.</p>}
            <button type="button" onClick={() => setDetails(null)}>Close details</button>
          </section>
        )}
        {practice && (
          <section className="workspace-assessment" aria-label="Targeted mistake practice">
            <h2>Practise this mistake</h2>
            <p>{practice.question.prompt}</p>
            <div className="answer-grid">
              {practice.question.options.map((option) => (
                <button
                  type="button"
                  key={option}
                  className={answer === option ? "answer-selected" : ""}
                  onClick={() => setAnswer(option)}
                >{option}</button>
              ))}
            </div>
            {answer && (
              <>
                <label htmlFor="bug-bank-working">Your working (optional)</label>
                <textarea
                  id="bug-bank-working"
                  value={workingText}
                  maxLength={4000}
                  onChange={(event) => setWorkingText(event.target.value)}
                />
                <p>How sure are you about your answer?</p>
                <div className="confidence-options">
                  {[1, 2, 3, 4, 5].map((level) => (
                    <button
                      type="button"
                      key={level}
                      aria-pressed={confidence === level}
                      onClick={() => setConfidence(level)}
                    >{level}</button>
                  ))}
                </div>
                <button type="button" disabled={busy || confidence === null} onClick={() => void submitAnswer()}>
                  Submit response
                </button>
              </>
            )}
            {practiceFeedback && <p role="status">{practiceFeedback}</p>}
            <button type="button" onClick={() => setPractice(null)}>Pause practice</button>
          </section>
        )}
        {reflectionTarget && (
          <section className="assessment-reflection" aria-labelledby="bug-bank-reflection-title">
            <h2 id="bug-bank-reflection-title">What happened while solving this question?</h2>
            <label htmlFor="bug-bank-reflection-category">Choose the closest description</label>
            <select
              id="bug-bank-reflection-category"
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
            <label htmlFor="bug-bank-reflection-note">Optional explanation</label>
            <textarea
              id="bug-bank-reflection-note"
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
        {repeatAlert && (
          <section
            className="repeated-mistake-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="bug-bank-repeat-title"
          >
            <h2 id="bug-bank-repeat-title">We noticed this mistake again!</h2>
            <p>
              {repeatAlert.category.replace(/_/g, " ")} has now occurred{" "}
              {repeatAlert.occurrence_count} times ({repeatAlert.priority} priority).
            </p>
            <div className="workspace-actions">
              <button
                type="button"
                onClick={() => {
                  setRepeatAlert(null);
                  void openEntry(repeatAlert.entry_id);
                }}
              >
                Review Mistake
              </button>
              <button
                type="button"
                onClick={() => {
                  const entryId = repeatAlert.entry_id;
                  setRepeatAlert(null);
                  if (!practice) void startPractice(entryId);
                }}
              >
                Practise Now
              </button>
              <button type="button" onClick={() => setRepeatAlert(null)}>
                Remind Me Later
              </button>
            </div>
          </section>
        )}
        {practiceResult && <p className="workspace-feedback" role="status">{practiceResult}</p>}
      </section>
    </main>
  );
}
