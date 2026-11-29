import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

type Concept = { id: string; name: string };
type Question = {
  id: string;
  concept_id: string;
  difficulty: string;
  prompt: string;
  options: string[];
  visual: string | null;
};
type PathStep = { concept_id: string; concept: string; action: string };
type AnswerResult = {
  correct: boolean;
  explanation: string;
  question: Question | null;
  remaining: number;
  complete: boolean;
  confidence_pattern: string;
};
type AssessmentResult = {
  score_percent: number;
  mastery_band: string;
  prerequisites_to_review: { name: string }[];
};

type GraphNode = {
  id: string;
  name: string;
  educational_level: string;
  difficulty: string;
  prerequisites: string[];
};
type RevisionExercise = {
  id: string;
  concept_id: string;
  prompt: string;
  difficulty: string;
  error_tag: string;
};

const authHeaders = (): Record<string, string> => {
  const token = localStorage.getItem("mathmitra_token");
  return token ? { Authorization: `Bearer ${token}` } : {};
};

export default function LearningPage() {
  const [concepts, setConcepts] = useState<Concept[]>([]);
  const [conceptId, setConceptId] = useState("adding-unlike-fractions");
  const [path, setPath] = useState<PathStep[]>([]);
  const [practice, setPractice] = useState<Question[]>([]);
  const [question, setQuestion] = useState<Question | null>(null);
  const [assessmentId, setAssessmentId] = useState("");
  const [ownerToken, setOwnerToken] = useState("");
  const [selectedAnswer, setSelectedAnswer] = useState("");
  const [confidence, setConfidence] = useState<number | null>(null);
  const [feedback, setFeedback] = useState("");
  const [result, setResult] = useState<AssessmentResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [adaptiveDifficulty, setAdaptiveDifficulty] = useState<
    "foundation" | "application" | "advanced"
  >("foundation");
  const [graphNodes, setGraphNodes] = useState<GraphNode[]>([]);
  const [revisionExercises, setRevisionExercises] = useState<RevisionExercise[]>([]);
  const [fractionParts, setFractionParts] = useState(2);

  useEffect(() => {
    let active = true;
    fetch("/api/v1/curriculum/concepts")
      .then(async (response) => {
        if (!response.ok) throw new Error("Unable to load curriculum concepts.");
        return (await response.json()) as { concepts: Concept[] };
      })
      .then((data) => {
        if (active) setConcepts(data.concepts);
      })
      .catch((error: unknown) =>
        setFeedback(
          error instanceof Error ? error.message : "Concepts are unavailable.",
        ),
      );
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    fetch("/api/v1/curriculum/graph")
      .then((response) => response.json())
      .then((data: { nodes: GraphNode[] }) => setGraphNodes(data.nodes))
      .catch(() => setGraphNodes([]));
    if (authHeaders().Authorization) {
      fetch("/api/v1/student/revision-plan", { headers: authHeaders() })
        .then((response) => response.ok ? response.json() : { entries: [] })
        .then((data: { entries: RevisionExercise[] }) =>
          setRevisionExercises(data.entries),
        )
        .catch(() => setRevisionExercises([]));
    }
  }, []);

  async function loadLearningPath() {
    setBusy(true);
    try {
      const response = await fetch(
        `/api/v1/learning-path/recommend?concept_id=${encodeURIComponent(conceptId)}`,
        { headers: authHeaders() },
      );
      if (!response.ok) throw new Error("Unable to load this learning path.");
      const data = (await response.json()) as {
        steps: PathStep[];
        recommended_difficulty?: "foundation" | "application" | "advanced";
      };
      setPath(data.steps);
      if (data.recommended_difficulty) {
        setAdaptiveDifficulty(data.recommended_difficulty);
      }
      setFeedback("");
    } catch (error) {
      setFeedback(error instanceof Error ? error.message : "Path unavailable.");
    } finally {
      setBusy(false);
    }
  }

  async function loadPractice() {
    setBusy(true);
    try {
      const response = await fetch("/api/v1/practice/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ concept_id: conceptId, difficulty: adaptiveDifficulty }),
      });
      if (!response.ok) throw new Error("No practice set is available for this topic.");
      const data = (await response.json()) as { questions: Question[] };
      setPractice(data.questions);
      setFeedback("");
    } catch (error) {
      setFeedback(error instanceof Error ? error.message : "Practice unavailable.");
    } finally {
      setBusy(false);
    }
  }

  async function startPractice() {
    setBusy(true);
    setResult(null);
    setFeedback("");
    try {
      const response = await fetch("/api/v1/assessments/start", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({ concept_id: conceptId }),
      });
      if (!response.ok) throw new Error("Unable to start the adaptive practice.");
      const data = (await response.json()) as {
        assessment_id: string;
        owner_token?: string | null;
        question: Question;
      };
      setAssessmentId(data.assessment_id);
      setOwnerToken(data.owner_token ?? "");
      setQuestion(data.question);
      setSelectedAnswer("");
      setConfidence(null);
    } catch (error) {
      setFeedback(error instanceof Error ? error.message : "Practice unavailable.");
    } finally {
      setBusy(false);
    }
  }

  async function submitAnswer() {
    if (!question || !selectedAnswer || confidence === null) return;
    setBusy(true);
    try {
      const tokenHeaders = authHeaders();
      const response = await fetch("/api/v1/assessments/answer", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(Object.keys(tokenHeaders).length
            ? tokenHeaders
            : { "X-Assessment-Owner-Token": ownerToken }),
        },
        body: JSON.stringify({
          assessment_id: assessmentId,
          question_id: question.id,
          response: selectedAnswer,
          confidence_before: confidence,
        }),
      });
      if (!response.ok) throw new Error("Unable to submit the answer.");
      const data = (await response.json()) as AnswerResult;
      setFeedback(
        `${data.confidence_pattern.replace(/_/g, " ")}. ${
          data.correct ? "Correct." : "Not quite."
        } ${data.explanation}`,
      );
      setSelectedAnswer("");
      setConfidence(null);
      if (data.complete) {
        const headers = authHeaders();
        const finalResponse = await fetch(
          `/api/v1/assessments/results/${assessmentId}`,
          {
            headers: Object.keys(headers).length
              ? headers
              : { "X-Assessment-Owner-Token": ownerToken },
          },
        );
        if (!finalResponse.ok) throw new Error("Unable to load practice results.");
        setResult((await finalResponse.json()) as AssessmentResult);
        setQuestion(null);
      } else {
        setQuestion(data.question);
      }
    } catch (error) {
      setFeedback(error instanceof Error ? error.message : "Answer submission failed.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="workspace-page" id="main-content">
      <header className="workspace-header">
        <Link to="/" className="brand">MathMitra</Link>
        <nav>
          <Link to="/learn">Learning</Link>
          <Link to="/teacher">Teacher workspace</Link>
        </nav>
      </header>
      <section className="workspace-card">
        <p className="eyebrow">Learning path · diagnostics · practice</p>
        <h1>Choose what you want to understand</h1>
        <label htmlFor="learning-topic">Mathematical topic</label>
        <select
          id="learning-topic"
          value={conceptId}
          onChange={(event) => {
            setConceptId(event.target.value);
            setPath([]);
            setPractice([]);
            setResult(null);
            setQuestion(null);
          }}
        >
          {concepts.map((concept) => (
            <option key={concept.id} value={concept.id}>{concept.name}</option>
          ))}
        </select>
        <div className="workspace-actions">
          <button type="button" onClick={() => void loadLearningPath()} disabled={busy}>Show learning path</button>
          <button type="button" onClick={() => void loadPractice()} disabled={busy}>Load practice set</button>
          <button type="button" onClick={() => void startPractice()} disabled={busy}>Start adaptive practice / diagnostic</button>
        </div>
        {feedback && <p className="workspace-feedback" role="status">{feedback}</p>}
        {path.length > 0 && (
          <section aria-label="Recommended learning path">
            <h2>Recommended learning path</h2>
            <ol className="path-list">
              {path.map((step) => (
                <li key={`${step.concept_id}-${step.action}`}>
                  <strong>{step.concept}</strong> · {step.action}
                </li>
              ))}
            </ol>
          </section>
        )}
        {practice.length > 0 && (
          <section aria-label="Practice questions">
            <h2>Practice set preview ({practice.length})</h2>
            <ul className="practice-preview">
              {practice.map((item) => (
                <li key={item.id}><strong>{item.difficulty}</strong> · {item.prompt}</li>
              ))}
            </ul>
            <p>Start adaptive practice above to answer questions and receive feedback.</p>
          </section>
        )}
        {question && (
          <section className="workspace-assessment" aria-label="Adaptive question">
            <small>{question.difficulty} · {question.id}</small>
            <h2>{question.prompt}</h2>
            <div className="answer-grid">
              {question.options.map((option) => (
                <button
                  type="button"
                  key={option}
                  className={selectedAnswer === option ? "answer-selected" : ""}
                  onClick={() => setSelectedAnswer(option)}
                >{option}</button>
              ))}
            </div>
            {selectedAnswer && (
              <div className="confidence-check">
                <p>How sure were you before seeing the result?</p>
                <div className="confidence-options">
                  {[1, 2, 3, 4, 5].map((value) => (
                    <button
                      type="button"
                      key={value}
                      className={confidence === value ? "confidence-selected" : ""}
                      aria-pressed={confidence === value}
                      onClick={() => setConfidence(value)}
                    >{value}</button>
                  ))}
                </div>
                <small>1 = guessing · 5 = very sure</small>
                <button type="button" disabled={busy || confidence === null} onClick={() => void submitAnswer()}>
                  Submit response
                </button>
              </div>
            )}
          </section>
        )}
        {result && (
          <section className="workspace-result">
            <h2>Diagnostic result: {result.score_percent}%</h2>
            <p>Mastery status: {result.mastery_band}</p>
            {result.prerequisites_to_review.length > 0 && (
              <p>Revisit: {result.prerequisites_to_review.map((item) => item.name).join(", ")}</p>
            )}
          </section>
        )}
        {graphNodes.length > 0 && (
          <section className="concept-map" aria-labelledby="concept-map-title">
            <h2 id="concept-map-title">Concept dependency map</h2>
            <div className="concept-map-grid">
              {graphNodes.map((node) => (
                <article
                  key={node.id}
                  className={node.id === conceptId ? "concept-node concept-node-active" : "concept-node"}
                >
                  <strong>{node.name}</strong>
                  <span>{node.difficulty}</span>
                  {node.prerequisites.length > 0 && (
                    <small>
                      Requires: {node.prerequisites
                        .map((id) => graphNodes.find((item) => item.id === id)?.name ?? id)
                        .join(", ")}
                    </small>
                  )}
                </article>
              ))}
            </div>
          </section>
        )}
        {revisionExercises.length > 0 && (
          <section className="revision-panel" aria-labelledby="revision-title">
            <h2 id="revision-title">Targeted revision from your Bug Bank</h2>
            {revisionExercises.map((exercise) => (
              <article key={exercise.id}>
                <strong>{exercise.prompt}</strong>
                <p>{exercise.difficulty} · recurring pattern: {exercise.error_tag.replace(/_/g, " ")}</p>
              </article>
            ))}
          </section>
        )}
        <section className="visual-math-panel" aria-labelledby="fraction-visual-title">
          <h2 id="fraction-visual-title">Interactive fraction bar</h2>
          <label htmlFor="fraction-parts">
            Parts: {fractionParts}
            <input
              id="fraction-parts"
              type="range"
              min="2"
              max="12"
              value={fractionParts}
              onChange={(event) => setFractionParts(Number(event.target.value))}
            />
          </label>
          <div
            className="interactive-fraction-bar"
            style={{ gridTemplateColumns: `repeat(${fractionParts}, 1fr)` }}
            aria-label={`${fractionParts - 1} of ${fractionParts} highlighted`}
          >
            {Array.from({ length: fractionParts }, (_, index) => (
              <span key={index} className={index < fractionParts - 1 ? "fraction-filled" : ""} />
            ))}
          </div>
          <p>{fractionParts - 1}/{fractionParts} highlighted</p>
          <div className="interactive-number-line" aria-label={`Number line marked at 0, ${fractionParts - 1}/${fractionParts}, and 1`}>
            <span>0</span>
            <span className="number-line-mark" style={{ left: `${((fractionParts - 1) / fractionParts) * 100}%` }}>
              {fractionParts - 1}/{fractionParts}
            </span>
            <span>1</span>
          </div>
        </section>
      </section>
    </main>
  );
}
