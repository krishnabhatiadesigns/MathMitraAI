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
type OCRLine = {
  line_id: string;
  latex: string;
  confidence: number | null;
  bbox: Record<string, number>;
  confirmed: boolean;
};
type WorkingUpload = {
  id: string;
  assessment_id: string;
  question_id: string;
  filename: string;
  content_type: string;
  lines: OCRLine[];
  confirmed: boolean;
};
type UploadedQuestionTutorResponse = {
  answer: string;
  source: "groq" | "reviewed_fallback";
  uncertainty_notice: string;
  hint_level: "nudge" | "concept_hint" | "worked_step" | "full_solution";
  session_id: string | null;
};
type VerifiedWorkingLine = {
  line_id: string;
  latex: string;
  status: "valid" | "invalid" | "unverifiable";
  message: string;
  error_hypotheses: string[];
};
type PathStep = { concept_id: string; concept: string; action: string };
type AnswerResult = {
  attempt_id: string;
  correct: boolean;
  explanation: string;
  question: Question | null;
  remaining: number;
  complete: boolean;
  confidence_pattern: string;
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
type FormalTestSession = {
  assessment_id: string;
  question: Question;
  remaining: number;
  test_type: "subtopic_test" | "chapter_test";
  test_name: string;
};
type ConceptLesson = {
  concept_id: string;
  concept_name: string;
  description: string;
  learning_status: "not_started" | "learning";
  sections: { heading: string; text: string }[];
  worked_examples: {
    prompt: string;
    steps: string[];
    answer: string;
    explanation: string;
  }[];
  guided_practice: Question[];
  visualization: "fraction-bar" | "fraction-number-line" | "common-denominator" | null;
};
type AssessmentResult = {
  score_percent: number;
  mastery_band: string;
  prerequisites_to_review: { name: string }[];
  subtopic_performance?: Record<string, number>;
  difficulty_performance?: Record<string, number>;
  confidence_distribution?: Record<string, number>;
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
  entry_id: string;
  concept_id: string;
  prompt: string;
  difficulty: string;
  error_tag: string;
  next_review_at: string | null;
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

export default function LearningPage() {
  const [concepts, setConcepts] = useState<Concept[]>([]);
  const [conceptId, setConceptId] = useState("adding-unlike-fractions");
  const [lesson, setLesson] = useState<ConceptLesson | null>(null);
  const [lessonHintIndex, setLessonHintIndex] = useState(0);
  const [path, setPath] = useState<PathStep[]>([]);
  const [practice, setPractice] = useState<Question[]>([]);
  const [question, setQuestion] = useState<Question | null>(null);
  const [assessmentId, setAssessmentId] = useState("");
  const [testName, setTestName] = useState("");
  const [ownerToken, setOwnerToken] = useState("");
  const [selectedAnswer, setSelectedAnswer] = useState("");
  const [workingText, setWorkingText] = useState("");
  const [workingUpload, setWorkingUpload] = useState<WorkingUpload | null>(null);
  const [workingVerification, setWorkingVerification] =
    useState<VerifiedWorkingLine[] | null>(null);
  const [uploadConsent, setUploadConsent] = useState(false);
  const [uploadMessage, setUploadMessage] = useState("");
  const [confidence, setConfidence] = useState<number | null>(null);
  const [feedback, setFeedback] = useState("");
  const [repeatedMistake, setRepeatedMistake] =
    useState<AnswerResult["repeated_mistake"]>(null);
  const [reflectionTarget, setReflectionTarget] = useState<{
    assessment_id: string;
    question_id: string;
  } | null>(null);
  const [reflectionCategory, setReflectionCategory] =
    useState<ReflectionCategory>("not_sure");
  const [partialAttempt, setPartialAttempt] = useState(false);
  const [reflectionNote, setReflectionNote] = useState("");
  const [reflectionSaved, setReflectionSaved] = useState(false);
  const [result, setResult] = useState<AssessmentResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [adaptiveDifficulty, setAdaptiveDifficulty] = useState<
    "foundation" | "application" | "advanced"
  >("foundation");
  const [graphNodes, setGraphNodes] = useState<GraphNode[]>([]);
  const [revisionExercises, setRevisionExercises] = useState<RevisionExercise[]>([]);
  const [fractionParts, setFractionParts] = useState(2);
  const [uploadedQuestion, setUploadedQuestion] = useState("");
  const [uploadedQuestionConfidence, setUploadedQuestionConfidence] =
    useState<number | null>(null);
  const [uploadedQuestionAnswer, setUploadedQuestionAnswer] = useState("");
  const [uploadedQuestionWork, setUploadedQuestionWork] = useState("");
  const [uploadedQuestionSessionId, setUploadedQuestionSessionId] = useState("");
  const [uploadedQuestionFeedback, setUploadedQuestionFeedback] =
    useState<UploadedQuestionTutorResponse | null>(null);
  const [uploadedQuestionMessage, setUploadedQuestionMessage] = useState("");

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
    const headers = authHeaders();
    if (!headers.Authorization) return;

    let active = true;
    fetch("/api/v1/auth/me", { headers })
      .then(async (response) => {
        if (!response.ok) throw new Error("Unable to load your saved learning position.");
        return (await response.json()) as { current_concept_id: string | null };
      })
      .then((profile) => {
        if (active && profile.current_concept_id) {
          setConceptId(profile.current_concept_id);
        }
      })
      .catch((error: unknown) => {
        if (active) {
          setFeedback(
            error instanceof Error ? error.message : "Unable to load your learning position.",
          );
        }
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    setLessonHintIndex(0);
    fetch(`/api/v1/curriculum/concepts/${encodeURIComponent(conceptId)}/lesson`, {
      headers: authHeaders(),
    })
      .then(async (response) => {
        if (!response.ok) throw new Error("Unable to load the learning lesson.");
        return (await response.json()) as ConceptLesson;
      })
      .then((data) => {
        if (
          active
          && data.concept_id
          && Array.isArray(data.sections)
          && Array.isArray(data.worked_examples)
          && Array.isArray(data.guided_practice)
        ) {
          setLesson(data);
        } else if (active) {
          setLesson(null);
        }
      })
      .catch((error: unknown) => {
        if (active) {
          setLesson(null);
          setFeedback(
            error instanceof Error ? error.message : "The lesson is unavailable.",
          );
        }
      });
    return () => {
      active = false;
    };
  }, [conceptId]);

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

  async function scanUploadedQuestion(file: File) {
    if (!authHeaders().Authorization) {
      setUploadedQuestionMessage("Sign in to upload and scan a question.");
      return;
    }
    setBusy(true);
    setUploadedQuestionMessage("");
    setUploadedQuestionFeedback(null);
    try {
      const body = new FormData();
      body.append("file", file);
      const response = await fetch("/api/v1/ocr/scan", {
        method: "POST",
        headers: authHeaders(),
        body,
      });
      const data = (await response.json()) as {
        lines?: OCRLine[];
        detail?: string;
      };
      if (!response.ok) {
        throw new Error(data.detail ?? "Unable to scan the uploaded question.");
      }
      const transcription = (data.lines ?? [])
        .map((line) => line.latex.trim())
        .filter(Boolean)
        .join("\n");
      if (!transcription) {
        throw new Error("No question text was recognized. Try a clearer image or type it below.");
      }
      setUploadedQuestion(transcription);
      setUploadedQuestionConfidence(null);
      setUploadedQuestionAnswer("");
      setUploadedQuestionWork("");
      setUploadedQuestionSessionId("");
      setUploadedQuestionMessage(
        "Check and edit the question transcription before continuing.",
      );
    } catch (error) {
      setUploadedQuestionMessage(
        error instanceof Error ? error.message : "Unable to scan the uploaded question.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function scanUploadedQuestionWorking(file: File) {
    if (!authHeaders().Authorization) {
      setUploadedQuestionMessage("Sign in to scan an image of your working.");
      return;
    }
    setBusy(true);
    setUploadedQuestionMessage("");
    setUploadedQuestionFeedback(null);
    try {
      const body = new FormData();
      body.append("file", file);
      const response = await fetch("/api/v1/ocr/scan", {
        method: "POST",
        headers: authHeaders(),
        body,
      });
      const data = (await response.json()) as {
        lines?: OCRLine[];
        detail?: string;
      };
      if (!response.ok) {
        throw new Error(data.detail ?? "Unable to scan the uploaded working.");
      }
      const transcription = (data.lines ?? [])
        .map((line) => line.latex.trim())
        .filter(Boolean)
        .join("\n");
      if (!transcription) {
        throw new Error("No working was recognized. Try a clearer image or type your steps below.");
      }
      setUploadedQuestionWork((current) =>
        [current.trim(), transcription].filter(Boolean).join("\n"),
      );
      setUploadedQuestionMessage("Working transcription added. Check and edit it before continuing.");
    } catch (error) {
      setUploadedQuestionMessage(
        error instanceof Error ? error.message : "Unable to scan the uploaded working.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function tutorUploadedQuestion() {
    if (
      !uploadedQuestion.trim()
      || uploadedQuestionConfidence === null
      || !uploadedQuestionAnswer.trim()
    ) return;
    setBusy(true);
    setUploadedQuestionMessage("");
    try {
      const response = await fetch("/api/v1/tutor/session", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({
          topic: "uploaded-question",
          message: uploadedQuestion.trim(),
          student_response: uploadedQuestionAnswer.trim(),
          student_work: uploadedQuestionWork.trim() || null,
          confidence_before: uploadedQuestionConfidence,
          hint_level: "nudge",
          session_id: uploadedQuestionSessionId || null,
        }),
      });
      const data = (await response.json()) as UploadedQuestionTutorResponse & {
        detail?: string;
      };
      if (!response.ok) {
        throw new Error(data.detail ?? "Unable to get help with this question.");
      }
      setUploadedQuestionFeedback(data);
      setUploadedQuestionSessionId(data.session_id ?? "");
      setUploadedQuestionMessage("");
    } catch (error) {
      setUploadedQuestionMessage(
        error instanceof Error ? error.message : "Unable to get help with this question.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function saveLearningPosition(nextConceptId: string) {
    const headers = authHeaders();
    if (!headers.Authorization) return;
    try {
      const response = await fetch("/api/v1/student/learning-position", {
        method: "PUT",
        headers: { "Content-Type": "application/json", ...headers },
        body: JSON.stringify({ concept_id: nextConceptId }),
      });
      if (!response.ok) throw new Error("Unable to save your learning position.");
      setFeedback("Your learning position has been saved.");
    } catch (error) {
      setFeedback(
        error instanceof Error ? error.message : "Unable to save your learning position.",
      );
    }
  }

  async function startPractice(targetConceptId = conceptId) {
    setBusy(true);
    setResult(null);
    setFeedback("");
    try {
      const response = await fetch("/api/v1/assessments/start", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({ concept_id: targetConceptId }),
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
      setTestName("");
      setSelectedAnswer("");
      setConfidence(null);
      setWorkingText("");
      setWorkingUpload(null);
      setWorkingVerification(null);
      setUploadConsent(false);
      setUploadMessage("");
    } catch (error) {
      setFeedback(error instanceof Error ? error.message : "Practice unavailable.");
    } finally {
      setBusy(false);
    }
  }

  async function startFormalTest(
    testType: "subtopic_test" | "chapter_test",
  ) {
    setBusy(true);
    setResult(null);
    setFeedback("");
    try {
      const response = await fetch(
        testType === "subtopic_test"
          ? "/api/v1/assessments/subtopic-test"
          : "/api/v1/assessments/chapter-test",
        {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify(
            testType === "subtopic_test"
              ? { concept_id: conceptId }
              : { chapter_id: "prototype-fractions" },
          ),
        },
      );
      const data = (await response.json()) as FormalTestSession & { detail?: string };
      if (!response.ok) {
        throw new Error(data.detail ?? "Unable to start the formal test.");
      }
      setAssessmentId(data.assessment_id);
      setOwnerToken("");
      setQuestion(data.question);
      setTestName(data.test_name);
      setSelectedAnswer("");
      setConfidence(null);
      setWorkingText("");
      setWorkingUpload(null);
      setWorkingVerification(null);
      setUploadConsent(false);
      setUploadMessage("");
    } catch (error) {
      setFeedback(
        error instanceof Error ? error.message : "Unable to start the formal test.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function uploadWorkingFile(file: File) {
    if (!question || !assessmentId || !authHeaders().Authorization) {
      setUploadMessage("Sign in to save working uploads with your assessment.");
      return;
    }
    setBusy(true);
    setUploadMessage("");
    try {
      if (workingUpload) {
        const deleteResponse = await fetch(
          `/api/v1/assessments/${assessmentId}/working-uploads/${workingUpload.id}`,
          { method: "DELETE", headers: authHeaders() },
        );
        if (!deleteResponse.ok) {
          throw new Error("Unable to replace the current working upload.");
        }
      }
      const body = new FormData();
      body.append("question_id", question.id);
      body.append("retention_confirmed", "true");
      body.append("file", file);
      const response = await fetch(
        `/api/v1/assessments/${assessmentId}/working-uploads`,
        { method: "POST", headers: authHeaders(), body },
      );
      const data = (await response.json()) as WorkingUpload & { detail?: string };
      if (!response.ok) {
        throw new Error(data.detail ?? "Unable to scan the uploaded working.");
      }
      setWorkingUpload(data);
      setWorkingVerification(null);
      setUploadMessage(
        "OCR is a draft. Check and correct every line before including it as working.",
      );
    } catch (error) {
      setUploadMessage(
        error instanceof Error ? error.message : "Unable to scan the uploaded working.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function confirmWorkingTranscription() {
    if (!workingUpload) return;
    setBusy(true);
    setUploadMessage("");
    try {
      const response = await fetch(
        `/api/v1/assessments/${workingUpload.assessment_id}/working-uploads/${workingUpload.id}/confirm`,
        {
          method: "PUT",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify({ lines: workingUpload.lines }),
        },
      );
      const data = (await response.json()) as WorkingUpload & { detail?: string };
      if (!response.ok) {
        throw new Error(data.detail ?? "Unable to save the corrected transcription.");
      }
      setWorkingUpload(data);
      try {
        const verificationResponse = await fetch("/api/v1/steps/verify", {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify({ lines: data.lines }),
        });
        const verification = (await verificationResponse.json()) as {
          lines?: VerifiedWorkingLine[];
          detail?: string;
        };
        if (!verificationResponse.ok || !verification.lines) {
          throw new Error(
            verification.detail ?? "Symbolic verification was unavailable.",
          );
        }
        setWorkingVerification(verification.lines);
        setUploadMessage("Corrected transcription saved and checked symbolically.");
      } catch (verificationError) {
        setWorkingVerification(null);
        setUploadMessage(
          `Transcription saved, but step verification failed: ${
            verificationError instanceof Error
              ? verificationError.message
              : "Unknown verification error."
          }`,
        );
      }
    } catch (error) {
      setUploadMessage(
        error instanceof Error
          ? error.message
          : "Unable to save the corrected transcription.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function discardWorkingUpload() {
    if (!workingUpload) return;
    setBusy(true);
    setUploadMessage("");
    try {
      const response = await fetch(
        `/api/v1/assessments/${workingUpload.assessment_id}/working-uploads/${workingUpload.id}`,
        { method: "DELETE", headers: authHeaders() },
      );
      if (!response.ok) throw new Error("Unable to delete the working upload.");
      setWorkingUpload(null);
      setWorkingVerification(null);
      setUploadConsent(false);
      setUploadMessage("Working upload deleted.");
    } catch (error) {
      setUploadMessage(
        error instanceof Error ? error.message : "Unable to delete the working upload.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function submitAnswer() {
    if (
      !question
      || !selectedAnswer
      || confidence === null
      || (workingUpload !== null && !workingUpload.confirmed)
    ) return;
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
          working_text: workingText,
          working_upload_ids: workingUpload ? [workingUpload.id] : [],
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
      setRepeatedMistake(data.repeated_mistake);
      setReflectionTarget(
        data.correct
          ? null
          : { assessment_id: assessmentId, question_id: question.id },
      );
      setReflectionSaved(false);
      setSelectedAnswer("");
      setConfidence(null);
      setWorkingText("");
      setWorkingUpload(null);
      setWorkingVerification(null);
      setUploadConsent(false);
      setUploadMessage("");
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

  async function saveReflection() {
    if (!reflectionTarget) return;
    setBusy(true);
    try {
      const tokenHeaders = authHeaders();
      const response = await fetch("/api/v1/assessments/reflection", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(Object.keys(tokenHeaders).length
            ? tokenHeaders
            : { "X-Assessment-Owner-Token": ownerToken }),
        },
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
      setReflectionSaved(true);
      setReflectionTarget(null);
      setReflectionNote("");
    } catch (error) {
      setFeedback(error instanceof Error ? error.message : "Unable to save your reflection.");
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
          <Link to="/curriculum">My curriculum</Link>
          <Link to="/scores">My Test Scores</Link>
          <Link to="/bug-bank">My Bug Bank</Link>
          <Link to="/learn#revision-center">Revision Centre</Link>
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
            void saveLearningPosition(event.target.value);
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
        <section className="uploaded-question-panel" aria-labelledby="uploaded-question-title">
          <h2 id="uploaded-question-title">Learn from any question</h2>
          <p>
            Upload a photo or PDF of a math question, or type it in. This works
            independently of the selected topic.
          </p>
          <label htmlFor="uploaded-question-file">Upload a question image or PDF (optional)</label>
          <input
            id="uploaded-question-file"
            type="file"
            accept="image/jpeg,image/png,image/webp,application/pdf"
            disabled={busy || !authHeaders().Authorization}
            onChange={(event) => {
              const file = event.currentTarget.files?.[0];
              if (file) void scanUploadedQuestion(file);
              event.currentTarget.value = "";
            }}
          />
          <label htmlFor="uploaded-question-text">Question</label>
          <textarea
            id="uploaded-question-text"
            value={uploadedQuestion}
            maxLength={4000}
            onChange={(event) => {
              setUploadedQuestion(event.target.value);
              setUploadedQuestionConfidence(null);
              setUploadedQuestionAnswer("");
              setUploadedQuestionWork("");
              setUploadedQuestionFeedback(null);
              setUploadedQuestionSessionId("");
              setUploadedQuestionMessage("");
            }}
            placeholder="Type or check the scanned question here."
          />
          {!authHeaders().Authorization && (
            <p role="status">Sign in to scan a question and get tutor feedback.</p>
          )}
          {uploadedQuestion && (
            <>
              <label htmlFor="uploaded-question-answer">Your answer</label>
              <textarea
                id="uploaded-question-answer"
                value={uploadedQuestionAnswer}
                maxLength={1000}
                onChange={(event) => {
                  setUploadedQuestionAnswer(event.target.value);
                  setUploadedQuestionConfidence(null);
                  setUploadedQuestionFeedback(null);
                }}
                placeholder="Try the question before asking for a hint."
              />
              {uploadedQuestionAnswer.trim() && (
                <>
                  <p>How confident are you in your answer?</p>
                  <div
                    className="confidence-options"
                    role="group"
                    aria-label="Confidence for uploaded question answer"
                  >
                    {[1, 2, 3, 4, 5].map((value) => (
                      <button
                        type="button"
                        key={value}
                        className={
                          uploadedQuestionConfidence === value
                            ? "confidence-selected"
                            : ""
                        }
                        aria-pressed={uploadedQuestionConfidence === value}
                        disabled={uploadedQuestionFeedback !== null}
                        onClick={() => setUploadedQuestionConfidence(value)}
                      >
                        {value}
                      </button>
                    ))}
                  </div>
                  <small>1 = guessing · 5 = very sure</small>
                </>
              )}
            </>
          )}
          {uploadedQuestionAnswer.trim() && uploadedQuestionConfidence !== null && (
            <>
              <label htmlFor="uploaded-question-working">Your working (optional)</label>
              <textarea
                id="uploaded-question-working"
                value={uploadedQuestionWork}
                maxLength={4000}
                onChange={(event) => {
                  setUploadedQuestionWork(event.target.value);
                  setUploadedQuestionFeedback(null);
                }}
                placeholder="Show the steps you used."
              />
              <label htmlFor="uploaded-question-working-file">
                Upload a photo or PDF of your working (optional)
              </label>
              <input
                id="uploaded-question-working-file"
                type="file"
                accept="image/jpeg,image/png,image/webp,application/pdf"
                disabled={busy || !authHeaders().Authorization}
                onChange={(event) => {
                  const file = event.currentTarget.files?.[0];
                  if (file) void scanUploadedQuestionWorking(file);
                  event.currentTarget.value = "";
                }}
              />
              <button
                type="button"
                disabled={busy || !authHeaders().Authorization}
                onClick={() => void tutorUploadedQuestion()}
              >
                Get a Socratic hint
              </button>
            </>
          )}
          {uploadedQuestionMessage && <p role="status">{uploadedQuestionMessage}</p>}
          {uploadedQuestionFeedback && (
            <div className="workspace-feedback" role="status">
              <strong>Tutor hint</strong>
              <p>{uploadedQuestionFeedback.answer}</p>
              <small>{uploadedQuestionFeedback.uncertainty_notice}</small>
              <p>This is guidance, not an automatic correctness score.</p>
            </div>
          )}
        </section>
        {lesson && (
          <section className="dedicated-lesson" aria-labelledby="lesson-title">
            <div className="lesson-heading">
              <div>
                <p className="eyebrow">Dedicated lesson · {lesson.learning_status === "learning" ? "Learning" : "Not started"}</p>
                <h2 id="lesson-title">{lesson.concept_name}</h2>
              </div>
              <span className="prototype-content-label">Original prototype lesson</span>
            </div>
            <p className="lesson-description">{lesson.description}</p>
            <div className="lesson-sections">
              {lesson.sections.map((section) => (
                <article key={section.heading}>
                  <h3>{section.heading}</h3>
                  <p>{section.text}</p>
                </article>
              ))}
            </div>
            <section className="worked-examples" aria-labelledby="worked-examples-title">
              <h3 id="worked-examples-title">Worked examples</h3>
              {lesson.worked_examples.map((example) => (
                <article key={example.prompt}>
                  <strong>{example.prompt}</strong>
                  <ol>
                    {example.steps.map((step) => (
                      <li key={step}>{step}</li>
                    ))}
                  </ol>
                  <p><strong>Answer:</strong> {example.answer}</p>
                  <p>{example.explanation}</p>
                </article>
              ))}
            </section>
            {lesson.guided_practice.length > 0 && (
              <section className="guided-practice" aria-labelledby="guided-practice-title">
                <h3 id="guided-practice-title">Guided practice</h3>
                {lesson.guided_practice.map((item, index) => {
                  const hints =
                    item.concept_id === "fractions-understanding"
                      ? [
                          "Count the selected equal parts.",
                          "Count all the equal parts; that becomes the denominator.",
                          "Write selected parts over total parts.",
                        ]
                      : item.concept_id === "equivalent-fractions"
                        ? [
                            "Decide whether the fraction terms are being multiplied or divided.",
                            "Use the same factor for both numerator and denominator.",
                            "Check that both forms have the same value.",
                          ]
                        : [
                            "Find a denominator that both fractions can use.",
                            "Rewrite each fraction using that common denominator.",
                            "Add the numerators and keep the common denominator.",
                          ];
                  return (
                    <article key={item.id}>
                      <small>{item.difficulty} · {item.id}</small>
                      <strong>{item.prompt}</strong>
                      {lessonHintIndex === index && (
                        <p className="guided-hint" role="status">
                          Hint: {hints[Math.min(hints.length - 1, lessonHintIndex)]}
                        </p>
                      )}
                    </article>
                  );
                })}
                <div className="workspace-actions">
                  <button
                    type="button"
                    onClick={() =>
                      setLessonHintIndex((current) =>
                        (current + 1) % lesson.guided_practice.length,
                      )
                    }
                  >
                    Show next guided hint
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void startPractice()}
                  >
                    Start guided practice
                  </button>
                </div>
              </section>
            )}
            <div className="workspace-actions lesson-navigation">
              {(() => {
                const index = concepts.findIndex((item) => item.id === conceptId);
                const previous = index > 0 ? concepts[index - 1] : null;
                const next = index >= 0 && index + 1 < concepts.length ? concepts[index + 1] : null;
                return (
                  <>
                    <button
                      type="button"
                      disabled={!previous}
                      onClick={() => {
                        if (previous) {
                          setConceptId(previous.id);
                          void saveLearningPosition(previous.id);
                        }
                      }}
                    >
                      Previous concept
                    </button>
                    <button
                      type="button"
                      disabled={!next}
                      onClick={() => {
                        if (next) {
                          setConceptId(next.id);
                          void saveLearningPosition(next.id);
                        }
                      }}
                    >
                      Next concept
                    </button>
                  </>
                );
              })()}
            </div>
          </section>
        )}
        <div className="workspace-actions">
          <button type="button" onClick={() => void loadLearningPath()} disabled={busy}>Show learning path</button>
          <button type="button" onClick={() => void loadPractice()} disabled={busy}>Load practice set</button>
          <button type="button" onClick={() => void startPractice()} disabled={busy}>Start adaptive practice / diagnostic</button>
          <button type="button" onClick={() => void startFormalTest("subtopic_test")} disabled={busy}>Start 5-question subtopic test</button>
          <button type="button" onClick={() => void startFormalTest("chapter_test")} disabled={busy}>Start 30-question prototype chapter test</button>
        </div>
        {feedback && <p className="workspace-feedback" role="status">{feedback}</p>}
        {reflectionTarget && (
          <section className="assessment-reflection" aria-labelledby="reflection-title">
            <h2 id="reflection-title">What happened while solving this question?</h2>
            <label htmlFor="reflection-category">Choose the closest description</label>
            <select
              id="reflection-category"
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
            <label htmlFor="reflection-note">Optional explanation</label>
            <textarea
              id="reflection-note"
              value={reflectionNote}
              maxLength={1000}
              onChange={(event) => setReflectionNote(event.target.value)}
              placeholder="Share anything that would help your tutor understand your approach."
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
            aria-labelledby="repeated-mistake-title"
          >
            <p className="eyebrow">Priority increased · {repeatedMistake.priority}</p>
            <h2 id="repeated-mistake-title">We noticed this mistake again!</h2>
            <p>
              This {repeatedMistake.category.replace(/_/g, " ")} pattern has now
              occurred {repeatedMistake.occurrence_count} times.
            </p>
            <p>
              Previous occurrence:{" "}
              {new Date(repeatedMistake.previous_occurrence_at).toLocaleString()}
            </p>
            <div className="workspace-actions">
              <Link
                className="curriculum-link"
                to="/bug-bank"
                onClick={() => setRepeatedMistake(null)}
              >
                Review Mistake
              </Link>
              <button
                type="button"
                onClick={() => {
                  const targetConcept = repeatedMistake.concept_id;
                  setRepeatedMistake(null);
                  setConceptId(targetConcept);
                  void saveLearningPosition(targetConcept);
                  void startPractice(targetConcept);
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
            {testName && <small className="formal-test-name">{testName}</small>}
            <small>{question.difficulty} · {question.id}</small>
            <h2>{question.prompt}</h2>
            <div className="answer-grid">
              {question.options.map((option) => (
                <button
                  type="button"
                  key={option}
                  className={selectedAnswer === option ? "answer-selected" : ""}
                  onClick={() => {
                    if (selectedAnswer !== option) setConfidence(null);
                    setSelectedAnswer(option);
                  }}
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
                {confidence !== null && (
                  <>
                    <label htmlFor="student-working">
                      Show your mathematical working (optional)
                    </label>
                    <textarea
                      id="student-working"
                      value={workingText}
                      maxLength={4000}
                      onChange={(event) => setWorkingText(event.target.value)}
                      placeholder="Write the steps you used to solve the problem."
                    />
                    {authHeaders().Authorization ? (
                      <div className="assessment-working-upload">
                        <label className="working-upload-consent">
                          <input
                            type="checkbox"
                            checked={uploadConsent}
                            onChange={(event) => setUploadConsent(event.target.checked)}
                          />
                          Store my upload temporarily for OCR and attach it on submission.
                        </label>
                        <label htmlFor="student-working-upload">
                          Upload a photo or PDF of your working (optional)
                        </label>
                        <input
                          id="student-working-upload"
                          type="file"
                          accept="image/jpeg,image/png,image/webp,application/pdf"
                          disabled={busy || !uploadConsent}
                          onChange={(event) => {
                            const file = event.currentTarget.files?.[0];
                            if (file) void uploadWorkingFile(file);
                            event.currentTarget.value = "";
                          }}
                        />
                        <small>
                          Your file is stored privately for OCR and added to test history only
                          when you submit. Delete it if you decide not to submit.
                        </small>
                        {workingUpload && (
                          <div className="ocr-correction-panel">
                            <strong>{workingUpload.filename}</strong>
                            {workingUpload.lines.map((line) => (
                              <label key={line.line_id}>
                                <span>
                                  {line.line_id} · OCR confidence:{" "}
                                  {line.confidence === null
                                    ? "unknown"
                                    : `${Math.round(line.confidence * 100)}%`}
                                </span>
                                <textarea
                                  value={line.latex}
                                  maxLength={1000}
                                  onChange={(event) => {
                                    setWorkingUpload((current) => current && ({
                                      ...current,
                                      confirmed: false,
                                      lines: current.lines.map((item) =>
                                        item.line_id === line.line_id
                                          ? {
                                              ...item,
                                              latex: event.target.value,
                                              confirmed: false,
                                            }
                                          : item,
                                      ),
                                    }));
                                    setWorkingVerification(null);
                                  }}
                                />
                              </label>
                            ))}
                            <div className="workspace-actions">
                              <button
                                type="button"
                                disabled={busy || workingUpload.lines.length === 0}
                                onClick={() => void confirmWorkingTranscription()}
                              >
                                {workingUpload.confirmed
                                  ? "Save corrected transcription"
                                  : "Confirm corrected transcription"}
                              </button>
                              <button
                                type="button"
                                disabled={busy}
                                onClick={() => void discardWorkingUpload()}
                              >
                                Delete upload
                              </button>
                            </div>
                            {workingVerification && (
                              <ul
                                className="working-verification-list"
                                aria-label="Symbolic working check"
                              >
                                {workingVerification.map((line) => (
                                  <li key={line.line_id} className={line.status}>
                                    <strong>
                                      {line.line_id}: {line.status.replace(/_/g, " ")}
                                    </strong>
                                    <span>{line.message}</span>
                                  </li>
                                ))}
                              </ul>
                            )}
                          </div>
                        )}
                        {uploadMessage && (
                          <p className="working-upload-message" role="status">
                            {uploadMessage}
                          </p>
                        )}
                      </div>
                    ) : (
                      <p className="working-upload-message">
                        Sign in to attach and retain a photo or PDF of your working.
                      </p>
                    )}
                    <button
                      type="button"
                      disabled={
                        busy
                        || (workingUpload !== null && !workingUpload.confirmed)
                      }
                      onClick={() => void submitAnswer()}
                    >
                      Submit response
                    </button>
                  </>
                )}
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
            {Object.keys(result.subtopic_performance ?? {}).length > 0 && (
              <section className="test-breakdown" aria-label="Subtopic performance">
                <h3>Subtopic performance</h3>
                <ul>
                  {Object.entries(result.subtopic_performance ?? {}).map(([name, score]) => (
                    <li key={name}><strong>{name}</strong>: {score}%</li>
                  ))}
                </ul>
              </section>
            )}
            {Object.keys(result.difficulty_performance ?? {}).length > 0 && (
              <section className="test-breakdown" aria-label="Difficulty performance">
                <h3>Difficulty performance</h3>
                <ul>
                  {Object.entries(result.difficulty_performance ?? {}).map(([name, score]) => (
                    <li key={name}><strong>{name}</strong>: {score}%</li>
                  ))}
                </ul>
              </section>
            )}
            {Object.values(result.confidence_distribution ?? {}).some((count) => count > 0) && (
              <section className="test-breakdown" aria-label="Confidence distribution">
                <h3>Confidence distribution</h3>
                <ul>
                  {Object.entries(result.confidence_distribution ?? {})
                    .filter(([, count]) => count > 0)
                    .map(([name, count]) => (
                      <li key={name}>
                        <strong>{name.replace(/_/g, " ")}</strong>: {count}
                      </li>
                    ))}
                </ul>
              </section>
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
        <section className="revision-panel" id="revision-center" aria-labelledby="revision-title">
          <h2 id="revision-title">Revision Centre</h2>
          {revisionExercises.length > 0 ? (
            revisionExercises.map((exercise) => (
              <article key={`${exercise.entry_id}-${exercise.id}`}>
                <strong>{exercise.prompt}</strong>
                <p>
                  {exercise.difficulty} · recurring pattern: {exercise.error_tag.replace(/_/g, " ")}
                  {exercise.next_review_at
                    ? ` · review ${new Date(exercise.next_review_at).toLocaleDateString()}`
                    : ""}
                </p>
              </article>
            ))
          ) : (
            <p>No targeted revision exercises are currently due.</p>
          )}
        </section>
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
