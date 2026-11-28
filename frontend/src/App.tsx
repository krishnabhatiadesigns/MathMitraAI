import { useEffect, useState } from "react";
import type { FormEvent } from "react";

type CurriculumProfile = {
  id: string;
  name: string;
  region: string;
  status: "prototype" | "planned";
};

type ProfilesResponse = {
  profiles: CurriculumProfile[];
};

type Concept = {
  id: string;
  name: string;
  description: string;
  educational_level: string;
  difficulty: string;
  prerequisites: string[];
};

type AssessmentQuestion = {
  id: string;
  concept_id: string;
  difficulty: string;
  prompt: string;
  options: string[];
  visual: string | null;
};

type AssessmentAnswer = {
  correct: boolean;
  explanation: string;
  question: AssessmentQuestion | null;
  remaining: number;
  complete: boolean;
};

type AssessmentResult = {
  score_percent: number;
  mastery_band: "needs_foundation" | "developing" | "secure";
  prerequisites_to_review: Concept[];
};

type AuthUser = {
  id: string;
  name: string;
  email: string;
  role: "student" | "teacher";
  curriculum_profile_id: string;
  educational_level: string;
};

type AuthResponse = {
  access_token: string;
  user: AuthUser;
};

type StudentDashboard = {
  user: AuthUser;
  assessments_completed: number;
  average_score: number;
  recent_assessments: AssessmentResult[];
  weak_concepts: string[];
};

type TutorResponse = {
  answer: string;
  source: "groq" | "reviewed_fallback";
  uncertainty_notice: string;
  suggested_practice: string[];
};

type DemoStudent = {
  demonstration: true;
  name: string;
  curriculum_profile_id: string;
  educational_level: string;
  weak_concepts: string[];
};

type DemoTeacher = {
  demonstration: true;
  student_count: number;
  assessments_completed: number;
  average_score: number;
  common_weak_concepts: string[];
};

type TeacherDashboard = {
  demonstration: boolean;
  student_count: number;
  assessments_completed: number;
  average_score: number;
  common_weak_concepts: string[];
};

type VideoRecommendation = {
  topic: string;
  educational_level: string;
  title: string | null;
  source: string | null;
  embed_url: string | null;
  review_status: "reviewed" | "unverified" | "unavailable";
  compatibility_score: number;
};

type VideoRecommendationsResponse = {
  recommendations: VideoRecommendation[];
  notice: string;
};

type OCRCheckResponse = {
  extracted_text: string;
  normalized_text: string;
  expected_answer: string;
  matches_expected: boolean;
  confidence_percent: number;
  uncertainty_status: "low_uncertainty" | "uncertain" | "insufficient_evidence";
  feedback: string;
};

export default function App() {
  const [profiles, setProfiles] = useState<CurriculumProfile[]>([]);
  const [concepts, setConcepts] = useState<Concept[]>([]);
  const [apiStatus, setApiStatus] = useState<"loading" | "connected" | "offline">(
    "loading",
  );
  const [assessmentQuestion, setAssessmentQuestion] =
    useState<AssessmentQuestion | null>(null);
  const [assessmentId, setAssessmentId] = useState("");
  const [assessmentFeedback, setAssessmentFeedback] = useState("");
  const [assessmentResult, setAssessmentResult] =
    useState<AssessmentResult | null>(null);
  const [assessmentLoading, setAssessmentLoading] = useState(false);
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [authToken, setAuthToken] = useState(
    () => localStorage.getItem("mathmitra_token") ?? "",
  );
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [authOpen, setAuthOpen] = useState(false);
  const [authName, setAuthName] = useState("");
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authMessage, setAuthMessage] = useState("");
  const [studentDashboard, setStudentDashboard] =
    useState<StudentDashboard | null>(null);
  const [tutorQuestion, setTutorQuestion] = useState(
    "How do I add 1/4 and 1/2?",
  );
  const [tutorResult, setTutorResult] = useState<TutorResponse | null>(null);
  const [tutorLoading, setTutorLoading] = useState(false);
  const [demoStudent, setDemoStudent] = useState<DemoStudent | null>(null);
  const [demoTeacher, setDemoTeacher] = useState<DemoTeacher | null>(null);
  const [teacherDashboard, setTeacherDashboard] =
    useState<TeacherDashboard | null>(null);
  const [videoRecommendations, setVideoRecommendations] =
    useState<VideoRecommendation[]>([]);
  const [videoNotice, setVideoNotice] = useState(
    "Search for a compatible explanation.",
  );
  const [videoLoading, setVideoLoading] = useState(false);
  const [ocrFile, setOcrFile] = useState<File | null>(null);
  const [ocrQuestionId, setOcrQuestionId] = useState("frac-004");
  const [ocrResult, setOcrResult] = useState<OCRCheckResponse | null>(null);
  const [ocrLoading, setOcrLoading] = useState(false);

  useEffect(() => {
    let active = true;

    async function loadFoundationData() {
      try {
        const [healthResponse, profilesResponse] = await Promise.all([
          fetch("/api/v1/health"),
          fetch("/api/v1/curriculum/profiles"),
        ]);
        const conceptsResponse = await fetch("/api/v1/curriculum/concepts");
        if (
          !healthResponse.ok ||
          !profilesResponse.ok ||
          !conceptsResponse.ok
        ) {
          throw new Error("The MathMitra API returned an error.");
        }

        const profileData = (await profilesResponse.json()) as ProfilesResponse;
        const conceptData = (await conceptsResponse.json()) as { concepts: Concept[] };
        if (active) {
          setProfiles(profileData.profiles);
          setConcepts(conceptData.concepts);
          setApiStatus("connected");
        }
      } catch {
        if (active) {
          setApiStatus("offline");
        }
      }
    }

    void loadFoundationData();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!authToken) {
      setAuthUser(null);
      setStudentDashboard(null);
      setTeacherDashboard(null);
      return;
    }

    let active = true;
    async function loadAccount() {
      try {
        const headers = { Authorization: `Bearer ${authToken}` };
        const [meResponse, dashboardResponse] = await Promise.all([
          fetch("/api/v1/auth/me", { headers }),
          fetch("/api/v1/student/dashboard", { headers }),
        ]);
        if (!meResponse.ok) {
          throw new Error("Session is no longer valid.");
        }
        const user = (await meResponse.json()) as AuthUser;
        if (active) {
          setAuthUser(user);
          if (user.role === "teacher") {
            const teacherResponse = await fetch(
              "/api/v1/teacher/dashboard",
              { headers },
            );
            if (teacherResponse.ok) {
              setTeacherDashboard(
                (await teacherResponse.json()) as TeacherDashboard,
              );
            }
            setStudentDashboard(null);
          } else {
            if (dashboardResponse.ok) {
              setStudentDashboard(
                (await dashboardResponse.json()) as StudentDashboard,
              );
            }
            setTeacherDashboard(null);
          }
        }
      } catch {
        if (active) {
          localStorage.removeItem("mathmitra_token");
          setAuthToken("");
          setAuthUser(null);
          setStudentDashboard(null);
        }
      }
    }

    void loadAccount();
    return () => {
      active = false;
    };
  }, [authToken]);

  useEffect(() => {
    let active = true;
    async function loadDemoData() {
      try {
        const [studentResponse, teacherResponse] = await Promise.all([
          fetch("/api/v1/demo/student"),
          fetch("/api/v1/demo/teacher"),
        ]);
        if (studentResponse.ok && teacherResponse.ok && active) {
          setDemoStudent((await studentResponse.json()) as DemoStudent);
          setDemoTeacher((await teacherResponse.json()) as DemoTeacher);
        }
      } catch {
        // The demo cards remain hidden if the API is unavailable.
      }
    }
    void loadDemoData();
    return () => {
      active = false;
    };
  }, []);

  async function submitAuth(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setAuthMessage("");
    try {
      const body =
        authMode === "register"
          ? {
              name: authName,
              email: authEmail,
              password: authPassword,
              role: "student",
            }
          : { email: authEmail, password: authPassword };
      const response = await fetch(
        authMode === "register"
          ? "/api/v1/auth/register"
          : "/api/v1/auth/login",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
      );
      const data = (await response.json()) as AuthResponse & { detail?: string };
      if (!response.ok) {
        throw new Error(data.detail ?? "Account access failed.");
      }
      localStorage.setItem("mathmitra_token", data.access_token);
      setAuthToken(data.access_token);
      setAuthUser(data.user);
      setAuthOpen(false);
      setAuthPassword("");
    } catch (error) {
      setAuthMessage(
        error instanceof Error ? error.message : "Account access failed.",
      );
    }
  }

  function logout() {
    localStorage.removeItem("mathmitra_token");
    setAuthToken("");
    setAuthUser(null);
    setStudentDashboard(null);
    setTeacherDashboard(null);
  }

  async function resetDemo() {
    await fetch("/api/v1/demo/reset", { method: "POST" });
    setAssessmentResult(null);
    setAssessmentFeedback("");
    setAssessmentQuestion(null);
  }

  async function startAssessment() {
    setAssessmentLoading(true);
    setAssessmentFeedback("");
    setAssessmentResult(null);
    try {
      const response = await fetch("/api/v1/assessments/start", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(authToken
            ? { Authorization: `Bearer ${authToken}` }
            : {}),
        },
        body: JSON.stringify({ concept_id: "adding-unlike-fractions" }),
      });
      if (!response.ok) throw new Error("Unable to start the assessment.");
      const data = (await response.json()) as {
        assessment_id: string;
        question: AssessmentQuestion;
      };
      setAssessmentId(data.assessment_id);
      setAssessmentQuestion(data.question);
      setOcrQuestionId(data.question.id);
    } catch {
      setAssessmentFeedback("The demo assessment could not be started.");
    } finally {
      setAssessmentLoading(false);
    }
  }

  async function submitAnswer(response: string) {
    if (!assessmentQuestion) return;
    setAssessmentLoading(true);
    try {
      const apiResponse = await fetch("/api/v1/assessments/answer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          assessment_id: assessmentId,
          question_id: assessmentQuestion.id,
          response,
        }),
      });
      if (!apiResponse.ok) throw new Error("Unable to record the answer.");
      const data = (await apiResponse.json()) as AssessmentAnswer;
      setAssessmentFeedback(
        `${data.correct ? "Correct." : "Not quite."} ${data.explanation}`,
      );
      if (data.complete) {
        const resultsResponse = await fetch(
          `/api/v1/assessments/results/${assessmentId}`,
        );
        if (!resultsResponse.ok) throw new Error("Unable to load results.");
        setAssessmentResult(
          (await resultsResponse.json()) as AssessmentResult,
        );
        if (authToken) {
          const dashboardResponse = await fetch(
            "/api/v1/student/dashboard",
            { headers: { Authorization: `Bearer ${authToken}` } },
          );
          if (dashboardResponse.ok) {
            setStudentDashboard(
              (await dashboardResponse.json()) as StudentDashboard,
            );
          }
        }
        setAssessmentQuestion(null);
      } else {
        setAssessmentQuestion(data.question);
        if (data.question) {
          setOcrQuestionId(data.question.id);
        }
      }
    } catch {
      setAssessmentFeedback("An answer could not be recorded. Please try again.");
    } finally {
      setAssessmentLoading(false);
    }
  }

  async function askTutor() {
    setTutorLoading(true);
    try {
      const response = await fetch("/api/v1/tutor/explain", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(authToken
            ? { Authorization: `Bearer ${authToken}` }
            : {}),
        },
        body: JSON.stringify({
          message: tutorQuestion,
          educational_level: authUser?.educational_level ?? "middle",
          curriculum_profile:
            authUser?.curriculum_profile_id ?? "in-ncert-cbse",
          topic: "adding-unlike-fractions",
        }),
      });
      if (!response.ok) throw new Error("Tutor response unavailable.");
      setTutorResult((await response.json()) as TutorResponse);
    } catch {
      setTutorResult({
        answer:
          "To add unlike fractions, find a common denominator, rewrite both fractions, add the numerators, and simplify.",
        source: "reviewed_fallback",
        uncertainty_notice:
          "The tutor service is unavailable. This is a reviewed fallback.",
        suggested_practice: [
          "Try 1/3 + 1/6.",
          "Explain why denominators must match.",
        ],
      });
    } finally {
      setTutorLoading(false);
    }
  }

  async function findVideos() {
    setVideoLoading(true);
    try {
      const params = new URLSearchParams({
        topic: "adding-unlike-fractions",
        problem: tutorQuestion,
        educational_level: authUser?.educational_level ?? "middle",
      });
      const response = await fetch(`/api/v1/videos/recommend?${params}`);
      if (!response.ok) throw new Error("Video search unavailable.");
      const data =
        (await response.json()) as VideoRecommendationsResponse;
      setVideoRecommendations(data.recommendations);
      setVideoNotice(data.notice);
    } catch {
      setVideoRecommendations([]);
      setVideoNotice(
        "Video search is unavailable. No invented link is shown.",
      );
    } finally {
      setVideoLoading(false);
    }
  }

  async function checkSolutionImage() {
    if (!ocrFile) {
      setOcrResult({
        extracted_text: "",
        normalized_text: "",
        expected_answer: "",
        matches_expected: false,
        confidence_percent: 0,
        uncertainty_status: "insufficient_evidence",
        feedback: "Choose a clear photo or screenshot before checking.",
      });
      return;
    }
    setOcrLoading(true);
    try {
      const formData = new FormData();
      formData.append("file", ocrFile);
      formData.append("question_id", ocrQuestionId);
      const response = await fetch("/api/v1/ocr/check", {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        const error = (await response.json()) as { detail?: string };
        throw new Error(error.detail ?? "OCR check failed.");
      }
      setOcrResult((await response.json()) as OCRCheckResponse);
    } catch (error) {
      setOcrResult({
        extracted_text: "",
        normalized_text: "",
        expected_answer: "",
        matches_expected: false,
        confidence_percent: 0,
        uncertainty_status: "insufficient_evidence",
        feedback:
          error instanceof Error
            ? error.message
            : "The solution image could not be checked.",
      });
    } finally {
      setOcrLoading(false);
    }
  }

  return (
    <main className="page-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="MathMitra home">
          <span className="brand-mark" aria-hidden="true">M</span>
          <span>MathMitra</span>
        </a>
        <div className="topbar-actions">
          <span className={`api-badge api-${apiStatus}`} role="status">
            <span className="status-dot" />
            {apiStatus === "loading"
              ? "Connecting"
              : apiStatus === "connected"
                ? "API connected"
                : "API offline"}
          </span>
          {authUser ? (
            <button className="account-button" type="button" onClick={logout}>
              {authUser.name} · Logout
            </button>
          ) : (
            <button
              className="account-button"
              type="button"
              onClick={() => setAuthOpen((open) => !open)}
            >
              Sign in
            </button>
          )}
        </div>
      </header>

      <section className="hero">
        <p className="eyebrow">A mathematics mentor for every learner</p>
        <h1>Understand the why.<br /><span>Grow with every step.</span></h1>
        <p className="hero-copy">
          MathMitra is being built to help learners find the concepts behind
          their answers and practise what they need next.
        </p>
        <a className="primary-link" href="#curricula">
          Explore curriculum profiles <span aria-hidden="true">↓</span>
        </a>
        <div className="hero-art" aria-hidden="true">
          <div className="orbit orbit-one" />
          <div className="orbit orbit-two" />
          <span className="math-symbol symbol-plus">+</span>
          <span className="math-symbol symbol-equals">=</span>
          <span className="math-symbol symbol-pi">π</span>
          <span className="math-symbol symbol-root">√</span>
          <div className="concept-card">
            <span className="concept-label">LEARNING STARTS WITH</span>
            <strong>Curiosity</strong>
            <span className="concept-equation">2x + 4 = 10</span>
            <span className="concept-caption">One idea at a time</span>
          </div>
        </div>
      </section>

      {authOpen && !authUser && (
        <section className="account-panel" aria-label="Account access">
          <div className="account-tabs">
            <button
              type="button"
              className={authMode === "login" ? "active" : ""}
              onClick={() => {
                setAuthMode("login");
                setAuthMessage("");
              }}
            >
              Login
            </button>
            <button
              type="button"
              className={authMode === "register" ? "active" : ""}
              onClick={() => {
                setAuthMode("register");
                setAuthMessage("");
              }}
            >
              Register
            </button>
          </div>
          <form className="auth-form" onSubmit={(event) => void submitAuth(event)}>
            {authMode === "register" && (
              <label>
                Name
                <input
                  value={authName}
                  onChange={(event) => setAuthName(event.target.value)}
                  required
                  autoComplete="name"
                />
              </label>
            )}
            <label>
              Email
              <input
                type="email"
                value={authEmail}
                onChange={(event) => setAuthEmail(event.target.value)}
                required
                autoComplete="email"
              />
            </label>
            <label>
              Password
              <input
                type="password"
                value={authPassword}
                onChange={(event) => setAuthPassword(event.target.value)}
                required
                minLength={8}
                autoComplete={authMode === "login" ? "current-password" : "new-password"}
              />
            </label>
            {authMessage && <p className="auth-message">{authMessage}</p>}
            <button className="primary-link auth-submit" type="submit">
              {authMode === "login" ? "Sign in" : "Create account"}
            </button>
          </form>
        </section>
      )}

      {authUser && studentDashboard && (
        <section className="account-panel dashboard-summary">
          <div>
            <p className="eyebrow">Your learning summary</p>
            <h3>Welcome back, {authUser.name}</h3>
          </div>
          <div className="dashboard-metrics">
            <div>
              <strong>{studentDashboard.assessments_completed}</strong>
              <span>Assessments</span>
            </div>
            <div>
              <strong>{studentDashboard.average_score}%</strong>
              <span>Average score</span>
            </div>
            <div>
              <strong>{studentDashboard.weak_concepts.length}</strong>
              <span>Weak concepts</span>
            </div>
          </div>
        </section>
      )}

      {authUser && teacherDashboard && (
        <section className="account-panel teacher-summary">
          <div>
            <p className="eyebrow">Teacher intelligence</p>
            <h3>Welcome back, {authUser.name}</h3>
            <p className="teacher-demo-label">
              {teacherDashboard.demonstration
                ? "Demonstration data"
                : "Registered account summary"}
            </p>
          </div>
          <div className="dashboard-metrics">
            <div>
              <strong>{teacherDashboard.student_count}</strong>
              <span>Students</span>
            </div>
            <div>
              <strong>{teacherDashboard.assessments_completed}</strong>
              <span>Assessments</span>
            </div>
            <div>
              <strong>{teacherDashboard.average_score}%</strong>
              <span>Average score</span>
            </div>
          </div>
          {teacherDashboard.common_weak_concepts.length > 0 && (
            <p className="teacher-weak-concepts">
              Common weak concepts:{" "}
              {teacherDashboard.common_weak_concepts.join(", ")}
            </p>
          )}
        </section>
      )}

      <section className="assessment-section" id="assessment">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Demo diagnostic</p>
            <h2>Try an adaptive question</h2>
          </div>
          <p>
            Answers are checked against reviewed sample content. Incorrect
            responses can lead to prerequisite questions.
          </p>
        </div>

        <div className="assessment-card">
          {!assessmentQuestion && !assessmentResult ? (
            <div className="assessment-start">
              <div>
                <span className="assessment-kicker">Concept check</span>
                <h3>Adding fractions with unlike denominators</h3>
                <p>
                  2–4 short questions · answer explanation included
                </p>
              </div>
              <button
                className="primary-link assessment-button"
                type="button"
                onClick={() => void startAssessment()}
                disabled={assessmentLoading}
              >
                {assessmentLoading ? "Starting..." : "Start demo"}
              </button>
            </div>
          ) : assessmentQuestion ? (
            <div className="assessment-question">
              <span className="assessment-kicker">
                {assessmentQuestion.difficulty} question
              </span>
              {assessmentQuestion.visual && (
                <div className="fraction-visual">
                  {assessmentQuestion.visual}
                </div>
              )}
              <h3>{assessmentQuestion.prompt}</h3>
              <div className="answer-grid">
                {assessmentQuestion.options.map((option) => (
                  <button
                    type="button"
                    key={option}
                    disabled={assessmentLoading}
                    onClick={() => void submitAnswer(option)}
                  >
                    {option}
                  </button>
                ))}
              </div>
              {assessmentFeedback && (
                <p className="assessment-feedback">{assessmentFeedback}</p>
              )}
            </div>
          ) : assessmentResult ? (
            <div className="assessment-result">
              <span className="assessment-kicker">Concept result</span>
              <div className="score-ring">
                <strong>{assessmentResult.score_percent}%</strong>
              </div>
              <h3>
                {assessmentResult.mastery_band === "secure"
                  ? "You show secure understanding"
                  : assessmentResult.mastery_band === "developing"
                    ? "Your understanding is developing"
                    : "A foundation check would help"}
              </h3>
              {assessmentResult.prerequisites_to_review.length > 0 && (
                <p>
                  Recommended prerequisite review:{" "}
                  {assessmentResult.prerequisites_to_review
                    .map((concept) => concept.name)
                    .join(", ")}
                </p>
              )}
              <button
                className="reset-button"
                type="button"
                onClick={() => {
                  setAssessmentResult(null);
                  setAssessmentFeedback("");
                }}
              >
                Reset demo
              </button>
            </div>
          ) : null}
        </div>
      </section>

      <section className="ocr-section" id="solution-check">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Check a handwritten solution</p>
            <h2>Upload your working</h2>
          </div>
          <p>
            OCR extracts the visible text, then compares it with the reviewed
            question result. A low-confidence match is never treated as proof.
          </p>
        </div>
        <div className="ocr-grid">
          <div className="ocr-upload">
            <label htmlFor="solution-image">Solution photo or screenshot</label>
            <input
              id="solution-image"
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={(event) =>
                setOcrFile(event.target.files?.[0] ?? null)
              }
            />
            <p>JPEG, PNG or WebP · maximum 10 MB</p>
            <button
              className="primary-link tutor-button"
              type="button"
              onClick={() => void checkSolutionImage()}
              disabled={ocrLoading}
            >
              {ocrLoading ? "Reading solution..." : "Check uploaded solution"}
            </button>
          </div>
          <div className="ocr-result">
            {ocrResult ? (
              <>
                <span
                  className={`ocr-status ocr-${ocrResult.uncertainty_status}`}
                >
                  {ocrResult.matches_expected
                    ? "Result matches"
                    : ocrResult.uncertainty_status === "insufficient_evidence"
                      ? "Needs manual review"
                      : "Needs review"}
                </span>
                <p className="ocr-extracted">
                  {ocrResult.extracted_text || "No readable text detected"}
                </p>
                {ocrResult.expected_answer && (
                  <p>
                    Expected: <strong>{ocrResult.expected_answer}</strong>
                  </p>
                )}
                <small>
                  OCR confidence: {ocrResult.confidence_percent}% ·{" "}
                  {ocrResult.feedback}
                </small>
              </>
            ) : (
              <div className="tutor-empty">
                <span aria-hidden="true">Aa</span>
                <p>Upload one clear image of the final working.</p>
              </div>
            )}
          </div>
        </div>
      </section>

      <section className="tutor-section" id="tutor">
        <div className="section-heading">
          <div>
            <p className="eyebrow">MathMitra tutor</p>
            <h2>Ask for an explanation</h2>
          </div>
          <p>
            The tutor explains steps and does not expose account details to the
            external provider.
          </p>
        </div>
        <div className="tutor-grid">
          <div className="tutor-input-card">
            <label htmlFor="tutor-question">Your question</label>
            <textarea
              id="tutor-question"
              value={tutorQuestion}
              onChange={(event) => setTutorQuestion(event.target.value)}
              rows={4}
            />
            <button
              className="primary-link tutor-button"
              type="button"
              onClick={() => void askTutor()}
              disabled={tutorLoading}
            >
              {tutorLoading ? "Thinking..." : "Explain step by step"}
            </button>
          </div>
          <div className="tutor-answer-card">
            {tutorResult ? (
              <>
                <span className={`source-label source-${tutorResult.source}`}>
                  {tutorResult.source === "groq"
                    ? "Groq response"
                    : "Reviewed fallback"}
                </span>
                <p>{tutorResult.answer}</p>
                <small>{tutorResult.uncertainty_notice}</small>
                {tutorResult.suggested_practice.length > 0 && (
                  <ul>
                    {tutorResult.suggested_practice.map((item) => (
                      <li key={item}>{item}</li>
                    ))}
                  </ul>
                )}
              </>
            ) : (
              <div className="tutor-empty">
                <span aria-hidden="true">½</span>
                <p>Ask a question to begin a step-by-step explanation.</p>
              </div>
            )}
          </div>
        </div>
      </section>

      <section className="video-section" id="videos">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Video companion</p>
            <h2>Find a compatible explanation</h2>
          </div>
          <p>
            Search ranking is based on the student problem and grade context.
            Results remain unverified until reviewed.
          </p>
        </div>
        <button
          className="primary-link tutor-button"
          type="button"
          onClick={() => void findVideos()}
          disabled={videoLoading}
        >
          {videoLoading ? "Searching..." : "Search compatible videos"}
        </button>
        <p className="video-notice">{videoNotice}</p>
        {videoRecommendations.length > 0 && (
          <div className="video-grid">
            {videoRecommendations.map((video) => (
              <article className="video-card" key={video.embed_url}>
                {video.embed_url && (
                  <iframe
                    src={video.embed_url}
                    title={video.title ?? "YouTube learning video"}
                    loading="lazy"
                    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                    allowFullScreen
                  />
                )}
                <div>
                  <span className="video-review">
                    {video.review_status}
                  </span>
                  <h3>{video.title}</h3>
                  <p>{video.source}</p>
                  <span className="compatibility">
                    Compatibility score: {video.compatibility_score}
                  </span>
                </div>
              </article>
            ))}
          </div>
        )}
      </section>

      <section className="visual-section" id="visual">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Visual explanation</p>
            <h2>Why denominators must match</h2>
          </div>
          <p>
            Interactive-ready diagrams should show quantity, not merely replace
            exact mathematical notation.
          </p>
        </div>
        <div className="fraction-visual-card">
          <div>
            <strong>1/4</strong>
            <div className="fraction-bar" aria-label="One quarter">
              <span className="filled quarter" />
            </div>
          </div>
          <span className="visual-plus">+</span>
          <div>
            <strong>1/2 = 2/4</strong>
            <div className="fraction-bar" aria-label="Two quarters">
              <span className="filled half" />
            </div>
          </div>
          <span className="visual-plus">=</span>
          <div>
            <strong>3/4</strong>
            <div className="fraction-bar" aria-label="Three quarters">
              <span className="filled three-quarter" />
            </div>
          </div>
        </div>
      </section>

      {demoStudent && demoTeacher && (
        <section className="demo-section" id="demo">
          <div className="section-heading">
            <div>
              <p className="eyebrow">No-login demonstration</p>
              <h2>Student and teacher views</h2>
            </div>
            <p>All figures below are isolated demonstration data.</p>
          </div>
          <div className="demo-grid">
            <article>
              <span className="demo-label">Student demo</span>
              <h3>{demoStudent.name}</h3>
              <p>
                {demoStudent.educational_level} · {demoStudent.curriculum_profile_id}
              </p>
              <strong>{demoStudent.weak_concepts.join(" · ")}</strong>
            </article>
            <article>
              <span className="demo-label">Teacher demo</span>
              <h3>{demoTeacher.student_count} sample students</h3>
              <p>
                {demoTeacher.assessments_completed} assessments ·{" "}
                {demoTeacher.average_score}% average
              </p>
              <strong>
                {demoTeacher.common_weak_concepts.join(" · ")}
              </strong>
            </article>
          </div>
          <button className="reset-button demo-reset" type="button" onClick={() => void resetDemo()}>
            Reset demo progress
          </button>
        </section>
      )}

      <section className="curriculum-section" id="curricula">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Built to grow with learners</p>
            <h2>Curriculum profiles</h2>
          </div>
          <p>Shared mathematical ideas, organised for different learning pathways.</p>
        </div>

        {apiStatus === "offline" ? (
          <p className="notice" role="alert">
            Curriculum profiles are unavailable. Start the FastAPI backend to
            connect this prototype.
          </p>
        ) : (
          <div className="profile-grid">
            {profiles.map((profile) => (
              <article className="profile-card" key={profile.id}>
                <span className={`profile-status status-${profile.status}`}>
                  {profile.status === "prototype" ? "Initial profile" : "Planned"}
                </span>
                <h3>{profile.name}</h3>
                <p>{profile.region}</p>
                <span className="profile-arrow" aria-hidden="true">↗</span>
              </article>
            ))}
          </div>
        )}
        {concepts.length > 0 && (
          <div className="concept-preview" aria-label="Available mathematical concepts">
            <span>Available concept examples</span>
            {concepts.map((concept) => (
              <strong key={concept.id}>{concept.name}</strong>
            ))}
          </div>
        )}
        <p className="disclaimer">
          Profile availability does not imply validated syllabus coverage.
          Curriculum mappings require review before educational use.
        </p>
      </section>

      <footer>
        <span>MathMitra <span aria-hidden="true">·</span> Prototype foundation</span>
        <span>Learn with understanding</span>
      </footer>
    </main>
  );
}
