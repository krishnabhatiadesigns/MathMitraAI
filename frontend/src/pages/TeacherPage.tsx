import { useCallback, useEffect, useState } from "react";
import type { FormEvent } from "react";
import { Link } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

type Classroom = { id: string; name: string; grade_or_level: string };
type TopicMastery = {
  concept_id: string;
  topic_name: string;
  average_score: number;
  student_count: number;
};
type MisconceptionCell = {
  concept_id: string;
  topic_name: string;
  error_tag: string;
  count: number;
};
type ClassProgress = {
  class_name: string;
  average_score: number;
  assessment_count: number;
  topic_mastery: TopicMastery[];
  students: { id: string; name: string; email: string }[];
  misconception_heatmap: MisconceptionCell[];
};
type Worksheet = {
  concept_id: string | null;
  questions: {
    id: string;
    prompt: string;
    answer: string;
    explanation: string;
  }[];
  answers_verified: boolean;
  notice: string;
};

type Intervention = {
  id: string;
  student_id: string;
  student_name: string;
  concept_name: string;
  recommendation: string;
  status: "open" | "in_progress" | "completed" | "cancelled";
};
type StudentDetail = {
  student: { id: string; name: string; email: string };
  recent_assessments: { concept_name: string; score_percent: number; mastery_band: string }[];
  bug_bank: { concept_name: string; error_tag: string; count: number; status: string }[];
  interventions: { id: string; concept_name: string; recommendation: string; status: string }[];
};
type CompetitionInput = {
  grade: string;
  topic_name: string;
  question_text: string;
  transcription_steps: string;
};
type CompetitionPrediction = {
  predicted_root_code: string;
  status: "experimental_unverified_labels";
  notice: string;
};

const authHeaders = (): Record<string, string> => {
  const token = localStorage.getItem("mathmitra_token");
  return token ? { Authorization: `Bearer ${token}` } : {};
};

export default function TeacherPage() {
  const [isTeacher, setIsTeacher] = useState(false);
  const [classes, setClasses] = useState<Classroom[]>([]);
  const [classId, setClassId] = useState("");
  const [progress, setProgress] = useState<ClassProgress | null>(null);
  const [worksheet, setWorksheet] = useState<Worksheet | null>(null);
  const [className, setClassName] = useState("");
  const [grade, setGrade] = useState("middle");
  const [studentEmail, setStudentEmail] = useState("");
  const [studentId, setStudentId] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [interventions, setInterventions] = useState<Intervention[]>([]);
  const [studentDetail, setStudentDetail] = useState<StudentDetail | null>(null);
  const [competitionInput, setCompetitionInput] = useState<CompetitionInput>({
    grade: "8",
    topic_name: "",
    question_text: "",
    transcription_steps: "",
  });
  const [competitionPrediction, setCompetitionPrediction] =
    useState<CompetitionPrediction | null>(null);
  const [competitionBusy, setCompetitionBusy] = useState(false);
  const [competitionError, setCompetitionError] = useState("");

  const loadProgress = useCallback(async (id: string) => {
    if (!id) return;
    const response = await fetch(`/api/v1/teacher/classes/${id}/progress`, {
      headers: authHeaders(),
    });
    if (!response.ok) throw new Error("Unable to load class progress.");
    setProgress((await response.json()) as ClassProgress);
  }, []);

  const loadClasses = useCallback(async () => {
    const response = await fetch("/api/v1/teacher/classes", {
      headers: authHeaders(),
    });
    if (!response.ok) throw new Error("Sign in with a teacher account to continue.");
    const data = (await response.json()) as Classroom[];
    setClasses(data);
    setClassId((current) => current || data[0]?.id || "");
    setIsTeacher(true);
    if (data[0]?.id) await loadProgress(data[0].id);
    await loadInterventions();
  }, [loadProgress]);

  async function loadInterventions() {
    const response = await fetch("/api/v1/teacher/interventions", { headers: authHeaders() });
    if (response.ok) setInterventions((await response.json()) as Intervention[]);
  }

  async function loadStudentDetail(id: string) {
    if (!classId || !id) return;
    const response = await fetch(
      `/api/v1/teacher/classes/${classId}/students/${id}`,
      { headers: authHeaders() },
    );
    if (response.ok) setStudentDetail((await response.json()) as StudentDetail);
  }

  async function updateInterventionStatus(id: string, status: Intervention["status"]) {
    const response = await fetch(`/api/v1/teacher/interventions/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({ status }),
    });
    if (response.ok) {
      setNotice("Intervention status updated.");
      await loadInterventions();
    }
  }

  useEffect(() => {
    let active = true;
    loadClasses().catch((error: unknown) => {
      if (active) {
        setIsTeacher(false);
        setNotice(error instanceof Error ? error.message : "Teacher data unavailable.");
      }
    });
    return () => {
      active = false;
    };
  }, [loadClasses]);

  function updateCompetitionInput(field: keyof CompetitionInput, value: string) {
    setCompetitionInput((current) => ({ ...current, [field]: value }));
    setCompetitionPrediction(null);
    setCompetitionError("");
  }

  async function previewCompetitionClassifier(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setCompetitionBusy(true);
    setCompetitionPrediction(null);
    setCompetitionError("");
    try {
      const response = await fetch(
        "/api/v1/teacher/experiments/competition-classifier/predict",
        {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify(competitionInput),
        },
      );
      const data = (await response.json()) as CompetitionPrediction & { detail?: string };
      if (!response.ok) {
        throw new Error(data.detail ?? "Competition classifier preview failed.");
      }
      setCompetitionPrediction(data);
    } catch (error) {
      setCompetitionError(
        error instanceof Error ? error.message : "Competition classifier preview failed.",
      );
    } finally {
      setCompetitionBusy(false);
    }
  }

  async function createClass(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setBusy(true);
    try {
      const response = await fetch("/api/v1/teacher/classes", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({ name: className, grade_or_level: grade }),
      });
      if (!response.ok) throw new Error("Unable to create class.");
      setClassName("");
      setNotice("Class created.");
      await loadClasses();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Class creation failed.");
    } finally {
      setBusy(false);
    }
  }

  async function enrollStudent(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!classId) return;
    setBusy(true);
    try {
      const response = await fetch(
        `/api/v1/teacher/classes/${classId}/students`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json", ...authHeaders() },
          body: JSON.stringify({ student_email: studentEmail }),
        },
      );
      if (!response.ok) throw new Error("Unable to enroll this student.");
      setStudentEmail("");
      setNotice("Student enrolled.");
      await loadProgress(classId);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Enrollment failed.");
    } finally {
      setBusy(false);
    }
  }

  async function createIntervention() {
    const topic = progress?.topic_mastery[0];
    if (!classId || !studentId || !topic) return;
    setBusy(true);
    try {
      const response = await fetch("/api/v1/teacher/interventions", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({
          class_id: classId,
          student_id: studentId,
          concept_id: topic.concept_id,
          recommendation: `Review the class's lowest-scoring topic: ${topic.topic_name}.`,
        }),
      });
      if (!response.ok) throw new Error("Unable to create intervention.");
      setNotice("Remedial intervention saved.");
      await loadInterventions();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Intervention failed.");
    } finally {
      setBusy(false);
    }
  }

  async function createWorksheet() {
    if (!classId) return;
    setBusy(true);
    try {
      const response = await fetch(
        `/api/v1/teacher/classes/${classId}/remedial-worksheet`,
        { headers: authHeaders() },
      );
      if (!response.ok) {
        const error = (await response.json()) as { detail?: string };
        throw new Error(error.detail ?? "Unable to generate worksheet.");
      }
      setWorksheet((await response.json()) as Worksheet);
      setNotice("Worksheet generated from the class's lowest-scoring topic.");
    } catch (error) {
      setWorksheet(null);
      setNotice(error instanceof Error ? error.message : "Worksheet unavailable.");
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
        <p className="eyebrow">Teacher workspace</p>
        <h1>Classes, topic mastery, and interventions</h1>
        {!isTeacher ? (
          <p className="workspace-feedback" role="status">{notice || "Sign in with a teacher account."}</p>
        ) : (
          <>
            <section className="misconception-heatmap competition-experiment" aria-label="Separate competition classifier experiment">
              <p className="eyebrow">Research preview · label review pending</p>
              <h2>Competition classifier (separate experiment)</h2>
              <p>
                This teacher-only preview uses the separate competition model.
                Its labels are not independently verified; do not use its output
                to diagnose a learner or change class records. Requests are not saved.
              </p>
              <form className="competition-preview-form" onSubmit={(event) => void previewCompetitionClassifier(event)}>
                <label>
                  Grade
                  <input
                    value={competitionInput.grade}
                    maxLength={64}
                    required
                    onChange={(event) => updateCompetitionInput("grade", event.target.value)}
                  />
                </label>
                <label>
                  Topic
                  <input
                    value={competitionInput.topic_name}
                    maxLength={160}
                    required
                    onChange={(event) => updateCompetitionInput("topic_name", event.target.value)}
                  />
                </label>
                <label>
                  Question text
                  <textarea
                    value={competitionInput.question_text}
                    maxLength={4000}
                    rows={3}
                    required
                    onChange={(event) => updateCompetitionInput("question_text", event.target.value)}
                  />
                </label>
                <label>
                  Student work (transcribed)
                  <textarea
                    value={competitionInput.transcription_steps}
                    maxLength={4000}
                    rows={3}
                    required
                    onChange={(event) => updateCompetitionInput("transcription_steps", event.target.value)}
                  />
                </label>
                <button type="submit" disabled={competitionBusy}>
                  {competitionBusy ? "Running preview..." : "Preview experimental code"}
                </button>
              </form>
              {competitionError && <p className="workspace-feedback" role="alert">{competitionError}</p>}
              {competitionPrediction && (
                <p className="competition-preview-result" role="status">
                  Predicted source code: <strong>{competitionPrediction.predicted_root_code}</strong>
                  <br />
                  {competitionPrediction.notice}
                </p>
              )}
            </section>
            <form className="workspace-form" onSubmit={(event) => void createClass(event)}>
              <label>
                Create a class
                <input value={className} onChange={(event) => setClassName(event.target.value)} required />
              </label>
              <label>
                Grade or level
                <select value={grade} onChange={(event) => setGrade(event.target.value)}>
                  <option value="primary">Primary</option>
                  <option value="middle">Middle school</option>
                  <option value="secondary">Secondary</option>
                  <option value="senior-secondary">Senior secondary</option>
                  <option value="undergraduate">Undergraduate</option>
                </select>
              </label>
              <button type="submit" disabled={busy}>Create class</button>
            </form>
            {classes.length > 0 && (
              <>
                <label htmlFor="teacher-class-select">Class</label>
                <select
                  id="teacher-class-select"
                  value={classId}
                  onChange={(event) => {
                    setClassId(event.target.value);
                    setWorksheet(null);
                    void loadProgress(event.target.value).catch((error: unknown) =>
                      setNotice(error instanceof Error ? error.message : "Class data unavailable."),
                    );
                  }}
                >
                  {classes.map((classroom) => (
                    <option key={classroom.id} value={classroom.id}>
                      {classroom.name} · {classroom.grade_or_level}
                    </option>
                  ))}
                </select>
                <form className="workspace-form" onSubmit={(event) => void enrollStudent(event)}>
                  <label>
                    Enroll existing student by email
                    <input
                      type="email"
                      value={studentEmail}
                      onChange={(event) => setStudentEmail(event.target.value)}
                      required
                    />
                  </label>
                  <button type="submit" disabled={busy}>Enroll student</button>
                </form>
                {progress && (
                  <>
                    <div className="teacher-metrics">
                      <span>{progress.students.length} enrolled students</span>
                      <span>{progress.assessment_count} assessment records</span>
                      <span>{progress.average_score}% class average</span>
                    </div>
                    {progress.topic_mastery.length > 0 ? (
                      <div className="teacher-chart" aria-label="Topic-level mastery heatmap">
                        <h2>Topic mastery (class average)</h2>
                        <ResponsiveContainer width="100%" height={280}>
                          <BarChart data={progress.topic_mastery}>
                            <CartesianGrid strokeDasharray="3 3" />
                            <XAxis dataKey="topic_name" tick={{ fontSize: 10 }} />
                            <YAxis domain={[0, 100]} />
                            <Tooltip />
                            <Bar dataKey="average_score" fill="#28785f" name="Mastery %" />
                          </BarChart>
                        </ResponsiveContainer>
                      </div>
                    ) : (
                      <p>No topic-level assessment evidence is recorded for this class yet.</p>
                    )}
                    <section className="misconception-heatmap" aria-label="Misconception heatmap">
                      <h2>Misconception patterns in this class</h2>
                      {progress.misconception_heatmap.length > 0 ? (
                        <div className="heatmap-grid">
                          {progress.misconception_heatmap.map((cell) => (
                            <article
                              key={`${cell.concept_id}-${cell.error_tag}`}
                              style={{
                                backgroundColor:
                                  cell.count >= 3
                                    ? "#f5d9d4"
                                    : cell.count === 2
                                      ? "#f7eddc"
                                      : "#e6f2e9",
                              }}
                            >
                              <strong>{cell.topic_name}</strong>
                              <span>{cell.error_tag.replace(/_/g, " ")}</span>
                              <b>{cell.count}</b>
                            </article>
                          ))}
                        </div>
                      ) : (
                        <p>No misconception-tagged wrong attempts are available for this class yet.</p>
                      )}
                    </section>
                    <div className="workspace-actions">
                      <label>
                        Student for intervention
                        <select value={studentId} onChange={(event) => {
                          setStudentId(event.target.value);
                          setStudentDetail(null);
                          void loadStudentDetail(event.target.value);
                        }}>
                          <option value="">Select enrolled student</option>
                          {progress.students.map((student) => (
                            <option key={student.id} value={student.id}>{student.name}</option>
                          ))}
                        </select>
                      </label>
                      <button type="button" onClick={() => void createIntervention()} disabled={busy || !studentId || !progress.topic_mastery.length}>
                        Save remedial intervention
                      </button>
                      <button type="button" onClick={() => void createWorksheet()} disabled={busy || !progress.assessment_count}>
                        Generate verified remedial worksheet
                      </button>
                    </div>
                    {studentDetail && (
                      <section className="student-detail-panel" aria-label="Student detail">
                        <h2>{studentDetail.student.name}</h2>
                        <p>{studentDetail.student.email}</p>
                        <h3>Recent assessments</h3>
                        {studentDetail.recent_assessments.map((assessment) => (
                          <p key={`${assessment.concept_name}-${assessment.score_percent}`}>
                            {assessment.concept_name}: {assessment.score_percent}% · {assessment.mastery_band}
                          </p>
                        ))}
                        <h3>Bug Bank</h3>
                        {studentDetail.bug_bank.map((entry) => (
                          <p key={`${entry.concept_name}-${entry.error_tag}`}>
                            {entry.concept_name}: {entry.error_tag.replace(/_/g, " ")} · {entry.count} · {entry.status}
                          </p>
                        ))}
                      </section>
                    )}
                    {interventions.length > 0 && (
                      <section className="intervention-list" aria-label="Intervention tracking">
                        <h2>Intervention progress</h2>
                        {interventions.map((item) => (
                          <article key={item.id}>
                            <strong>{item.student_name}</strong>
                            <span>{item.concept_name}</span>
                            <p>{item.recommendation}</p>
                            <select
                              value={item.status}
                              aria-label={`Status for intervention ${item.id}`}
                              onChange={(event) =>
                                void updateInterventionStatus(
                                  item.id,
                                  event.target.value as Intervention["status"],
                                )
                              }
                            >
                              <option value="open">Open</option>
                              <option value="in_progress">In progress</option>
                              <option value="completed">Completed</option>
                              <option value="cancelled">Cancelled</option>
                            </select>
                          </article>
                        ))}
                      </section>
                    )}
                  </>
                )}
              </>
            )}
          </>
        )}
        {notice && isTeacher && <p className="workspace-feedback" role="status">{notice}</p>}
        {worksheet && (
          <section className="worksheet-panel">
            <h2>Remedial worksheet · {worksheet.concept_id}</h2>
            <p>{worksheet.notice} Answer keys: {worksheet.answers_verified ? "verified" : "not verified"}.</p>
            {worksheet.questions.map((question) => (
              <article key={question.id}>
                <strong>{question.prompt}</strong>
                <p>Answer: {question.answer} · {question.explanation}</p>
              </article>
            ))}
          </section>
        )}
      </section>
    </main>
  );
}
