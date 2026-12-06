import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

type CurriculumClass = {
  grade: number;
  label: string;
  curriculum_profile_id: string;
  chapter_data_status: "pending_academic_review";
};

type AuthUser = {
  id: string;
  name: string;
  email: string;
  role: "student" | "teacher";
  curriculum_profile_id: string;
  educational_level: string;
  selected_class: number | null;
  current_concept_id: string | null;
};

type ChapterList = {
  grade: number;
  chapters: { id: string; name: string; order: number }[];
  content_review: "pending_academic_review";
  notice: string;
};

function authHeaders(): Record<string, string> {
  const token = localStorage.getItem("mathmitra_token");
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function responseError(response: Response, fallback: string): Promise<Error> {
  try {
    const body = (await response.json()) as { detail?: string };
    return new Error(body.detail ?? fallback);
  } catch {
    return new Error(fallback);
  }
}

export default function CurriculumPage() {
  const [classes, setClasses] = useState<CurriculumClass[]>([]);
  const [selectedClass, setSelectedClass] = useState<number | null>(null);
  const [chapterList, setChapterList] = useState<ChapterList | null>(null);
  const [loading, setLoading] = useState(true);
  const [chaptersLoading, setChaptersLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [accountRole, setAccountRole] = useState<
    "loading" | "anonymous" | "student" | "teacher"
  >("loading");
  const [feedback, setFeedback] = useState("");

  useEffect(() => {
    let active = true;

    async function loadCurriculum() {
      try {
        const classesResponse = await fetch("/api/v1/curriculum/classes");
        if (!classesResponse.ok) {
          throw await responseError(classesResponse, "Unable to load available classes.");
        }
        const classData = (await classesResponse.json()) as {
          classes: CurriculumClass[];
        };
        const headers = authHeaders();
        let currentClass: number | null = null;
        let role: "anonymous" | "student" | "teacher" = "anonymous";
        if (headers.Authorization) {
          const profileResponse = await fetch("/api/v1/auth/me", { headers });
          if (!profileResponse.ok) {
            throw await responseError(profileResponse, "Unable to load your student profile.");
          }
          const profile = (await profileResponse.json()) as AuthUser;
          role = profile.role;
          if (profile.role === "student") currentClass = profile.selected_class;
        }
        if (active) {
          setClasses(classData.classes);
          setSelectedClass(currentClass);
          setAccountRole(role);
          setFeedback("");
        }
      } catch (error) {
        if (active) {
          setFeedback(
            error instanceof Error ? error.message : "Unable to load the curriculum.",
          );
        }
      } finally {
        if (active) setLoading(false);
      }
    }

    void loadCurriculum();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (selectedClass === null) {
      setChapterList(null);
      setChaptersLoading(false);
      return;
    }

    let active = true;
    async function loadChapters() {
      setChaptersLoading(true);
      try {
        const response = await fetch(
          `/api/v1/curriculum/classes/${selectedClass}/chapters`,
        );
        if (!response.ok) {
          throw await responseError(response, "Unable to load chapters.");
        }
        const data = (await response.json()) as ChapterList;
        if (active) setChapterList(data);
      } catch (error) {
        if (active) {
          setChapterList(null);
          setFeedback(
            error instanceof Error ? error.message : "Unable to load chapters.",
          );
        }
      } finally {
        if (active) setChaptersLoading(false);
      }
    }

    void loadChapters();
    return () => {
      active = false;
    };
  }, [selectedClass]);

  async function saveClass(grade: number) {
    const headers = authHeaders();
    if (!headers.Authorization) {
      setFeedback("Sign in as a student before saving your class.");
      return;
    }
    setSaving(true);
    setFeedback("");
    try {
      const response = await fetch("/api/v1/student/class", {
        method: "PUT",
        headers: { "Content-Type": "application/json", ...headers },
        body: JSON.stringify({ grade }),
      });
      if (!response.ok) {
        throw await responseError(response, "Unable to save your class.");
      }
      const profile = (await response.json()) as AuthUser;
      setSelectedClass(profile.selected_class);
      setFeedback(`Your class selection is saved as Class ${grade}.`);
    } catch (error) {
      setFeedback(error instanceof Error ? error.message : "Unable to save your class.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <main className="workspace-page" id="main-content">
      <header className="workspace-header">
        <Link to="/" className="brand">MathMitra</Link>
        <nav aria-label="Learning navigation">
          <Link to="/learn">Learning paths</Link>
          <Link to="/teacher">Teacher workspace</Link>
        </nav>
      </header>
      <section className="workspace-card">
        <p className="eyebrow">NCERT curriculum · Classes 6–8</p>
        <h1>Choose your class</h1>
        {loading ? (
          <p role="status">Loading your curriculum...</p>
        ) : (
          <>
            <label htmlFor="student-class">Class</label>
            <select
              id="student-class"
              value={selectedClass ?? ""}
              disabled={saving || classes.length === 0 || accountRole !== "student"}
              onChange={(event) => {
                const grade = Number(event.target.value);
                if (classes.some((item) => item.grade === grade)) {
                  void saveClass(grade);
                }
              }}
            >
              <option value="" disabled>Select a class</option>
              {classes.map((item) => (
                <option key={item.grade} value={item.grade}>{item.label}</option>
              ))}
            </select>
            {accountRole === "anonymous" && (
              <p>
                <Link to="/">Sign in as a student</Link> to save your selection across sessions.
              </p>
            )}
            {accountRole === "teacher" && (
              <p>Class selection is available to student accounts.</p>
            )}
          </>
        )}
        {feedback && <p className="workspace-feedback" role="status">{feedback}</p>}
        {chapterList && (
          <section aria-labelledby="chapter-list-heading">
            <h2 id="chapter-list-heading">Class {chapterList.grade} chapters</h2>
            {chapterList.chapters.length > 0 ? (
              <ol className="chapter-list">
                {chapterList.chapters.map((chapter) => (
                  <li key={chapter.id}>{chapter.order}. {chapter.name}</li>
                ))}
              </ol>
            ) : (
              <div className="curriculum-review-notice" role="status">
                <strong>Chapter list awaiting academic review</strong>
                <p>{chapterList.notice}</p>
              </div>
            )}
          </section>
        )}
        {chaptersLoading && <p role="status">Loading chapter information...</p>}
        <section className="available-learning" aria-labelledby="available-learning-heading">
          <h2 id="available-learning-heading">Existing learning workspace</h2>
          <p>
            The current prototype has concept-based learning activities, but they
            have not yet been mapped to verified NCERT chapters for your class.
          </p>
          <Link className="curriculum-link" to="/learn">Open concept learning</Link>
        </section>
      </section>
    </main>
  );
}
