import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { useLanguage } from "../LanguageContext";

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

type Concept = {
  id: string;
  name: string;
  description: string;
  educational_level: string;
  difficulty: string;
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

type VideoMode = "learn" | "revise";

type TopicVideoState = {
  topic: Concept;
  mode: VideoMode;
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
  const { language } = useLanguage();
  const isHindi = language === "hi";
  const [classes, setClasses] = useState<CurriculumClass[]>([]);
  const [concepts, setConcepts] = useState<Concept[]>([]);
  const [selectedClass, setSelectedClass] = useState<number | null>(null);
  const [chapterList, setChapterList] = useState<ChapterList | null>(null);
  const [loading, setLoading] = useState(true);
  const [chaptersLoading, setChaptersLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [accountRole, setAccountRole] = useState<
    "loading" | "anonymous" | "student" | "teacher"
  >("loading");
  const [feedback, setFeedback] = useState("");
  const [topicFeedback, setTopicFeedback] = useState("");
  const [topicVideos, setTopicVideos] = useState<TopicVideoState | null>(null);
  const [recommendations, setRecommendations] = useState<VideoRecommendation[]>([]);
  const [videoNotice, setVideoNotice] = useState("");
  const [videosLoading, setVideosLoading] = useState(false);
  const videoRequestId = useRef(0);

  useEffect(() => {
    let active = true;
    fetch("/api/v1/curriculum/concepts")
      .then(async (response) => {
        if (!response.ok) {
          throw await responseError(response, "Unable to load available topics.");
        }
        return (await response.json()) as { concepts: Concept[] };
      })
      .then((data) => {
        if (active) setConcepts(data.concepts);
      })
      .catch((error: unknown) => {
        if (active) {
          setTopicFeedback(
            error instanceof Error ? error.message : "Unable to load available topics.",
          );
        }
      });
    return () => {
      active = false;
    };
  }, []);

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

  async function findTopicVideos(topic: Concept, mode: VideoMode) {
    const requestId = ++videoRequestId.current;
    setTopicVideos({ topic, mode });
    setRecommendations([]);
    setVideoNotice("");
    setVideosLoading(true);
    try {
      const searchIntent = mode === "learn"
        ? "detailed full lesson step by step"
        : "one shot quick revision summary";
      const languageIntent = isHindi ? "in Hindi" : "in English";
      const params = new URLSearchParams({
        topic: topic.id,
        problem: `${topic.name} ${searchIntent} ${languageIntent}`,
        educational_level: topic.educational_level,
      });
      const response = await fetch(`/api/v1/videos/recommend?${params}`);
      if (!response.ok) {
        throw await responseError(response, "Unable to find videos for this topic.");
      }
      const data = (await response.json()) as {
        recommendations: VideoRecommendation[];
        notice: string;
      };
      if (requestId === videoRequestId.current) {
        setRecommendations(data.recommendations);
        setVideoNotice(data.notice);
      }
    } catch (error) {
      if (requestId === videoRequestId.current) {
        setVideoNotice(
          error instanceof Error ? error.message : "Unable to find videos for this topic.",
        );
      }
    } finally {
      if (requestId === videoRequestId.current) setVideosLoading(false);
    }
  }

  return (
    <main className="workspace-page" id="main-content">
      <header className="workspace-header">
        <Link to="/" className="brand">MathMitra</Link>
        <nav aria-label="Learning navigation">
          <Link to="/learn">{isHindi ? "सीखने के रास्ते" : "Learning paths"}</Link>
          <Link to="/teacher">{isHindi ? "शिक्षक कार्यक्षेत्र" : "Teacher workspace"}</Link>
        </nav>
      </header>
      <section className="workspace-card">
        <p className="eyebrow">
          {isHindi ? "NCERT पाठ्यक्रम · कक्षा 6–8" : "NCERT curriculum · Classes 6–8"}
        </p>
        <h1>{isHindi ? "अपनी कक्षा चुनें" : "Choose your class"}</h1>
        {loading ? (
          <p role="status">{isHindi ? "पाठ्यक्रम लोड हो रहा है..." : "Loading your curriculum..."}</p>
        ) : (
          <>
            <label htmlFor="student-class">{isHindi ? "कक्षा" : "Class"}</label>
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
              <option value="" disabled>{isHindi ? "कक्षा चुनें" : "Select a class"}</option>
              {classes.map((item) => (
                <option key={item.grade} value={item.grade}>{item.label}</option>
              ))}
            </select>
            {accountRole === "anonymous" && (
              <p>
                <Link to="/">{isHindi ? "विद्यार्थी के रूप में साइन इन करें" : "Sign in as a student"}</Link>
                {isHindi ? " ताकि आपकी कक्षा सुरक्षित रहे।" : " to save your selection across sessions."}
              </p>
            )}
            {accountRole === "teacher" && (
              <p>{isHindi ? "कक्षा का चयन विद्यार्थी खाते से किया जा सकता है।" : "Class selection is available to student accounts."}</p>
            )}
          </>
        )}
        {feedback && <p className="workspace-feedback" role="status">{feedback}</p>}
        {chapterList && (
          <section aria-labelledby="chapter-list-heading">
            <h2 id="chapter-list-heading">
              {isHindi ? `कक्षा ${chapterList.grade} के अध्याय` : `Class ${chapterList.grade} chapters`}
            </h2>
            {chapterList.chapters.length > 0 ? (
              <ol className="chapter-list">
                {chapterList.chapters.map((chapter) => (
                  <li key={chapter.id}>
                    <details className="curriculum-topic">
                      <summary>{chapter.order}. {chapter.name}</summary>
                      <p>
                        {isHindi
                          ? "इस अध्याय के लिए सत्यापित विषय मानचित्र उपलब्ध होने पर वीडियो विकल्प दिखेंगे।"
                          : "Video options will appear when verified topics are available for this chapter."}
                      </p>
                    </details>
                  </li>
                ))}
              </ol>
            ) : (
              <div className="curriculum-review-notice" role="status">
                <strong>{isHindi ? "अध्याय सूची अकादमिक समीक्षा की प्रतीक्षा में है" : "Chapter list awaiting academic review"}</strong>
                <p>{chapterList.notice}</p>
              </div>
            )}
          </section>
        )}
        {chaptersLoading && <p role="status">Loading chapter information...</p>}
        <section className="available-topics" aria-labelledby="available-topics-heading">
          <div>
            <p className="eyebrow">{isHindi ? "अपनी सीखने की शैली चुनें" : "Choose how you want to study"}</p>
            <h2 id="available-topics-heading">
              {isHindi ? "उपलब्ध गणित विषय" : "Available math topics"}
            </h2>
            <p className="available-topics-intro">
              {isHindi
                ? "कोई विषय खोलें, फिर विस्तृत पाठ के लिए Learn या त्वरित दोहराव के लिए Revise चुनें।"
                : "Open a topic, then choose Learn for a detailed lesson or Revise for a quick one-shot recap."}
            </p>
          </div>
          {topicFeedback && <p className="workspace-feedback" role="alert">{topicFeedback}</p>}
          {concepts.length > 0 ? (
            <div className="available-topic-list">
              {concepts.map((topic) => {
                const isSelected = topicVideos?.topic.id === topic.id;
                return (
                  <details className="curriculum-topic" key={topic.id}>
                    <summary>
                      <span>
                        <strong>{topic.name}</strong>
                        <small>{topic.difficulty.replace(/_/g, " ")}</small>
                      </span>
                      <span className="topic-expand" aria-hidden="true">+</span>
                    </summary>
                    <p>{topic.description}</p>
                    <div className="topic-mode-actions">
                      <button
                        type="button"
                        aria-pressed={isSelected && topicVideos?.mode === "learn"}
                        onClick={() => void findTopicVideos(topic, "learn")}
                      >
                        {isHindi ? "विस्तार से सीखें" : "Learn"}
                        <small>{isHindi ? "विस्तृत पाठ वीडियो" : "Detailed lesson videos"}</small>
                      </button>
                      <button
                        type="button"
                        aria-pressed={isSelected && topicVideos?.mode === "revise"}
                        onClick={() => void findTopicVideos(topic, "revise")}
                      >
                        {isHindi ? "दोहराएँ" : "Revise"}
                        <small>{isHindi ? "वन-शॉट दोहराव" : "One-shot revision"}</small>
                      </button>
                    </div>
                    {isSelected && (
                      <section className="topic-video-results" aria-live="polite">
                        <div className="topic-video-heading">
                          <div>
                            <p className="eyebrow">
                              {topicVideos.mode === "learn"
                                ? (isHindi ? "विस्तृत सीखने के वीडियो" : "Detailed learning videos")
                                : (isHindi ? "वन-शॉट रिविज़न वीडियो" : "One-shot revision videos")}
                            </p>
                            <h3>{topicVideos.topic.name}</h3>
                          </div>
                          <span className="topic-video-mode">
                            {topicVideos.mode === "learn"
                              ? (isHindi ? "सीखें" : "Learn")
                              : (isHindi ? "दोहराएँ" : "Revise")}
                          </span>
                        </div>
                        {videosLoading ? (
                          <p role="status">{isHindi ? "वीडियो खोजे जा रहे हैं..." : "Searching for videos..."}</p>
                        ) : (
                          <>
                            {videoNotice && <p className="video-notice">{videoNotice}</p>}
                            {recommendations.length > 0 && (
                              <div className="video-grid">
                                {recommendations.map((video) => (
                                  <article className="video-card" key={video.embed_url ?? video.title}>
                                    {video.embed_url && (
                                      <iframe
                                        src={video.embed_url}
                                        title={video.title ?? (isHindi ? "गणित सीखने का वीडियो" : "Math learning video")}
                                        loading="lazy"
                                        allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                                        allowFullScreen
                                      />
                                    )}
                                    <div>
                                      <span className="video-review">{video.review_status}</span>
                                      <h3>{video.title ?? (isHindi ? "शीर्षक उपलब्ध नहीं" : "Title unavailable")}</h3>
                                      <p>{video.source}</p>
                                    </div>
                                  </article>
                                ))}
                              </div>
                            )}
                          </>
                        )}
                      </section>
                    )}
                  </details>
                );
              })}
            </div>
          ) : !topicFeedback ? (
            <p role="status">{isHindi ? "अभी कोई विषय उपलब्ध नहीं है।" : "No topics are available yet."}</p>
          ) : null}
        </section>
        <section className="available-learning" aria-labelledby="available-learning-heading">
          <h2 id="available-learning-heading">
            {isHindi ? "मौजूदा सीखने का कार्यक्षेत्र" : "Existing learning workspace"}
          </h2>
          <p>
            {isHindi
              ? "अभी उपलब्ध अवधारणा-आधारित गतिविधियाँ आपकी कक्षा के सत्यापित NCERT अध्यायों से नहीं जुड़ी हैं।"
              : "The current prototype has concept-based learning activities, but they have not yet been mapped to verified NCERT chapters for your class."}
          </p>
          <Link className="curriculum-link" to="/learn">
            {isHindi ? "अवधारणा-आधारित सीखना खोलें" : "Open concept learning"}
          </Link>
        </section>
      </section>
    </main>
  );
}
