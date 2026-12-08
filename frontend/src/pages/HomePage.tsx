import { useEffect, useState } from "react";
import type { FormEvent } from "react";
import { Link } from "react-router-dom";
import katex from "katex";
import "katex/dist/katex.min.css";
import { useLanguage } from "../LanguageContext";

type CurriculumProfile = {
  id: string;
  name: string;
  region: string;
  status: "prototype" | "planned";
  levels: string[];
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
  confidence_pattern: string;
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
  selected_class?: number | null;
  current_concept_id?: string | null;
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
  topic_mastery: TopicMasterySummary[];
};

type TopicMasterySummary = {
  concept_id: string;
  concept_name: string;
  assessment_count: number;
  average_score: number;
  status: "in_progress" | "mastered";
  last_assessed: string;
};

type BugBankResponse = {
  entries: {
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
  }[];
  confidence_patterns: Record<string, number>;
};

type BugBankEntryDetails = {
  id: string;
  concept_name: string;
  error_tag: string;
  next_review_at: string | null;
  count: number;
  priority: "low" | "medium" | "high" | "critical";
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

type TutorResponse = {
  answer: string;
  source: "groq" | "reviewed_fallback";
  uncertainty_notice: string;
  suggested_practice: string[];
  hint_level: "nudge" | "concept_hint" | "worked_step" | "full_solution";
  solution_steps: string[];
  steps_verified: boolean;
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

type OCRLine = {
  line_id: string;
  latex: string;
  confidence: number | null;
  bbox: { x: number; y: number; width: number; height: number };
  confirmed: boolean;
};

type VerifiedLine = {
  line_id: string;
  latex: string;
  status: "valid" | "invalid" | "unverifiable";
  message: string;
  error_hypotheses: string[];
};

type SolutionLineAnalysis = {
  line_id: string;
  status: "valid" | "invalid" | "unverifiable";
  ai_hint: string;
};

const EDUCATIONAL_LEVEL_LABELS: Record<string, string> = {
  primary: "Primary (Classes 1-5)",
  middle: "Middle school (Classes 6-8)",
  secondary: "Secondary (Classes 9-10)",
  senior_secondary: "Senior secondary (Classes 11-12)",
  undergraduate: "Undergraduate (custom pathway)",
};

export default function HomePage() {
  const { language } = useLanguage();
  const isHindi = language === "hi";
  const [profiles, setProfiles] = useState<CurriculumProfile[]>([]);
  const [concepts, setConcepts] = useState<Concept[]>([]);
  const [apiStatus, setApiStatus] = useState<"loading" | "connected" | "offline">(
    "loading",
  );
  const [assessmentQuestion, setAssessmentQuestion] =
    useState<AssessmentQuestion | null>(null);
  const [assessmentId, setAssessmentId] = useState("");
  const [assessmentOwnerToken, setAssessmentOwnerToken] = useState("");
  const [assessmentFeedback, setAssessmentFeedback] = useState("");
  const [selectedAssessmentAnswer, setSelectedAssessmentAnswer] = useState("");
  const [assessmentConfidence, setAssessmentConfidence] = useState<number | null>(
    null,
  );
  const [assessmentResult, setAssessmentResult] =
    useState<AssessmentResult | null>(null);
  const [assessmentLoading, setAssessmentLoading] = useState(false);
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [authToken, setAuthToken] = useState(
    () => localStorage.getItem("mathmitra_token") ?? "",
  );
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [authRole, setAuthRole] = useState<"student" | "teacher">("student");
  const [authCurriculumProfileId, setAuthCurriculumProfileId] =
    useState("in-ncert-cbse");
  const [authEducationalLevel, setAuthEducationalLevel] = useState("middle");
  const [authOpen, setAuthOpen] = useState(false);
  const [authName, setAuthName] = useState("");
  const [authEmail, setAuthEmail] = useState("");
  const [authPassword, setAuthPassword] = useState("");
  const [authMessage, setAuthMessage] = useState("");
  const [studentDashboard, setStudentDashboard] =
    useState<StudentDashboard | null>(null);
  const [bugBank, setBugBank] = useState<BugBankResponse | null>(null);
  const [bugBankEntryDetails, setBugBankEntryDetails] =
    useState<BugBankEntryDetails | null>(null);
  const [bugBankEntryMessage, setBugBankEntryMessage] = useState("");
  const [tutorQuestion, setTutorQuestion] = useState(
    "How do I add 1/4 and 1/2?",
  );
  const [tutorResult, setTutorResult] = useState<TutorResponse | null>(null);
  const [tutorLoading, setTutorLoading] = useState(false);
  const [selectedTopic, setSelectedTopic] = useState("adding-unlike-fractions");
  const [demoStudent, setDemoStudent] = useState<DemoStudent | null>(null);
  const [demoTeacher, setDemoTeacher] = useState<DemoTeacher | null>(null);
  const [demoRole, setDemoRole] = useState<"student" | "teacher" | null>(null);
  const [demoNotice, setDemoNotice] = useState("");
  const [demoResetting, setDemoResetting] = useState(false);
  const [teacherDashboard, setTeacherDashboard] =
    useState<TeacherDashboard | null>(null);
  const [videoRecommendations, setVideoRecommendations] =
    useState<VideoRecommendation[]>([]);
  const [videoNotice, setVideoNotice] = useState(
    "Search for a compatible explanation.",
  );
  const [videoLoading, setVideoLoading] = useState(false);
  const [ocrFile, setOcrFile] = useState<File | null>(null);
  const [ocrFiles, setOcrFiles] = useState<File[]>([]);
  const [ocrLines, setOcrLines] = useState<OCRLine[]>([]);
  const [verifiedLines, setVerifiedLines] = useState<VerifiedLine[]>([]);
  const [solutionLineAnalyses, setSolutionLineAnalyses] = useState<SolutionLineAnalysis[]>([]);
  const [ocrNotice, setOcrNotice] = useState("");
  const [ocrLoading, setOcrLoading] = useState(false);
  const [solutionAnalysisId, setSolutionAnalysisId] = useState("");
  const [solutionChallenge, setSolutionChallenge] = useState("");
  const registrationProfiles = profiles.filter(
    (profile) => profile.status === "prototype",
  );
  const selectedRegistrationProfile = registrationProfiles.find(
    (profile) => profile.id === authCurriculumProfileId,
  );
  const isDemoStudent = demoRole === "student";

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
      setBugBank(null);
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
            const bugBankResponse = await fetch(
              "/api/v1/student/bug-bank",
              { headers },
            );
            if (bugBankResponse.ok) {
              setBugBank((await bugBankResponse.json()) as BugBankResponse);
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
              role: authRole,
              curriculum_profile_id: authCurriculumProfileId,
              educational_level: authEducationalLevel,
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
    setBugBank(null);
    setBugBankEntryDetails(null);
    setTeacherDashboard(null);
  }

  async function loadBugBankEntry(entryId: string) {
    setBugBankEntryMessage("");
    try {
      const response = await fetch(`/api/v1/student/bug-bank/${entryId}`, {
        headers: { Authorization: `Bearer ${authToken}` },
      });
      const data = (await response.json()) as BugBankEntryDetails & { detail?: string };
      if (!response.ok) {
        throw new Error(data.detail ?? "Unable to load mistake history.");
      }
      setBugBankEntryDetails(data);
    } catch (error) {
      setBugBankEntryMessage(
        error instanceof Error ? error.message : "Unable to load mistake history.",
      );
    }
  }

  async function resetDemo() {
    setDemoResetting(true);
    setDemoNotice("");
    try {
      const resetResponse = await fetch("/api/v1/demo/reset", { method: "POST" });
      if (!resetResponse.ok) throw new Error("Unable to reset demo progress.");
      const [studentResponse, teacherResponse] = await Promise.all([
        fetch("/api/v1/demo/student"),
        fetch("/api/v1/demo/teacher"),
      ]);
      if (!studentResponse.ok || !teacherResponse.ok) {
        throw new Error("Demo summaries could not be reloaded.");
      }
      const [student, teacher] = await Promise.all([
        studentResponse.json() as Promise<DemoStudent>,
        teacherResponse.json() as Promise<DemoTeacher>,
      ]);
      setDemoStudent(student);
      setDemoTeacher(teacher);
      setAssessmentId("");
      setAssessmentOwnerToken("");
      setAssessmentResult(null);
      setAssessmentFeedback("");
      setAssessmentQuestion(null);
      setSelectedAssessmentAnswer("");
      setAssessmentConfidence(null);
      setDemoNotice("Sample data restored. Saved assessment records were not deleted.");
    } catch (error) {
      setDemoNotice(
        error instanceof Error ? error.message : "Unable to reset demo progress.",
      );
    } finally {
      setDemoResetting(false);
    }
  }

  function switchDemoRole(role: "student" | "teacher" | null) {
    setDemoRole(role);
    setAssessmentQuestion(null);
    setAssessmentId("");
    setAssessmentOwnerToken("");
    setAssessmentFeedback("");
    setSelectedAssessmentAnswer("");
    setAssessmentConfidence(null);
    setAssessmentResult(null);
    setOcrFile(null);
    setOcrFiles([]);
    setOcrLines([]);
    setVerifiedLines([]);
    setSolutionLineAnalyses([]);
    setSolutionAnalysisId("");
    setSolutionChallenge("");
    setOcrNotice("");
    if (role) {
      const target = document.getElementById(
        role === "student" ? "assessment" : "demo",
      );
      target?.scrollIntoView?.({ behavior: "smooth" });
    }
  }

  async function startAssessment() {
    setAssessmentLoading(true);
    setAssessmentFeedback("");
    setAssessmentResult(null);
    setSelectedAssessmentAnswer("");
    setAssessmentConfidence(null);
    setOcrFile(null);
    setOcrFiles([]);
    setOcrLines([]);
    setVerifiedLines([]);
    setSolutionLineAnalyses([]);
    setSolutionAnalysisId("");
    setSolutionChallenge("");
    setOcrNotice("");
    try {
      const sessionToken = isDemoStudent ? "" : authToken;
      const response = await fetch("/api/v1/assessments/start", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(sessionToken
            ? { Authorization: `Bearer ${sessionToken}` }
            : {}),
        },
        body: JSON.stringify({ concept_id: selectedTopic }),
      });
      if (!response.ok) throw new Error("Unable to start the assessment.");
      const data = (await response.json()) as {
        assessment_id: string;
        owner_token?: string | null;
        question: AssessmentQuestion;
      };
      setAssessmentId(data.assessment_id);
      setAssessmentOwnerToken(data.owner_token ?? "");
      setAssessmentQuestion(data.question);
    } catch {
      setAssessmentFeedback("The demo assessment could not be started.");
    } finally {
      setAssessmentLoading(false);
    }
  }

  async function submitAnswer(response: string, confidenceBefore: number) {
    if (!assessmentQuestion) return;
    setAssessmentLoading(true);
    try {
      const sessionToken = isDemoStudent ? "" : authToken;
      const apiResponse = await fetch("/api/v1/assessments/answer", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(sessionToken
            ? { Authorization: `Bearer ${sessionToken}` }
            : { "X-Assessment-Owner-Token": assessmentOwnerToken }),
        },
        body: JSON.stringify({
          assessment_id: assessmentId,
          question_id: assessmentQuestion.id,
          response,
          working_text:
            ocrLines.length > 0 && ocrLines.every((line) => line.confirmed)
              ? ocrLines.map((line) => line.latex).join("\n")
              : null,
          confidence_before: confidenceBefore,
        }),
      });
      if (!apiResponse.ok) throw new Error("Unable to record the answer.");
      const data = (await apiResponse.json()) as AssessmentAnswer;
      setAssessmentFeedback(
        `${data.confidence_pattern.replace(/_/g, " ")}. ${
          data.correct ? "Correct." : "Not quite."
        } ${data.explanation}`,
      );
      if (data.complete) {
        const resultsResponse = await fetch(
          `/api/v1/assessments/results/${assessmentId}`,
          {
            headers: sessionToken
              ? { Authorization: `Bearer ${sessionToken}` }
              : { "X-Assessment-Owner-Token": assessmentOwnerToken },
          },
        );
        if (!resultsResponse.ok) throw new Error("Unable to load results.");
        setAssessmentResult(
          (await resultsResponse.json()) as AssessmentResult,
        );
        if (sessionToken) {
          const dashboardResponse = await fetch(
            "/api/v1/student/dashboard",
            { headers: { Authorization: `Bearer ${sessionToken}` } },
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
      }
      setSelectedAssessmentAnswer("");
      setAssessmentConfidence(null);
      setOcrFile(null);
      setOcrFiles([]);
      setOcrLines([]);
      setVerifiedLines([]);
      setSolutionLineAnalyses([]);
      setSolutionAnalysisId("");
      setSolutionChallenge("");
      setOcrNotice("");
    } catch {
      setAssessmentFeedback("An answer could not be recorded. Please try again.");
    } finally {
      setAssessmentLoading(false);
    }
  }

  async function askTutor(hintLevel: TutorResponse["hint_level"] = "nudge") {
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
          topic: selectedTopic,
          hint_level: hintLevel,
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
          ...concepts
            .filter((concept) => concept.id === selectedTopic)
            .map((concept) => `Review: ${concept.name}`),
        ],
        hint_level: hintLevel,
        solution_steps: [],
        steps_verified: false,
      });
    } finally {
      setTutorLoading(false);
    }
  }

  async function findVideos() {
    setVideoLoading(true);
    try {
      const params = new URLSearchParams({
        topic: selectedTopic,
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
    if (
      !assessmentQuestion
      || !selectedAssessmentAnswer
      || assessmentConfidence === null
    ) {
      setOcrNotice("Answer the question and select your confidence before uploading working.");
      return;
    }
    if (!authToken && !isDemoStudent) {
      setOcrNotice("Select See demo to upload working without signing in.");
      return;
    }
    if (ocrFiles.length === 0 && !ocrFile) {
      setOcrNotice("Choose a clear photo or screenshot before scanning.");
      return;
    }
    setOcrLoading(true);
    setOcrLines([]);
    setVerifiedLines([]);
    setSolutionLineAnalyses([]);
    setSolutionAnalysisId("");
    setOcrNotice("");
    try {
      const formData = new FormData();
      const selectedFiles = ocrFiles.length > 0 ? ocrFiles : [ocrFile].filter((file): file is File => Boolean(file));
      const pdfFiles = selectedFiles.filter((file) => file.type === "application/pdf");
      if (pdfFiles.length > 1) {
        throw new Error("Upload one PDF at a time. Split longer PDFs into 10-page ranges.");
      }
      if (pdfFiles.length === 1 && selectedFiles.length > 1) {
        throw new Error("Upload a PDF by itself, or upload image pages without a PDF.");
      }
      selectedFiles.forEach((file) => formData.append("files", file));
      const endpoint = selectedFiles.length > 1
        ? "/api/v1/ocr/scan-batch"
        : "/api/v1/ocr/scan";
      if (selectedFiles.length === 1) {
        formData.delete("files");
        formData.append("file", selectedFiles[0]);
      }
      const response = await fetch(endpoint, {
        method: "POST",
        headers: isDemoStudent || !authToken
          ? {}
          : { Authorization: `Bearer ${authToken}` },
        body: formData,
      });
      if (!response.ok) {
        const error = (await response.json()) as { detail?: string };
        throw new Error(error.detail ?? "OCR scan failed.");
      }
      const data = (await response.json()) as {
        lines: OCRLine[];
        notice: string;
      };
      setOcrLines(data.lines);
      setOcrNotice(data.notice);
    } catch (error) {
      setOcrLines([]);
      setOcrNotice(
        error instanceof Error
          ? error.message
          : "The solution image could not be scanned.",
      );
    } finally {
      setOcrLoading(false);
    }
  }

  async function verifySolutionSteps() {
    if (
      !assessmentQuestion
      || !selectedAssessmentAnswer
      || assessmentConfidence === null
    ) {
      setOcrNotice("Answer the question and select your confidence before verifying working.");
      return;
    }
    if (!authToken && !isDemoStudent) {
      setOcrNotice("Select See demo to verify working without signing in.");
      return;
    }
    setOcrLoading(true);
    try {
      const response = await fetch("/api/v1/steps/verify", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(isDemoStudent || !authToken
            ? {}
            : { Authorization: `Bearer ${authToken}` }),
        },
        body: JSON.stringify({ lines: ocrLines }),
      });
      if (!response.ok) {
        const error = (await response.json()) as { detail?: string };
        throw new Error(error.detail ?? "Step verification failed.");
      }
      const data = (await response.json()) as {
        lines: VerifiedLine[];
        notice: string;
      };
      setVerifiedLines(data.lines);
      const analysisResponse = await fetch("/api/v1/solutions/analyze", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(isDemoStudent || !authToken
            ? {}
            : { Authorization: `Bearer ${authToken}` }),
        },
        body: JSON.stringify({
          topic: assessmentQuestion.concept_id,
          lines: ocrLines,
        }),
      });
      if (analysisResponse.ok) {
        const analysis = (await analysisResponse.json()) as {
          analysis_id: string | null;
          status: "valid" | "invalid" | "unverifiable";
          explanation: string;
          next_hint: string;
          line_analyses: SolutionLineAnalysis[];
        };
        setSolutionAnalysisId(analysis.analysis_id ?? "");
        setSolutionLineAnalyses(analysis.line_analyses);
        setOcrNotice(`${data.notice} ${analysis.explanation} ${analysis.next_hint}`);
      } else {
        setOcrNotice(data.notice);
      }
    } catch (error) {
      setOcrNotice(
        error instanceof Error
          ? error.message
          : "The steps could not be verified.",
      );
    } finally {
      setOcrLoading(false);
    }
  }

  async function challengeSolutionAnalysis() {
    if (!solutionAnalysisId || solutionChallenge.trim().length < 3) return;
    try {
      const response = await fetch("/api/v1/solutions/challenge", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${authToken}`,
        },
        body: JSON.stringify({
          analysis_id: solutionAnalysisId,
          challenge: solutionChallenge.trim(),
        }),
      });
      if (!response.ok) throw new Error("Unable to record the challenge.");
      const data = (await response.json()) as { notice: string };
      setOcrNotice(data.notice);
      setSolutionChallenge("");
    } catch (error) {
      setOcrNotice(error instanceof Error ? error.message : "Challenge could not be recorded.");
    }
  }

  return (
    <main className="page-shell" id="main-content">
      <header className="topbar">
        <a className="brand" href="/" aria-label="MathMitra home">
          <span className="brand-mark" aria-hidden="true">M</span>
          <span>MathMitra</span>
        </a>
        <nav className="app-nav" aria-label="Main navigation">
          <a href="#features">{isHindi ? "सुविधाएँ" : "Explore"}</a>
          <Link to="/learn">{isHindi ? "सीखें" : "Learning paths"}</Link>
          <Link to="/curriculum">{isHindi ? "पाठ्यक्रम" : "Curriculum"}</Link>
          <Link to="/teacher">{isHindi ? "शिक्षकों के लिए" : "For teachers"}</Link>
        </nav>
        <div className="topbar-actions">
          <button
            className="account-button demo-entry-button"
            type="button"
            onClick={() => switchDemoRole("student")}
          >
            {isHindi ? "डेमो देखें" : "See demo"}
          </button>
          {demoRole && (
            <div
              className="demo-role-switch"
              role="group"
              aria-label={isHindi ? "डेमो भूमिका चुनें" : "Choose demo role"}
            >
              <button
                type="button"
                aria-pressed={demoRole === "student"}
                onClick={() => switchDemoRole("student")}
              >
                {isHindi ? "विद्यार्थी" : "Student"}
              </button>
              <button
                type="button"
                aria-pressed={demoRole === "teacher"}
                onClick={() => switchDemoRole("teacher")}
              >
                {isHindi ? "शिक्षक" : "Teacher"}
              </button>
              <button
                className="demo-exit-button"
                type="button"
                onClick={() => switchDemoRole(null)}
              >
                {isHindi ? "डेमो छोड़ें" : "Exit demo"}
              </button>
            </div>
          )}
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
        <p className="eyebrow">
          {isHindi ? "हर विद्यार्थी के लिए गणित का साथी" : "A mathematics mentor for every learner"}
        </p>
        <h1>
          {isHindi
            ? <>गणित को समझें।<br /><span>हर कदम आगे बढ़ें।</span></>
            : <>Understand the why.<br /><span>Grow with every step.</span></>}
        </h1>
        <p className="hero-copy">
          {isHindi
            ? "अपनी गति से अभ्यास करें, चरण-दर-चरण मदद पाएँ, हल जाँचें और जानें कि आगे किस पर ध्यान देना है।"
            : "Practise at your pace, get step-by-step math help, check your working, and discover what to focus on next — all in one place."}
        </p>
        <a className="primary-link" href="#features">
          {isHindi ? "सभी सुविधाएँ देखें" : "Explore all features"} <span aria-hidden="true">↓</span>
        </a>
        <div className="hero-art" aria-hidden="true">
          <div className="math-cube-scene">
            <div className="math-cube">
              <span className="math-cube-face">π</span>
              <span className="math-cube-face">∑</span>
              <span className="math-cube-face">√</span>
              <span className="math-cube-face">x²</span>
              <span className="math-cube-face">∫</span>
              <span className="math-cube-face">∞</span>
            </div>
          </div>
        </div>
      </section>

      <section className="feature-hub" id="features" aria-labelledby="feature-hub-title">
        <div className="section-heading">
          <div>
            <p className="eyebrow">{isHindi ? "आपके सीखने के उपकरण" : "Your learning toolkit"}</p>
            <h2 id="feature-hub-title">
              {isHindi ? "गणित सीखने के लिए सब कुछ एक जगह" : "Everything you need to make math click"}
            </h2>
          </div>
          <p>
            {isHindi
              ? "जहाँ मदद चाहिए, वहीं से शुरू करें। हर टूल बस एक क्लिक दूर है।"
              : "Pick up where you need help. Every tool is one click away."}
          </p>
        </div>
        <div className="feature-grid">
          <a className="feature-card feature-card-practice" href="#assessment">
            <span className="feature-card-top"><span className="feature-icon" aria-hidden="true">∑</span><span className="feature-number">01</span></span>
            <span className="feature-card-title">{isHindi ? "अनुकूल अभ्यास" : "Adaptive practice"}</span>
            <span className="feature-card-copy">{isHindi ? "अपने विषय के अनुसार सवाल हल करें और धीरे-धीरे महारत पाएँ।" : "Try questions matched to your topic and build mastery step by step."}</span>
            <span className="feature-card-link">{isHindi ? "सवाल आज़माएँ" : "Try a question"} <span aria-hidden="true">↗</span></span>
          </a>
          <a className="feature-card feature-card-tutor" href="#tutor">
            <span className="feature-card-top"><span className="feature-icon" aria-hidden="true">✳</span><span className="feature-number">02</span></span>
            <span className="feature-card-title">{isHindi ? "AI गणित ट्यूटर" : "AI math tutor"}</span>
            <span className="feature-card-copy">{isHindi ? "अटकने पर संकेत, अवधारणा की मदद या हल का चरण माँगें।" : "Ask for a nudge, a concept hint, or a worked step when you get stuck."}</span>
            <span className="feature-card-link">{isHindi ? "मदद माँगें" : "Ask for help"} <span aria-hidden="true">↗</span></span>
          </a>
          <a className="feature-card feature-card-check" href="#solution-check">
            <span className="feature-card-top"><span className="feature-icon" aria-hidden="true">✓</span><span className="feature-number">03</span></span>
            <span className="feature-card-title">{isHindi ? "अपना हल जाँचें" : "Check your working"}</span>
            <span className="feature-card-copy">{isHindi ? "हल की तस्वीर अपलोड करें और हर चरण की जाँच करें।" : "Upload a solution to review its transcription and verify each step."}</span>
            <span className="feature-card-link">{isHindi ? "हल जाँचें" : "Explore solution check"} <span aria-hidden="true">↗</span></span>
          </a>
          <Link className="feature-card feature-card-curriculum" to="/curriculum">
            <span className="feature-card-top"><span className="feature-icon" aria-hidden="true">▤</span><span className="feature-number">04</span></span>
            <span className="feature-card-title">{isHindi ? "आपका पाठ्यक्रम" : "Your curriculum"}</span>
            <span className="feature-card-copy">{isHindi ? "अपनी कक्षा चुनें और सीखने की सामग्री देखें।" : "Choose your class and follow learning content organised for your pathway."}</span>
            <span className="feature-card-link">{isHindi ? "पाठ्यक्रम देखें" : "Explore curriculum"} <span aria-hidden="true">↗</span></span>
          </Link>
          <Link className="feature-card feature-card-learn" to="/learn">
            <span className="feature-card-top"><span className="feature-icon" aria-hidden="true">⌘</span><span className="feature-number">05</span></span>
            <span className="feature-card-title">{isHindi ? "सीखने के रास्ते" : "Learning paths"}</span>
            <span className="feature-card-copy">{isHindi ? "अवधारणाएँ खोजें, उनके संबंध समझें और अगला पाठ चुनें।" : "Explore concepts, see how ideas connect, and find your next lesson."}</span>
            <span className="feature-card-link">{isHindi ? "सीखना शुरू करें" : "Open learning paths"} <span aria-hidden="true">↗</span></span>
          </Link>
          <Link className="feature-card feature-card-progress" to="/scores">
            <span className="feature-card-top"><span className="feature-icon" aria-hidden="true">↗</span><span className="feature-number">06</span></span>
            <span className="feature-card-title">{isHindi ? "प्रगति और टेस्ट स्कोर" : "Progress & test scores"}</span>
            <span className="feature-card-copy">{isHindi ? "अपने परिणाम देखें और जानें कि किन विषयों में सुधार हुआ है।" : "Review assessment results and see which topics are getting stronger."}</span>
            <span className="feature-card-link">{isHindi ? "स्कोर देखें" : "View your scores"} <span aria-hidden="true">↗</span></span>
          </Link>
          <Link className="feature-card feature-card-bugs" to="/bug-bank">
            <span className="feature-card-top"><span className="feature-icon" aria-hidden="true">⌁</span><span className="feature-number">07</span></span>
            <span className="feature-card-title">{isHindi ? "आपका बग बैंक" : "Your Bug Bank"}</span>
            <span className="feature-card-copy">{isHindi ? "बार-बार होने वाली गलतियाँ दोहराएँ और उन पर अभ्यास करें।" : "Revisit recurring mistakes and turn them into focused practice."}</span>
            <span className="feature-card-link">{isHindi ? "गलतियाँ देखें" : "Review mistakes"} <span aria-hidden="true">↗</span></span>
          </Link>
          <Link className="feature-card feature-card-teacher" to="/teacher">
            <span className="feature-card-top"><span className="feature-icon" aria-hidden="true">◎</span><span className="feature-number">08</span></span>
            <span className="feature-card-title">{isHindi ? "शिक्षक कार्यक्षेत्र" : "Teacher workspace"}</span>
            <span className="feature-card-copy">{isHindi ? "कक्षा की प्रगति देखें, सीखने की कमियाँ पहचानें और आगे की योजना बनाएँ।" : "See class progress, identify common gaps, and plan next steps."}</span>
            <span className="feature-card-link">{isHindi ? "शिक्षक टूल खोलें" : "Open teacher tools"} <span aria-hidden="true">↗</span></span>
          </Link>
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
              <>
                <label>
                  Name
                  <input
                    value={authName}
                    onChange={(event) => setAuthName(event.target.value)}
                    required
                    autoComplete="name"
                  />
                </label>
                <label>
                  Account type
                  <select
                    value={authRole}
                    onChange={(event) => {
                      const role = event.target.value;
                      if (role === "student" || role === "teacher") {
                        setAuthRole(role);
                      }
                    }}
                  >
                    <option value="student">Student</option>
                    <option value="teacher">Teacher</option>
                  </select>
                </label>
                <label>
                  Curriculum profile
                  <select
                    value={authCurriculumProfileId}
                    disabled={registrationProfiles.length === 0}
                    onChange={(event) => {
                      const profileId = event.target.value;
                      const profile = registrationProfiles.find(
                        (candidate) => candidate.id === profileId,
                      );
                      if (profile) {
                        setAuthCurriculumProfileId(profile.id);
                        if (profile.levels[0]) {
                          setAuthEducationalLevel(profile.levels[0]);
                        }
                      }
                    }}
                  >
                    {registrationProfiles.map((profile) => (
                      <option key={profile.id} value={profile.id}>
                        {profile.name}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Educational stage
                  <select
                    value={authEducationalLevel}
                    disabled={!selectedRegistrationProfile}
                    onChange={(event) => {
                      const level = event.target.value;
                      if (selectedRegistrationProfile?.levels.includes(level)) {
                        setAuthEducationalLevel(level);
                      }
                    }}
                  >
                    {selectedRegistrationProfile?.levels.map((level) => (
                      <option key={level} value={level}>
                        {EDUCATIONAL_LEVEL_LABELS[level] ?? level}
                      </option>
                    ))}
                  </select>
                </label>
              </>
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
            <p className="student-class-summary">
              {authUser.selected_class
                ? `Selected class: ${authUser.selected_class}`
                : "Choose your class to set up your learning path."}
            </p>
            <Link className="curriculum-link" to="/curriculum">
              {authUser.selected_class ? "View my curriculum" : "Select my class"}
            </Link>
            <Link className="curriculum-link" to="/scores">
              My Test Scores
            </Link>
            <Link className="curriculum-link" to="/bug-bank">
              My Bug Bank
            </Link>
            <Link className="curriculum-link" to="/learn#revision-center">
              Revision Centre
            </Link>
            <a className="curriculum-link" href="#topic-mastery">
              My Progress
            </a>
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

      {authUser?.role === "student" && studentDashboard && (
        <section className="account-panel topic-mastery-panel" id="topic-mastery">
          <div className="topic-mastery-heading">
            <div>
              <p className="eyebrow">My Progress</p>
              <h3>Topic mastery</h3>
            </div>
            <p>
              Mastery is based on at least three independent assessments with an
              average score of 85% or higher. Revisions and targeted practice do
              not count as independent evidence.
            </p>
          </div>
          {studentDashboard.topic_mastery.length > 0 ? (
            <ul className="topic-mastery-list">
              {studentDashboard.topic_mastery.map((topic) => (
                <li key={topic.concept_id}>
                  <div>
                    <strong>{topic.concept_name}</strong>
                    <span>
                      {topic.assessment_count} independent{" "}
                      {topic.assessment_count === 1 ? "assessment" : "assessments"}
                      {" · "}Last assessed{" "}
                      {new Date(topic.last_assessed).toLocaleDateString()}
                    </span>
                  </div>
                  <div className="topic-mastery-result">
                    <strong>{topic.average_score}%</strong>
                    <span className={`topic-mastery-status ${topic.status}`}>
                      {topic.status === "mastered" ? "Mastered" : "In progress"}
                    </span>
                  </div>
                </li>
              ))}
            </ul>
          ) : (
            <p className="topic-mastery-empty">
              Complete an assessment to start tracking topic mastery.
            </p>
          )}
        </section>
      )}

      {authUser?.role === "student" && bugBank && (
        <section className="account-panel bug-bank-panel" id="bug-bank">
          <div>
            <p className="eyebrow">Private learning reflection</p>
            <h3>Your Bug Bank</h3>
            <p>
              Mistakes are learning signals, not labels. Repeated correct work
              can move an item from improving to resolved.
            </p>
          </div>
          <div className="confidence-summary">
            {Object.entries(bugBank.confidence_patterns).map(([pattern, count]) => (
              <span key={pattern}>{pattern.replace(/_/g, " ")} · {count}</span>
            ))}
          </div>
          {bugBank.entries.length > 0 ? (
            <ul className="bug-bank-list">
              {bugBank.entries.map((entry) => (
                <li key={entry.id}>
                  <strong>{entry.concept_name}</strong> · {entry.error_tag.replace(/_/g, " ")}
                  <span>
                    {entry.priority} priority · {entry.status} · observed {entry.count} time{entry.count === 1 ? "" : "s"}
                    {entry.next_review_at
                      ? ` · next review ${new Date(entry.next_review_at).toLocaleDateString()}`
                      : ""}
                  </span>
                  <button type="button" onClick={() => void loadBugBankEntry(entry.id)}>
                    View occurrences
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <p>No recurring error patterns recorded yet. Keep practicing.</p>
          )}
          {bugBankEntryMessage && (
            <p className="workspace-feedback" role="alert">{bugBankEntryMessage}</p>
          )}
          {bugBankEntryDetails && (
            <section className="bug-bank-entry-details" aria-label="Mistake occurrence history">
              <div>
                <h4>{bugBankEntryDetails.concept_name} · {bugBankEntryDetails.error_tag.replace(/_/g, " ")}</h4>
                <p>
                  {bugBankEntryDetails.priority} priority · {bugBankEntryDetails.count} occurrence{bugBankEntryDetails.count === 1 ? "" : "s"}
                  {bugBankEntryDetails.next_review_at
                    ? ` · next review ${new Date(bugBankEntryDetails.next_review_at).toLocaleDateString()}`
                    : ""}
                </p>
              </div>
              {bugBankEntryDetails.occurrences.length > 0 ? (
                <ol>
                  {bugBankEntryDetails.occurrences.map((occurrence) => (
                    <li key={`${occurrence.question_id}-${occurrence.created_at}`}>
                      <strong>{occurrence.question_prompt}</strong>
                      <span>
                        Answer: {occurrence.response} · {occurrence.error_category.replace(/_/g, " ")} · {occurrence.priority_at_time} priority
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
                        Assessment {occurrence.assessment_id} · attempt {occurrence.attempt_id}
                      </span>
                    </li>
                  ))}
                </ol>
              ) : (
                <p>Historical attempts are recorded in the Bug Bank, but detailed occurrences were not retained.</p>
              )}
              <button type="button" onClick={() => setBugBankEntryDetails(null)}>
                Close history
              </button>
            </section>
          )}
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
            <p className="eyebrow">Adaptive diagnostic</p>
            <h2>Try an adaptive question</h2>
          </div>
          <p>
            Choose a topic and rate your confidence before correctness is shown.
            Incorrect responses can lead to prerequisite questions.
          </p>
        </div>

        <div className="assessment-card">
          {!assessmentQuestion && !assessmentResult ? (
            <div className="assessment-start">
              <div>
                <span className="assessment-kicker">Concept check</span>
                <h3>{concepts.find((item) => item.id === selectedTopic)?.name ?? "Select a topic"}</h3>
                <label className="topic-select-label" htmlFor="diagnostic-topic">
                  Topic
                </label>
                <select
                  id="diagnostic-topic"
                  value={selectedTopic}
                  onChange={(event) => setSelectedTopic(event.target.value)}
                >
                  {concepts.map((concept) => (
                    <option key={concept.id} value={concept.id}>
                      {concept.name}
                    </option>
                  ))}
                </select>
                <p>Question explanations and prerequisite review are included.</p>
              </div>
              <button
                className="primary-link assessment-button"
                type="button"
                onClick={() => void startAssessment()}
                disabled={assessmentLoading}
              >
                {assessmentLoading ? "Starting..." : "Start diagnostic"}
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
                    disabled={assessmentLoading || ocrLoading}
                    className={
                      selectedAssessmentAnswer === option
                        ? "answer-selected"
                        : ""
                    }
                    onClick={() => {
                      if (selectedAssessmentAnswer !== option) {
                        setAssessmentConfidence(null);
                        setOcrFile(null);
                        setOcrFiles([]);
                        setOcrLines([]);
                        setVerifiedLines([]);
                        setSolutionLineAnalyses([]);
                        setSolutionAnalysisId("");
                        setSolutionChallenge("");
                        setOcrNotice("");
                      }
                      setSelectedAssessmentAnswer(option);
                    }}
                  >
                    {option}
                  </button>
                ))}
              </div>
              {selectedAssessmentAnswer && (
                <div className="confidence-check">
                  <p>How sure were you before seeing the result?</p>
                  <div className="confidence-options" role="group" aria-label="Confidence before answer">
                    {[1, 2, 3, 4, 5].map((confidence) => (
                      <button
                        className={
                          assessmentConfidence === confidence
                            ? "confidence-selected"
                            : ""
                        }
                        type="button"
                        key={confidence}
                        aria-pressed={assessmentConfidence === confidence}
                        disabled={assessmentLoading || ocrLoading}
                        onClick={() => setAssessmentConfidence(confidence)}
                      >
                        {confidence}
                      </button>
                    ))}
                  </div>
                  <small>1 = guessing · 5 = very sure</small>
                </div>
              )}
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
        {assessmentQuestion && selectedAssessmentAnswer && assessmentConfidence !== null ? (
      <section className="ocr-section assessment-working-flow" id="solution-check">
        <div className="section-heading">
          <div>
            <p className="eyebrow">Recognize and verify</p>
            <h2>Upload your working</h2>
          </div>
          <p>
            Each detected line is editable and previewed as math. Confirm the
            transcription before symbolic step checking.
          </p>
        </div>
        <div className="ocr-grid">
          <div className="ocr-upload">
            <p>
              <strong>Question topic:</strong>{" "}
              {concepts.find((concept) => concept.id === assessmentQuestion?.concept_id)?.name
                ?? assessmentQuestion?.concept_id}
            </p>
            {!authToken && !isDemoStudent && (
              <p className="assessment-upload-prompt" role="status">
                Select See demo at the top to upload working without signing in.
              </p>
            )}
            <label htmlFor="solution-image">Solution photo, screenshot or PDF</label>
            <input
              key={assessmentQuestion?.id}
              id="solution-image"
              type="file"
              accept="image/jpeg,image/png,image/webp,application/pdf"
              multiple
              disabled={ocrLoading || (!authToken && !isDemoStudent)}
              onChange={(event) => {
                const files = Array.from(event.target.files ?? []);
                setOcrFiles(files);
                setOcrFile(files[0] ?? null);
                setOcrLines([]);
                setVerifiedLines([]);
                setSolutionLineAnalyses([]);
                setSolutionAnalysisId("");
                setSolutionChallenge("");
                setOcrNotice("");
              }}
            />
            <p>JPEG, PNG, WebP or PDF · PDF: up to 10 pages and 20 MB · images: up to 10 MB each</p>
            <button
              className="primary-link tutor-button"
              type="button"
              onClick={() => void checkSolutionImage()}
              disabled={ocrLoading || (!authToken && !isDemoStudent)}
            >
              {ocrLoading ? "Scanning..." : "Scan solution"}
            </button>
            {ocrLines.length > 0 && (
              <button
                className="reset-button"
                type="button"
                onClick={() => void verifySolutionSteps()}
                disabled={ocrLoading || (!authToken && !isDemoStudent)}
              >
                Verify confirmed steps
              </button>
            )}
          </div>
          <div className="ocr-result">
            {ocrLines.length === 0 ? (
              <div className="tutor-empty">
                <span aria-hidden="true">Aa</span>
                <p>{ocrNotice || "Upload a solution image to begin."}</p>
              </div>
            ) : (
              <div className="ocr-lines">
                {ocrLines.map((line) => {
                  const verification = verifiedLines.find(
                    (item) => item.line_id === line.line_id,
                  );
                  return (
                    <article
                      className={`ocr-line ${
                        verification ? `verify-${verification.status}` : ""
                      }`}
                      key={line.line_id}
                    >
                      <div className="ocr-line-header">
                        <strong>{line.line_id}</strong>
                        <span>
                          {line.confidence === null
                            ? "Confidence not provided by OCR provider"
                            : `OCR confidence ${Math.round(line.confidence * 100)}%`}
                        </span>
                      </div>
                      <label htmlFor={`latex-${line.line_id}`}>
                        Edit LaTeX transcription
                      </label>
                      <input
                        id={`latex-${line.line_id}`}
                        value={line.latex}
                        onChange={(event) => {
                          setOcrLines((current) =>
                            current.map((item) =>
                              item.line_id === line.line_id
                                ? {
                                    ...item,
                                    latex: event.target.value,
                                    confirmed: false,
                                  }
                                : item,
                            ),
                          );
                          setVerifiedLines([]);
                        }}
                      />
                      <div
                        className="latex-preview"
                        aria-label="Mathematical preview"
                        dangerouslySetInnerHTML={{
                          __html: katex.renderToString(line.latex || "\\text{empty}", {
                            displayMode: true,
                            throwOnError: false,
                            trust: false,
                          }),
                        }}
                      />
                      <small className="ocr-bbox">
                        Image area: x {line.bbox.x}, y {line.bbox.y}, w{" "}
                        {line.bbox.width}, h {line.bbox.height}
                      </small>
                      <label className="confirm-transcription">
                        <input
                          type="checkbox"
                          checked={line.confirmed}
                          onChange={(event) => {
                            setOcrLines((current) =>
                              current.map((item) =>
                                item.line_id === line.line_id
                                  ? { ...item, confirmed: event.target.checked }
                                  : item,
                              ),
                            );
                            setVerifiedLines([]);
                            setSolutionLineAnalyses([]);
                            setSolutionAnalysisId("");
                          }}
                        />
                        I confirm this line is transcribed correctly
                      </label>
                      {verification && (
                        <p className={`step-feedback step-${verification.status}`}>
                          <strong>{verification.status}</strong>: {verification.message}
                          {verification.error_hypotheses.length > 0 &&
                            ` Possible patterns: ${verification.error_hypotheses.join(", ")}.`}
                        </p>
                      )}
                      {solutionLineAnalyses.find(
                        (item) => item.line_id === line.line_id,
                      ) && (
                        <p className="ocr-line-ai-hint">
                          <strong>Line analysis:</strong>{" "}
                          {
                            solutionLineAnalyses.find(
                              (item) => item.line_id === line.line_id,
                            )?.ai_hint
                          }
                        </p>
                      )}
                    </article>
                  );
                })}
              </div>
            )}
            {ocrNotice && ocrLines.length > 0 && (
              <p className="ocr-notice">{ocrNotice}</p>
            )}
            {solutionAnalysisId && (
              <div className="solution-challenge">
                <label htmlFor="solution-challenge">
                  Challenge this diagnosis
                  <input
                    id="solution-challenge"
                    value={solutionChallenge}
                    onChange={(event) => setSolutionChallenge(event.target.value)}
                    placeholder="Explain why this step should be reconsidered"
                  />
                </label>
                <button type="button" onClick={() => void challengeSolutionAnalysis()}>
                  Record challenge
                </button>
              </div>
            )}
          </div>
        </div>
        </section>
        ) : (
          <p className="assessment-upload-prompt" id="solution-check">
            {assessmentQuestion
              ? "Answer the question and select your confidence to upload working for this question."
              : "Start a diagnostic question to upload working linked to that question."}
          </p>
        )}
        {selectedAssessmentAnswer && assessmentConfidence !== null && (
          <>
            {ocrLines.length > 0 && !ocrLines.every((line) => line.confirmed) && (
              <p className="assessment-upload-prompt" role="status">
                Confirm each scanned working line before submitting your answer.
              </p>
            )}
            <button
              className="primary-link assessment-button"
              type="button"
              disabled={
                assessmentLoading
                || ocrLoading
                || (ocrLines.length > 0 && !ocrLines.every((line) => line.confirmed))
              }
              onClick={() => {
                void submitAnswer(selectedAssessmentAnswer, assessmentConfidence);
              }}
            >
              Submit answer
            </button>
          </>
        )}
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
            <label htmlFor="tutor-topic">Current topic</label>
            <select
              id="tutor-topic"
              value={selectedTopic}
              onChange={(event) => setSelectedTopic(event.target.value)}
            >
              {concepts.map((concept) => (
                <option key={concept.id} value={concept.id}>
                  {concept.name}
                </option>
              ))}
            </select>
            <label htmlFor="tutor-question">Your question</label>
            <textarea
              id="tutor-question"
              value={tutorQuestion}
              onChange={(event) => setTutorQuestion(event.target.value)}
              rows={4}
            />
            <div className="hint-ladder">
              <button type="button" onClick={() => void askTutor("nudge")} disabled={tutorLoading}>
                Nudge
              </button>
              <button type="button" onClick={() => void askTutor("concept_hint")} disabled={tutorLoading}>
                Concept hint
              </button>
              <button type="button" onClick={() => void askTutor("worked_step")} disabled={tutorLoading}>
                Worked step
              </button>
              <button
                className="primary-link tutor-button"
                type="button"
                onClick={() => void askTutor("full_solution")}
                disabled={tutorLoading}
              >
                Show full solution
              </button>
            </div>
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
                {tutorResult.solution_steps.length > 0 && (
                  <ol className="verified-solution-steps">
                    {tutorResult.solution_steps.map((step) => (
                      <li key={step}>
                        <code>{step}</code>
                      </li>
                    ))}
                  </ol>
                )}
                {tutorResult.hint_level === "full_solution" && (
                  <strong className={tutorResult.steps_verified ? "verified-label" : "unverified-label"}>
                    {tutorResult.steps_verified
                      ? "Symbolic steps verified"
                      : "No verified solution available for this topic"}
                  </strong>
                )}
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
              <h2>
                {demoRole
                  ? `${demoRole === "student" ? "Student" : "Teacher"} demo`
                  : "Student and teacher views"}
              </h2>
            </div>
            <p>
              {demoRole === "student"
                ? "Try a question and upload working without an account. Demo progress is not saved."
                : "All figures below are isolated demonstration data."}
            </p>
          </div>
          <div className="demo-grid">
            {demoRole === "student" ? (
              <article>
                <span className="demo-label">Student demo</span>
                <h3>{demoStudent.name}</h3>
                <p>
                  {demoStudent.educational_level} · {demoStudent.curriculum_profile_id}
                </p>
                <strong>{demoStudent.weak_concepts.join(" · ")}</strong>
              </article>
            ) : demoRole === "teacher" ? (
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
            ) : (
              <p className="demo-role-prompt">
                Choose See demo at the top to explore as a student or teacher.
              </p>
            )}
          </div>
          <button className="reset-button demo-reset" type="button" onClick={() => void resetDemo()} disabled={demoResetting}>
            {demoResetting ? "Resetting demo..." : "Reset demo progress"}
          </button>
          {demoNotice && <p className="notice" role="status">{demoNotice}</p>}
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
