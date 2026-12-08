import json
import hashlib
import os
import re
import secrets
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Literal
from urllib.parse import quote
from uuid import uuid4

import joblib
import httpx
import sympy as sp
from groq import APIError
from dotenv import load_dotenv
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session
from starlette.datastructures import Headers

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from .auth import (
    create_access_token,
    get_current_user,
    get_optional_user,
    hash_password,
    validate_secret_configuration,
    verify_password,
)
from .database import Base, engine, get_db
from .misconception_model import (
    load_setfit_model_metadata,
    predict_setfit_misconception,
)
from .models import (
    AssessmentAttempt,
    AssessmentHistory,
    AssessmentSession,
    AssessmentWorkingUpload,
    BugBankEntry,
    BugBankOccurrence,
    ClassRoom,
    MasteryRecord,
    MisconceptionPrediction,
    StudentClass,
    TeacherIntervention,
    TutorSession,
    SolutionAnalysis,
    User,
    VideoRecommendationCache,
)
from .ocr.pipeline import scan_lines, segment_lines
from .ocr.pdf import (
    MAX_PDF_BYTES,
    PDFInputError,
    PDFLimitError,
    render_pdf_pages,
)
from .ocr.providers import get_ocr_provider


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from ml.competition_features import build_model_text
from ml.misconception_text import build_setfit_text

CURRICULUM_PROFILES_PATH = WORKSPACE_ROOT / "curriculum" / "profiles.json"
CONCEPTS_PATH = WORKSPACE_ROOT / "curriculum" / "concepts" / "fractions.json"
QUESTIONS_PATH = WORKSPACE_ROOT / "curriculum" / "concepts" / "questions.json"
SUPPORTED_NCERT_CLASSES = (6, 7, 8)
MASTERY_MIN_ASSESSMENTS = 3
MASTERY_SCORE_THRESHOLD = 85
_setfit_model_setting = os.getenv("MATHMITRA_SETFIT_MODEL_PATH", "").strip()
if _setfit_model_setting:
    _configured_setfit_path = Path(_setfit_model_setting).expanduser()
    SETFIT_MODEL_PATH = (
        _configured_setfit_path
        if _configured_setfit_path.is_absolute()
        else WORKSPACE_ROOT / _configured_setfit_path
    )
else:
    SETFIT_MODEL_PATH = (
        WORKSPACE_ROOT / "ml" / "artifacts" / "setfit_misconception_classifier"
    )
SETFIT_MIN_TOP_SCORE = 0.60
SETFIT_MIN_SCORE_MARGIN = 0.15
COMPETITION_MODEL_PATH = (
    WORKSPACE_ROOT / "ml" / "artifacts" / "competition_misconception_classifier.joblib"
)
CONCEPT_MAPPINGS_PATH = WORKSPACE_ROOT / "curriculum" / "mappings" / "international-concepts.json"


class CurriculumProfile(BaseModel):
    id: str
    name: str
    region: str
    status: Literal["prototype", "planned"]
    version: str
    content_review: str
    levels: list[str]


class CurriculumProfilesResponse(BaseModel):
    profiles: list[CurriculumProfile]


class CurriculumClassOption(BaseModel):
    grade: int
    label: str
    curriculum_profile_id: str
    chapter_data_status: Literal["pending_academic_review", "reviewed"]


class CurriculumClassesResponse(BaseModel):
    classes: list[CurriculumClassOption]


class CurriculumChapter(BaseModel):
    id: str
    name: str
    order: int


class CurriculumChapterListResponse(BaseModel):
    grade: int
    chapters: list[CurriculumChapter]
    content_review: Literal["pending_academic_review", "reviewed"]
    notice: str


class Concept(BaseModel):
    id: str
    name: str
    description: str
    educational_level: str
    difficulty: str
    prerequisites: list[str]
    related_concepts: list[str]


class ConceptsResponse(BaseModel):
    concepts: list[Concept]


class AssessmentStartRequest(BaseModel):
    concept_id: str


class SubtopicTestStartRequest(BaseModel):
    concept_id: str


class ChapterTestStartRequest(BaseModel):
    chapter_id: str = "prototype-fractions"


class AssessmentQuestion(BaseModel):
    id: str
    concept_id: str
    difficulty: str
    prompt: str
    options: list[str]
    visual: str | None = None


class LessonSection(BaseModel):
    heading: str
    text: str


class WorkedExample(BaseModel):
    prompt: str
    steps: list[str]
    answer: str
    explanation: str


class ConceptLesson(BaseModel):
    concept_id: str
    concept_name: str
    description: str
    learning_status: Literal["not_started", "learning"]
    sections: list[LessonSection]
    worked_examples: list[WorkedExample]
    guided_practice: list[AssessmentQuestion]
    visualization: Literal["fraction-bar", "fraction-number-line", "common-denominator"] | None


class AssessmentStartResponse(BaseModel):
    assessment_id: str
    owner_token: str | None = None
    question: AssessmentQuestion
    remaining: int
    test_type: Literal["adaptive", "subtopic_test", "chapter_test"] = "adaptive"
    test_name: str | None = None


class AssessmentAnswerRequest(BaseModel):
    assessment_id: str
    question_id: str
    response: str
    working_text: str | None = Field(default=None, max_length=4000)
    working_upload_ids: list[str] = Field(default_factory=list, max_length=4)
    time_taken_ms: int = 0
    confidence_before: int = Field(default=3, ge=1, le=5)


class AssessmentReflectionRequest(BaseModel):
    assessment_id: str
    question_id: str
    reflection_category: Literal[
        "calculation_mistake",
        "concept_not_understood",
        "stuck_midway",
        "answer_not_option",
        "wrong_formula",
        "simplification_mistake",
        "guessed",
        "other",
        "not_sure",
    ]
    partial_attempt: bool
    reflection_note: str | None = Field(default=None, max_length=1000)


class RepeatedMistakeAlert(BaseModel):
    occurrence_id: str
    entry_id: str
    concept_id: str
    category: str
    occurrence_count: int
    priority: Literal["medium", "high", "critical"]
    previous_occurrence_at: datetime


class AssessmentAnswerResponse(BaseModel):
    attempt_id: str
    correct: bool
    explanation: str
    question: AssessmentQuestion | None
    remaining: int
    complete: bool
    confidence_pattern: str
    repeated_mistake: RepeatedMistakeAlert | None = None


class AssessmentResult(BaseModel):
    assessment_id: str
    concept_id: str
    correct: int
    total: int
    score_percent: int
    mastery_band: Literal["needs_foundation", "developing", "secure"]
    prerequisites_to_review: list[Concept]
    subtopic_performance: dict[str, int] = Field(default_factory=dict)
    difficulty_performance: dict[str, int] = Field(default_factory=dict)
    confidence_distribution: dict[str, int] = Field(default_factory=dict)


class AssessmentWorkingUploadSummary(BaseModel):
    id: str
    filename: str
    content_type: str
    confirmed_transcription: str | None
    created_at: datetime


class StudentAssessmentQuestionDetail(BaseModel):
    question_id: str
    prompt: str
    submitted_answer: str
    working_text: str | None
    working_uploads: list[AssessmentWorkingUploadSummary] = Field(default_factory=list)
    correct_answer: str
    explanation: str
    correct: bool
    confidence: int | None
    error_category: str | None
    reflection_category: str | None
    partial_attempt: bool | None
    reflection_note: str | None
    difficulty: str
    is_prerequisite: bool


class StudentAssessmentHistoryItem(BaseModel):
    assessment_id: str
    concept_id: str
    concept_name: str
    test_type: Literal["adaptive", "subtopic_test", "chapter_test", "revision", "bug_bank_practice"] = "adaptive"
    test_name: str | None = None
    attempted_at: datetime
    correct: int
    total: int
    score_percent: int
    mastery_band: str
    revision_of_id: str | None
    bug_bank_entry_id: str | None
    questions: list[StudentAssessmentQuestionDetail]


class StudentAssessmentHistoryResponse(BaseModel):
    assessments: list[StudentAssessmentHistoryItem]


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str
    role: Literal["student", "teacher"] = "student"
    curriculum_profile_id: str = "in-ncert-cbse"
    educational_level: str = "middle"


class StudentClassSelectionRequest(BaseModel):
    grade: int = Field(ge=6, le=8)


class StudentLearningPositionRequest(BaseModel):
    concept_id: str = Field(min_length=1, max_length=100)


class LoginRequest(BaseModel):
    email: str
    password: str


class AuthUser(BaseModel):
    id: str
    name: str
    email: str
    role: Literal["student", "teacher"]
    curriculum_profile_id: str
    educational_level: str
    selected_class: int | None = None
    current_concept_id: str | None = None


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: AuthUser


class TopicMasterySummary(BaseModel):
    concept_id: str
    concept_name: str
    assessment_count: int
    average_score: int
    status: Literal["in_progress", "mastered"]
    last_assessed: datetime


class StudentDashboard(BaseModel):
    user: AuthUser
    assessments_completed: int
    average_score: int
    recent_assessments: list[AssessmentResult]
    weak_concepts: list[str]
    topic_mastery: list[TopicMasterySummary] = Field(default_factory=list)


class MisconceptionPredictionRequest(BaseModel):
    educational_level: str
    curriculum_profile: str
    topic: str
    question_id: str
    expected_answer: str
    student_response: str
    question_prompt: str | None = Field(default=None, max_length=1000)
    student_work: str | None = Field(default=None, max_length=4000)


class MisconceptionPredictionResponse(BaseModel):
    predicted_category: str
    confidence: float
    uncertainty_status: Literal["low_uncertainty", "uncertain", "insufficient_evidence"]
    relevant_evidence: list[str]
    suggested_next_diagnostic_step: str
    model_status: Literal[
        "experimental_synthetic",
        "teacher_reviewed_selective",
        "unavailable",
    ] = "unavailable"


class CompetitionClassifierRequest(BaseModel):
    grade: str = Field(min_length=1, max_length=64)
    topic_name: str = Field(min_length=1, max_length=160)
    question_text: str = Field(min_length=1, max_length=4000)
    transcription_steps: str = Field(min_length=1, max_length=4000)


class CompetitionClassifierResponse(BaseModel):
    predicted_root_code: str
    status: Literal["experimental_unverified_labels"]
    notice: str


class TutorRequest(BaseModel):
    message: str
    educational_level: str = "middle"
    curriculum_profile: str = "in-ncert-cbse"
    topic: str = "adding-unlike-fractions"
    student_response: str | None = None
    student_work: str | None = Field(default=None, max_length=4000)
    confidence_before: int | None = Field(default=None, ge=1, le=5)
    hint_level: Literal["nudge", "concept_hint", "worked_step", "full_solution"] = "nudge"


class TutorResponse(BaseModel):
    answer: str
    source: Literal["groq", "reviewed_fallback"]
    uncertainty_notice: str
    suggested_practice: list[str]
    hint_level: Literal["nudge", "concept_hint", "worked_step", "full_solution"]
    solution_steps: list[str]
    steps_verified: bool
    session_id: str | None = None


class BugBankItem(BaseModel):
    id: str
    concept_id: str
    concept_name: str
    error_tag: str
    first_seen: datetime
    last_seen: datetime
    next_review_at: datetime | None = None
    count: int
    status: Literal["persisting", "improving", "resolved", "reappeared"]
    priority: Literal["low", "medium", "high", "critical"]
    confidence_pattern: str | None = None


class BugBankOccurrenceItem(BaseModel):
    attempt_id: str
    assessment_id: str
    source: str
    concept_id: str
    question_id: str
    question_prompt: str
    response: str
    expected_answer: str
    explanation: str
    working_text: str | None
    reflection_category: str | None
    reflection_note: str | None
    error_category: str
    priority_at_time: str
    created_at: datetime


class BugBankEntryDetails(BugBankItem):
    occurrences: list[BugBankOccurrenceItem]


class BugBankResponse(BaseModel):
    entries: list[BugBankItem]
    confidence_patterns: dict[str, int]


class PracticeRequest(BaseModel):
    concept_id: str
    difficulty: Literal["foundation", "application", "advanced"] = "foundation"


class PracticeResponse(BaseModel):
    questions: list[AssessmentQuestion]


class VideoRecommendation(BaseModel):
    topic: str
    educational_level: str
    title: str | None = None
    source: str | None = None
    embed_url: str | None = None
    review_status: Literal["reviewed", "unverified", "unavailable"]
    compatibility_score: int = 0


class VideoRecommendationsResponse(BaseModel):
    recommendations: list[VideoRecommendation]
    notice: str


class DemoStudentResponse(BaseModel):
    demonstration: Literal[True] = True
    name: str
    curriculum_profile_id: str
    educational_level: str
    weak_concepts: list[str]
    recent_assessments: list[AssessmentResult]


class TeacherDashboard(BaseModel):
    demonstration: bool
    student_count: int
    assessments_completed: int
    average_score: int
    common_weak_concepts: list[str]


class CreateClassRequest(BaseModel):
    name: str
    curriculum_profile_id: str = "in-ncert-cbse"
    grade_or_level: str = "middle"


class ClassResponse(BaseModel):
    id: str
    name: str
    teacher_id: str
    curriculum_profile_id: str
    grade_or_level: str


class EnrollStudentRequest(BaseModel):
    student_email: str


class ConceptMapping(BaseModel):
    concept_id: str
    profiles: dict[str, list[str]]
    review_status: str
    review_note: str


class ConceptMappingsResponse(BaseModel):
    mappings: list[ConceptMapping]


class InterventionRequest(BaseModel):
    class_id: str
    student_id: str
    concept_id: str
    recommendation: str


class InterventionResponse(BaseModel):
    id: str
    student_id: str
    concept_id: str
    recommendation: str
    status: str


class WorksheetQuestion(BaseModel):
    id: str
    concept_id: str
    difficulty: str
    prompt: str
    options: list[str]
    answer: str
    explanation: str


class RemedialWorksheetResponse(BaseModel):
    class_id: str
    concept_id: str | None
    questions: list[WorksheetQuestion]
    answers_verified: bool
    notice: str


class OCRLineResponse(BaseModel):
    line_id: str
    latex: str = Field(max_length=1000)
    confidence: float | None
    bbox: dict[str, int]
    confirmed: bool = False


class OCRScanResponse(BaseModel):
    lines: list[OCRLineResponse]
    provider: str
    notice: str


class AssessmentWorkingUploadResponse(BaseModel):
    id: str
    assessment_id: str
    question_id: str
    filename: str
    content_type: str
    lines: list[OCRLineResponse]
    confirmed: bool


class AssessmentWorkingUploadConfirmRequest(BaseModel):
    lines: list[OCRLineResponse] = Field(min_length=1, max_length=40)


class StepVerifyRequest(BaseModel):
    lines: list[OCRLineResponse]


class VerifiedStepResponse(BaseModel):
    line_id: str
    latex: str
    status: Literal["valid", "invalid", "unverifiable"]
    message: str
    error_hypotheses: list[str]


class StepVerifyResponse(BaseModel):
    lines: list[VerifiedStepResponse]
    first_invalid_line_id: str | None
    notice: str


class SolutionAnalysisRequest(BaseModel):
    topic: str = "adding-unlike-fractions"
    lines: list[OCRLineResponse]


class SolutionLineAnalysisResponse(BaseModel):
    line_id: str
    status: Literal["valid", "invalid", "unverifiable"]
    ai_hint: str


class SolutionAnalysisResponse(BaseModel):
    analysis_id: str | None
    first_invalid_line_id: str | None
    status: Literal["valid", "invalid", "unverifiable"]
    explanation: str
    hypotheses: list[str]
    next_hint: str
    error_type: Literal["conceptual", "procedural", "arithmetic", "unclassified"]
    line_analyses: list[SolutionLineAnalysisResponse]


class SolutionChallengeRequest(BaseModel):
    analysis_id: str
    challenge: str = Field(min_length=3, max_length=500)


class TutorSessionRequest(BaseModel):
    topic: str = "adding-unlike-fractions"
    message: str = Field(min_length=1, max_length=4000)
    student_response: str | None = None
    student_work: str | None = Field(default=None, max_length=4000)
    confidence_before: int | None = Field(default=None, ge=1, le=5)
    misconception: str | None = None
    hint_level: Literal["nudge", "concept_hint", "worked_step", "full_solution"] = "nudge"
    session_id: str | None = None


class ConceptGraphNode(BaseModel):
    id: str
    name: str
    educational_level: str
    difficulty: str
    prerequisites: list[str]


class ConceptGraphResponse(BaseModel):
    nodes: list[ConceptGraphNode]
    edges: list[dict[str, str]]


class RevisionExercise(BaseModel):
    id: str
    entry_id: str
    concept_id: str
    prompt: str
    difficulty: str
    error_tag: str
    next_review_at: datetime | None = None


class RevisionPlanResponse(BaseModel):
    entries: list[RevisionExercise]
    notice: str


class InterventionStatusRequest(BaseModel):
    status: Literal["open", "in_progress", "completed", "cancelled"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    validate_secret_configuration()
    initialize_database()
    yield


def initialize_database() -> None:
    Base.metadata.create_all(bind=engine)
    user_columns = {
        column["name"] for column in inspect(engine).get_columns("users")
    }
    for column_name, column_type in (
        ("selected_class", "INTEGER"),
        ("current_concept_id", "VARCHAR(100)"),
    ):
        if column_name not in user_columns:
            with engine.begin() as connection:
                connection.execute(
                    text(f"ALTER TABLE users ADD COLUMN {column_name} {column_type}")
                )

    prediction_columns = {
        column["name"]
        for column in inspect(engine).get_columns("misconception_predictions")
    }
    if "model_status" not in prediction_columns:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "ALTER TABLE misconception_predictions "
                    "ADD COLUMN model_status VARCHAR(40)"
                )
            )

    assessment_columns = {
        column["name"] for column in inspect(engine).get_columns("assessment_sessions")
    }
    for column_name, column_type in (
        ("test_type", "VARCHAR(30)"),
        ("test_name", "VARCHAR(255)"),
        ("chapter_id", "VARCHAR(100)"),
        ("subtopic_id", "VARCHAR(100)"),
    ):
        if column_name not in assessment_columns:
            with engine.begin() as connection:
                connection.execute(
                    text(
                        f"ALTER TABLE assessment_sessions "
                        f"ADD COLUMN {column_name} {column_type}"
                    )
                )
    if "revision_of_id" not in assessment_columns:
        with engine.begin() as connection:
            connection.execute(
                text("ALTER TABLE assessment_sessions ADD COLUMN revision_of_id VARCHAR(36)")
            )
    if "bug_bank_entry_id" not in assessment_columns:
        with engine.begin() as connection:
            connection.execute(
                text("ALTER TABLE assessment_sessions ADD COLUMN bug_bank_entry_id VARCHAR(36)")
            )

    attempt_columns = {
        column["name"] for column in inspect(engine).get_columns("assessment_attempts")
    }
    for column_name, column_type in (
        ("working_text", "TEXT"),
        ("question_prompt", "TEXT"),
        ("expected_answer", "TEXT"),
        ("answer_explanation", "TEXT"),
        ("reflection_category", "VARCHAR(60)"),
        ("partial_attempt", "BOOLEAN"),
        ("reflection_note", "TEXT"),
    ):
        if column_name not in attempt_columns:
            with engine.begin() as connection:
                connection.execute(
                    text(
                        f"ALTER TABLE assessment_attempts "
                        f"ADD COLUMN {column_name} {column_type}"
                    )
                )

    bug_bank_columns = {
        column["name"] for column in inspect(engine).get_columns("bug_bank_entries")
    }
    if "next_review_at" not in bug_bank_columns:
        with engine.begin() as connection:
            connection.execute(
                text("ALTER TABLE bug_bank_entries ADD COLUMN next_review_at DATETIME")
            )


app = FastAPI(
    title="MathMitra API",
    description="API foundation for the MathMitra learning platform.",
    version="0.2.0",
    lifespan=lifespan,
)


initialize_database()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/v1/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "mathmitra-api"}


DEMO_PROGRESS = {
    "assessments": 3,
    "average_score": 67,
    "weak_concepts": ["Equivalent fractions", "Adding fractions with unlike denominators"],
}


@app.get("/api/v1/demo/student", response_model=DemoStudentResponse)
def demo_student() -> DemoStudentResponse:
    return DemoStudentResponse(
        name="Demo Student",
        curriculum_profile_id="in-ncert-cbse",
        educational_level="middle",
        weak_concepts=list(DEMO_PROGRESS["weak_concepts"]),
        recent_assessments=[
            AssessmentResult(
                assessment_id="demo-assessment",
                concept_id="adding-unlike-fractions",
                correct=2,
                total=3,
                score_percent=int(DEMO_PROGRESS["average_score"]),
                mastery_band="developing",
                prerequisites_to_review=[
                    Concept.model_validate(load_concepts()[0]),
                    Concept.model_validate(load_concepts()[1]),
                ],
            )
        ],
    )


@app.get("/api/v1/demo/teacher", response_model=TeacherDashboard)
def demo_teacher() -> TeacherDashboard:
    return TeacherDashboard(
        demonstration=True,
        student_count=24,
        assessments_completed=int(DEMO_PROGRESS["assessments"]),
        average_score=int(DEMO_PROGRESS["average_score"]),
        common_weak_concepts=list(DEMO_PROGRESS["weak_concepts"]),
    )


@app.post("/api/v1/demo/reset")
def reset_demo() -> dict:
    DEMO_PROGRESS.update(
        {
            "assessments": 3,
            "average_score": 67,
            "weak_concepts": [
                "Equivalent fractions",
                "Adding fractions with unlike denominators",
            ],
        }
    )
    return {"reset": True, "demonstration": True}


def auth_user_schema(user: User) -> AuthUser:
    return AuthUser(
        id=user.id,
        name=user.name,
        email=user.email,
        role=user.role,
        curriculum_profile_id=user.curriculum_profile_id,
        educational_level=user.educational_level,
        selected_class=user.selected_class,
        current_concept_id=user.current_concept_id,
    )


@app.post("/api/v1/auth/register", response_model=AuthResponse)
def register(request: RegisterRequest, db: Session = Depends(get_db)) -> AuthResponse:
    email = request.email.strip().lower()
    if "@" not in email:
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="An account already exists for this email.")
    try:
        password_hash = hash_password(request.password)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    user = User(
        name=request.name.strip(),
        email=email,
        password_hash=password_hash,
        role=request.role,
        curriculum_profile_id=request.curriculum_profile_id,
        educational_level=request.educational_level,
    )
    if not user.name:
        raise HTTPException(status_code=422, detail="Name is required.")
    db.add(user)
    db.commit()
    db.refresh(user)
    return AuthResponse(
        access_token=create_access_token(user.id),
        user=auth_user_schema(user),
    )


@app.post("/api/v1/auth/login", response_model=AuthResponse)
def login(request: LoginRequest, db: Session = Depends(get_db)) -> AuthResponse:
    email = request.email.strip().lower()
    user = db.query(User).filter(User.email == email).first()
    if user is None or not verify_password(request.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Incorrect email or password.")
    return AuthResponse(
        access_token=create_access_token(user.id),
        user=auth_user_schema(user),
    )


@app.get("/api/v1/auth/me", response_model=AuthUser)
def auth_me(current_user: User = Depends(get_current_user)) -> AuthUser:
    return auth_user_schema(current_user)


@app.put("/api/v1/student/class", response_model=AuthUser)
def select_student_class(
    request: StudentClassSelectionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AuthUser:
    if current_user.role != "student":
        raise HTTPException(status_code=403, detail="Student role required.")
    if request.grade not in SUPPORTED_NCERT_CLASSES:
        raise HTTPException(status_code=422, detail="Choose a supported class.")

    current_user.selected_class = request.grade
    db.commit()
    db.refresh(current_user)
    return auth_user_schema(current_user)


@app.put("/api/v1/student/learning-position", response_model=AuthUser)
def save_student_learning_position(
    request: StudentLearningPositionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AuthUser:
    if current_user.role != "student":
        raise HTTPException(status_code=403, detail="Student role required.")
    if request.concept_id not in {concept["id"] for concept in load_concepts()}:
        raise HTTPException(status_code=404, detail="Learning concept not found.")

    current_user.current_concept_id = request.concept_id
    db.commit()
    db.refresh(current_user)
    return auth_user_schema(current_user)


def reviewed_fraction_fallback(topic: str, student_response: str | None) -> str:
    if topic == "adding-unlike-fractions":
        if student_response:
            return (
                f"You submitted {student_response}. Let us compare the steps with a "
                "similar example: first rewrite both fractions with a common "
                "denominator, then add the numerators."
            )
        return (
            "To add fractions with unlike denominators, first rewrite each fraction "
            "using a common denominator. For 1/4 + 1/2, 1/2 becomes 2/4. "
            "Now add the numerators: 1/4 + 2/4 = 3/4."
        )
    if topic == "equivalent-fractions":
        return (
            "Equivalent fractions represent the same value. Multiply or divide both "
            "the numerator and denominator by the same non-zero number. "
            "For example, 1/2 = 2/4 because both terms were multiplied by 2."
        )
    algebra_hints = {
        "algebraic-expressions": (
            "Read the expression as operations on an unknown. For example, 'five more "
            "than x' is x + 5. Keep like terms together and explain what each term means."
        ),
        "one-step-linear-equations": (
            "An equation is a balance. Identify the operation applied to the variable, "
            "then undo it using the same operation on both sides."
        ),
        "linear-equations": (
            "Keep both sides balanced while isolating the variable. Undo addition or "
            "subtraction first, then undo multiplication or division."
        ),
    }
    return algebra_hints.get(
        topic,
        "Identify the quantities and the relationship between them. Choose a small "
        "step that preserves equality, and explain why it is valid.",
    )


def tutor_solution_steps(topic: str) -> list[str]:
    examples = {
        "adding-unlike-fractions": [
            "1/4 + 1/2",
            "1/4 + 2/4",
            "3/4",
        ],
        "equivalent-fractions": ["1/2", "2/4"],
        "algebraic-expressions": ["x + 5", "5 + x"],
        "one-step-linear-equations": ["x + 4 = 9", "x = 5"],
        "linear-equations": ["3*x - 6 = 12", "3*x = 18", "x = 6"],
    }
    steps = examples.get(topic, [])
    if not steps:
        return []
    from .ocr.verification import verify_steps

    checked, _ = verify_steps(
        [
            {
                "line_id": f"step-{index + 1}",
                "latex": step,
                "confidence": 1.0,
                "confirmed": True,
            }
            for index, step in enumerate(steps)
        ]
    )
    if any(step.status == "invalid" for step in checked):
        return []
    if any(step.status == "unverifiable" for step in checked[1:]):
        return []
    return steps


def confidence_pattern(correct: bool, confidence: int) -> str:
    if correct and confidence <= 2:
        return "unsure_right"
    if not correct and confidence >= 4:
        return "confident_wrong"
    if correct and confidence >= 4:
        return "confident_right"
    if not correct and confidence <= 2:
        return "unsure_wrong"
    return "moderate_right" if correct else "moderate_wrong"


def bug_bank_priority(occurrence_count: int) -> Literal["medium", "high", "critical"]:
    if occurrence_count >= 3:
        return "critical"
    if occurrence_count >= 2:
        return "high"
    return "medium"


def update_bug_bank(
    db: Session,
    student_id: str | None,
    session_id: str,
    attempt_id: str,
    question: dict,
    response: str,
    correct: bool,
    confidence: int,
) -> tuple[str, RepeatedMistakeAlert | None]:
    tag = question.get("distractor_tags", {}).get(response.strip().lower())
    repeated_mistake = None
    if not correct and student_id:
        tag = tag or "unclassified_error"
        entry = (
            db.query(BugBankEntry)
            .filter(
                BugBankEntry.student_id == student_id,
                BugBankEntry.concept_id == question["concept_id"],
                BugBankEntry.error_tag == tag,
            )
            .first()
        )
        now = datetime.now(timezone.utc)
        previous_count = entry.count if entry is not None else 0
        previous_occurrence_at = entry.last_seen if entry is not None else None
        if entry is None:
            entry = BugBankEntry(
                student_id=student_id,
                concept_id=question["concept_id"],
                error_tag=tag,
                first_seen=now,
                last_seen=now,
                next_review_at=now + timedelta(days=1),
                count=1,
                status="persisting",
                correct_streak=0,
            )
            db.add(entry)
            db.flush()
        else:
            entry.last_seen = now
            entry.count += 1
            entry.next_review_at = now
            entry.status = "reappeared" if entry.status == "resolved" else "persisting"
            entry.correct_streak = 0
        priority = bug_bank_priority(entry.count)
        occurrence = BugBankOccurrence(
            entry_id=entry.id,
            attempt_id=attempt_id,
            student_id=student_id,
            source="adaptive_assessment",
            concept_id=question["concept_id"],
            question_id=question["id"],
            question_prompt=question["prompt"],
            response=response.strip(),
            error_category=tag,
            priority_at_time=priority,
        )
        db.add(occurrence)
        db.flush()
        if (
            previous_count > 0
            and tag != "unclassified_error"
            and previous_occurrence_at is not None
        ):
            repeated_mistake = RepeatedMistakeAlert(
                occurrence_id=occurrence.id,
                entry_id=entry.id,
                concept_id=entry.concept_id,
                category=entry.error_tag,
                occurrence_count=entry.count,
                priority=priority,
                previous_occurrence_at=previous_occurrence_at,
            )
    elif student_id:
        entries = (
            db.query(BugBankEntry)
            .filter(
                BugBankEntry.student_id == student_id,
                BugBankEntry.concept_id == question["concept_id"],
                BugBankEntry.status != "resolved",
            )
            .all()
        )
        matching_error_tags = set(question.get("distractor_tags", {}).values())
        for entry in entries:
            if entry.error_tag not in matching_error_tags:
                continue
            now = datetime.now(timezone.utc)
            entry.correct_streak += 1
            entry.status = "resolved" if entry.correct_streak >= 2 else "improving"
            entry.next_review_at = (
                None if entry.status == "resolved" else now + timedelta(days=3)
            )
    return confidence_pattern(correct, confidence), repeated_mistake


@app.post("/api/v1/tutor/explain", response_model=TutorResponse)
def tutor_explain(
    request: TutorRequest,
    current_user: User | None = Depends(get_optional_user),
) -> TutorResponse:
    level = request.hint_level
    verified_steps = tutor_solution_steps(request.topic)
    practice = [
        item["prompt"]
        for item in load_questions()
        if item["concept_id"] == request.topic
    ][:3]
    if level == "full_solution":
        if verified_steps:
            answer = "Here is a verified worked example for this topic."
            steps_verified = True
        else:
            answer = (
                "I do not have a supported, symbolically verified worked example "
                "for this topic yet. Ask for a concept hint or choose a reviewed topic."
            )
            steps_verified = False
        return TutorResponse(
            answer=answer,
            source="reviewed_fallback",
            uncertainty_notice=(
                "Only the displayed symbolic steps are checked; they are a topic "
                "example and may not solve a different problem statement."
            ),
            suggested_practice=practice,
            hint_level=level,
            solution_steps=verified_steps,
            steps_verified=steps_verified,
        )

    if level == "worked_step":
        answer = (
            f"For example, the first transformation is "
            f"{verified_steps[0]} → {verified_steps[1]}."
            if len(verified_steps) > 1
            else reviewed_fraction_fallback(request.topic, request.student_response)
        )
        return TutorResponse(
            answer=answer,
            source="reviewed_fallback",
            uncertainty_notice=(
                "This is one verified topic example. Use “Show full solution” "
                "to reveal the complete checked example."
            ),
            suggested_practice=practice,
            hint_level=level,
            solution_steps=verified_steps[:2],
            steps_verified=len(verified_steps) > 1,
        )

    fallback = reviewed_fraction_fallback(request.topic, request.student_response)
    fallback_notice = (
        "general-question fallback"
        if request.topic == "uploaded-question"
        else "topic-specific fallback"
    )
    if level == "nudge":
        fallback = (
            "What is the question asking you to find? Which quantity or operation "
            "could you identify first?"
        )
    elif level == "concept_hint":
        fallback = reviewed_fraction_fallback(request.topic, None)

    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        try:
            from groq import Groq

            age_context = (
                "Use clear, encouraging age-appropriate language."
                if request.educational_level in ("primary", "middle")
                else "Use clear and appropriately rigorous language."
            )
            completion = Groq(api_key=api_key).chat.completions.create(
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                temperature=0.2,
                timeout=20.0,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a Socratic mathematics tutor. Give only a short "
                            f"{level.replace('_', ' ')} for the supplied topic. Do not "
                            "give the final answer or a complete worked solution. "
                            f"{age_context} Do not infer a misconception from one error."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Topic: {request.topic}\nQuestion: {request.message}\n"
                            f"Student answer: {request.student_response or 'not supplied'}\n"
                            f"Student working: {request.student_work or 'not supplied'}\n"
                            f"Confidence before solving: "
                            f"{request.confidence_before or 'not supplied'}"
                        ),
                    },
                ],
            )
            generated = completion.choices[0].message.content
            if generated and not re.search(
                r"(?:=|\\frac|\\sqrt|\b\d+\s*/\s*\d+|\b\d+\s*[+*/-]\s*\d+)",
                generated,
            ):
                fallback = generated.strip()
                source: Literal["groq", "reviewed_fallback"] = "groq"
                notice = "AI-generated Socratic hint; request a verified worked example for checked steps."
            else:
                source = "reviewed_fallback"
                notice = (
                    "Groq returned no safe hint or included an unverified calculation; "
                    f"using a {fallback_notice}."
                )
        except (
            APIError,
            ImportError,
            httpx.HTTPError,
            RuntimeError,
            KeyError,
            IndexError,
            TimeoutError,
        ):
            source = "reviewed_fallback"
            notice = f"Groq was unavailable; using a {fallback_notice}."
    else:
        source = "reviewed_fallback"
        notice = f"Groq is not configured; using a {fallback_notice}."

    return TutorResponse(
        answer=fallback,
        source=source,
        uncertainty_notice=notice,
        suggested_practice=practice,
        hint_level=level,
        solution_steps=[],
        steps_verified=False,
    )


@app.post("/api/v1/tutor/session", response_model=TutorResponse)
def tutor_session_turn(
    request: TutorSessionRequest,
    current_user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> TutorResponse:
    if current_user is None:
        return tutor_explain(
            TutorRequest(
                message=request.message,
                educational_level="middle",
                curriculum_profile="in-ncert-cbse",
                topic=request.topic,
                student_response=request.student_response,
                student_work=request.student_work,
                confidence_before=request.confidence_before,
                hint_level=request.hint_level,
            ),
            current_user=None,
        )

    session = None
    if request.session_id:
        session = (
            db.query(TutorSession)
            .filter(
                TutorSession.id == request.session_id,
                TutorSession.student_id == current_user.id,
            )
            .first()
        )
    if session is None:
        session = TutorSession(
            student_id=current_user.id,
            topic=request.topic,
            history="[]",
        )
        db.add(session)
        db.flush()

    history = json.loads(session.history)
    if not isinstance(history, list):
        history = []
    history.append(
        {
            "role": "student",
            "message": request.message,
            "student_response": request.student_response,
            "student_work": request.student_work,
            "confidence_before": request.confidence_before,
            "misconception": request.misconception,
            "hint_level": request.hint_level,
        }
    )

    if request.student_response:
        session.struggle_count += 1
    if request.misconception:
        session.unresolved_misconception = request.misconception

    response = tutor_explain(
        TutorRequest(
            message=request.message,
            educational_level=current_user.educational_level,
            curriculum_profile=current_user.curriculum_profile_id,
            topic=request.topic,
            student_response=request.student_response,
            student_work=request.student_work,
            confidence_before=request.confidence_before,
            hint_level=request.hint_level,
        ),
        current_user=current_user,
    )
    history.append(
        {
            "role": "tutor",
            "answer": response.answer,
            "source": response.source,
            "hint_level": response.hint_level,
        }
    )
    session.history = json.dumps(history[-20:])
    session.topic = request.topic
    db.commit()
    db.refresh(session)
    response.session_id = session.id
    return response


@app.post("/api/v1/practice/generate", response_model=PracticeResponse)
def generate_practice(request: PracticeRequest) -> PracticeResponse:
    questions = [
        question
        for question in load_questions()
        if question["concept_id"] == request.concept_id
        and (
            request.difficulty == "advanced"
            or question["difficulty"] == request.difficulty
        )
    ]
    if not questions:
        questions = [
            question
            for question in load_questions()
            if question["concept_id"] == request.concept_id
        ]
    return PracticeResponse(
        questions=[
            AssessmentQuestion.model_validate(question)
            for question in questions
        ]
    )


@app.get("/api/v1/videos/recommend", response_model=VideoRecommendationsResponse)
def recommend_videos(
    topic: str = "adding-unlike-fractions",
    problem: str | None = None,
    educational_level: str = "middle",
    db: Session = Depends(get_db),
) -> VideoRecommendationsResponse:
    concepts = {concept["id"]: concept for concept in load_concepts()}
    if topic not in concepts:
        raise HTTPException(status_code=404, detail="Unknown video topic.")

    concept = concepts[topic]
    problem_text = problem.strip() if problem and problem.strip() else concept["name"]
    search_key = (
        f"{topic}|{educational_level}|"
        f"{problem_text.lower()}"
    )
    cached = (
        db.query(VideoRecommendationCache)
        .filter(VideoRecommendationCache.search_key == search_key)
        .order_by(VideoRecommendationCache.compatibility_score.desc())
        .limit(5)
        .all()
    )
    if cached:
        return VideoRecommendationsResponse(
            recommendations=[
                VideoRecommendation(
                    topic=topic,
                    educational_level=educational_level,
                    title=item.title,
                    source=item.channel_name,
                    embed_url=item.embed_url,
                    review_status=item.review_status,
                    compatibility_score=item.compatibility_score,
                )
                for item in cached
            ],
            notice=(
                "Cached search results are unverified until a teacher reviews the "
                "title and content. Embeds are legitimate YouTube player URLs."
            ),
        )

    apify_token = os.getenv("APIFY_API_TOKEN")
    if not apify_token:
        return VideoRecommendationsResponse(
            recommendations=[],
            notice=(
                "No APIFY_API_TOKEN is configured. No video URL is guessed or "
                "invented; the backend is ready for an approved Apify YouTube actor."
            ),
        )

    actor_id = os.getenv(
        "APIFY_YOUTUBE_ACTOR_ID",
        "streamers/youtube-scraper",
    )
    actor_api_id = actor_id.replace("/", "~")
    search_terms = [
        problem_text,
        concept["name"],
        f"{concept['name']} step by step",
    ]
    input_payload = {
        "searchQueries": search_terms,
        "maxResults": 12,
        "sortBy": "relevance",
    }
    try:
        response = httpx.post(
            f"https://api.apify.com/v2/acts/{actor_api_id}"
            "/run-sync-get-dataset-items",
            params={"token": apify_token, "timeout": 180},
            json=input_payload,
            timeout=httpx.Timeout(180.0),
        )
        response.raise_for_status()
        raw_items = response.json()
        if not isinstance(raw_items, list):
            raise ValueError("Unexpected Apify result format.")
    except (httpx.HTTPError, ValueError):
        return VideoRecommendationsResponse(
            recommendations=[],
            notice=(
                "Apify could not complete the YouTube search. No video URL is "
                "guessed or shown."
            ),
        )

    ranked: list[dict] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        title = str(
            item.get("title")
            or item.get("name")
            or ""
        ).strip()
        channel = str(
            item.get("channelName")
            or item.get("channelTitle")
            or item.get("authorName")
            or "YouTube"
        ).strip()
        candidate_url = str(
            item.get("url")
            or item.get("link")
            or item.get("videoUrl")
            or ""
        )
        video_id = str(
            item.get("id")
            or item.get("videoId")
            or ""
        ).strip()
        if not video_id:
            match = re.search(
                r"(?:youtu\.be/|youtube\.com/(?:watch\?.*v=|embed/|shorts/))"
                r"([A-Za-z0-9_-]{11})",
                candidate_url,
            )
            if match:
                video_id = match.group(1)
        if not video_id or not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            continue

        title_lower = title.lower()
        compatibility = 35
        for term in re.findall(r"[a-z0-9]+", problem_text.lower()):
            if len(term) >= 4 and term in title_lower:
                compatibility += 8
        for term in re.findall(r"[a-z0-9]+", concept["name"].lower()):
            if len(term) >= 4 and term in title_lower:
                compatibility += 5
        if "step" in title_lower:
            compatibility += 5
        if educational_level in title_lower:
            compatibility += 5
        compatibility = min(100, compatibility)

        ranked.append(
            {
                "video_id": video_id,
                "title": title or "Unlabeled YouTube result",
                "channel": channel,
                "compatibility": compatibility,
            }
        )

    ranked.sort(key=lambda item: item["compatibility"], reverse=True)
    recommendations: list[VideoRecommendation] = []
    for item in ranked[:5]:
        embed_url = f"https://www.youtube.com/embed/{item['video_id']}"
        source_url = f"https://www.youtube.com/watch?v={item['video_id']}"
        db.add(
            VideoRecommendationCache(
                search_key=search_key,
                video_id=item["video_id"],
                title=item["title"],
                channel_name=item["channel"],
                embed_url=embed_url,
                source_url=source_url,
                compatibility_score=item["compatibility"],
                review_status="unverified",
            )
        )
        recommendations.append(
            VideoRecommendation(
                topic=topic,
                educational_level=educational_level,
                title=item["title"],
                source=item["channel"],
                embed_url=embed_url,
                review_status="unverified",
                compatibility_score=item["compatibility"],
            )
        )
    db.commit()

    if not recommendations:
        return VideoRecommendationsResponse(
            recommendations=[],
            notice=(
                "The Apify response contained no valid YouTube video ID. "
                "No invalid embed is shown."
            ),
        )
    return VideoRecommendationsResponse(
        recommendations=recommendations,
        notice=(
            "Results are ranked by title compatibility only. They are unverified "
            "and require teacher review before being recommended to learners."
        ),
    )


@app.get("/api/v1/learning-path/recommend")
def recommend_learning_path(
    concept_id: str,
    current_user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> dict:
    concepts = {concept["id"]: concept for concept in load_concepts()}
    if concept_id not in concepts:
        raise HTTPException(status_code=404, detail="Unknown concept.")
    target = concepts[concept_id]
    masteries = {}
    if current_user:
        for record in (
            db.query(MasteryRecord)
            .filter(MasteryRecord.student_id == current_user.id)
            .all()
        ):
            foundation = record.foundation_score
            application = record.application_score
            advanced = record.advanced_score
            masteries[record.concept_id] = round(
                (foundation + application + advanced) / 3
            )

    unresolved_prerequisites: list[str] = []
    steps = []
    for prerequisite_id in target["prerequisites"]:
        if prerequisite_id not in concepts:
            continue
        mastery = masteries.get(prerequisite_id)
        unresolved = mastery is None or mastery < 70
        if unresolved:
            unresolved_prerequisites.append(prerequisite_id)
        steps.append(
            {
                "concept_id": prerequisite_id,
                "concept": concepts[prerequisite_id]["name"],
                "action": "review" if unresolved else "revisit_optional",
                "mastery": mastery,
            }
        )
    target_mastery = masteries.get(target["id"])
    if target_mastery is not None and target_mastery < 45:
        recommended_difficulty = "foundation"
    elif target_mastery is not None and target_mastery < 75:
        recommended_difficulty = "application"
    else:
        recommended_difficulty = "advanced"
    steps.append(
        {
            "concept_id": target["id"],
            "concept": target["name"],
            "action": "learn_and_practice",
            "mastery": target_mastery,
            "locked": bool(unresolved_prerequisites),
        }
    )
    return {
        "learner_level": (
            current_user.educational_level if current_user else "middle"
        ),
        "steps": steps,
        "recommended_difficulty": recommended_difficulty,
        "unresolved_prerequisites": unresolved_prerequisites,
        "mastery_source": "assessment evidence" if current_user else "not authenticated",
        "notice": (
            "This recommendation uses recorded concept evidence when available "
            "and is not a claim of confirmed mastery."
        ),
    }


@app.post(
    "/api/v1/diagnostics/predict",
    response_model=MisconceptionPredictionResponse,
)
def predict_misconception(
    request: MisconceptionPredictionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MisconceptionPredictionResponse:
    if request.student_response.strip() == request.expected_answer.strip():
        raise HTTPException(
            status_code=422,
            detail="A correct answer does not need misconception classification.",
        )
    user_attempts = (
        db.query(AssessmentAttempt)
        .filter(
            AssessmentAttempt.user_id == current_user.id,
            AssessmentAttempt.concept_id == request.topic,
            AssessmentAttempt.correct.is_(False),
        )
        .order_by(AssessmentAttempt.created_at.desc())
        .limit(10)
        .all()
    )
    evidence_question_ids = {attempt.question_id for attempt in user_attempts}
    if len(user_attempts) >= 3 and len(evidence_question_ids) >= 2:
        evidence_quality = "high"
    elif len(user_attempts) >= 2 and len(evidence_question_ids) >= 2:
        evidence_quality = "medium"
    else:
        evidence_quality = "low"

    def persist(
        prediction: MisconceptionPredictionResponse,
    ) -> MisconceptionPredictionResponse:
        db.add(
            MisconceptionPrediction(
                student_id=current_user.id,
                question_id=request.question_id,
                response=request.student_response,
                predicted_category=prediction.predicted_category,
                confidence=prediction.confidence,
                uncertainty_status=prediction.uncertainty_status,
                model_status=prediction.model_status,
                evidence_count=len(user_attempts),
            )
        )
        db.commit()
        return prediction

    if evidence_quality == "low":
        return persist(MisconceptionPredictionResponse(
            predicted_category="insufficient evidence",
            confidence=0.0,
            uncertainty_status="insufficient_evidence",
            relevant_evidence=[
                "The classifier requires incorrect attempts on at least two distinct questions.",
                "Repeated attempts on one question are not independent evidence.",
            ],
            suggested_next_diagnostic_step=(
                "Ask one prerequisite question and compare the response pattern."
            ),
        ))
    if not SETFIT_MODEL_PATH.is_dir():
        return persist(MisconceptionPredictionResponse(
            predicted_category="insufficient evidence",
            confidence=0.0,
            uncertainty_status="insufficient_evidence",
            relevant_evidence=[
                "The SetFit misconception model has not been trained or installed.",
                "No classification should be inferred from this response alone.",
            ],
            suggested_next_diagnostic_step=(
                "Use a prerequisite review and verify understanding with more attempts."
            ),
        ))

    try:
        topic_lower = request.topic.lower()
        operation_pattern = (
            "add_fractions"
            if "fraction" in topic_lower or "adding" in topic_lower
            else "solve_equation"
            if "equation" in topic_lower or "linear" in topic_lower
            else "general_math"
        )
        question_prompt = request.question_prompt
        if not question_prompt:
            question = next(
                (
                    item
                    for item in load_questions()
                    if item["id"] == request.question_id
                ),
                None,
            )
            question_prompt = question["prompt"] if question else None
        model_text = build_setfit_text(
            {
                **request.model_dump(),
                "question_prompt": question_prompt,
                "operation_pattern": operation_pattern,
            }
        )
        model_metadata = load_setfit_model_metadata(str(SETFIT_MODEL_PATH))
        category, confidence, score_margin = predict_setfit_misconception(
            str(SETFIT_MODEL_PATH),
            model_text,
        )
    except (FileNotFoundError, ImportError, OSError, ValueError):
        return persist(MisconceptionPredictionResponse(
            predicted_category="insufficient evidence",
            confidence=0.0,
            uncertainty_status="insufficient_evidence",
            relevant_evidence=["The experimental SetFit classifier could not process this request."],
            suggested_next_diagnostic_step=(
                "Retry with a reviewed question and collect another attempt."
            ),
        ))

    is_teacher_reviewed = (
        model_metadata["status"] == "teacher_reviewed_selective"
    )
    if is_teacher_reviewed:
        abstention_policy = model_metadata["abstention_policy"]
        minimum_top_score = float(abstention_policy["minimum_top_score"])
        should_abstain = confidence < minimum_top_score
        abstention_evidence = (
            f"The calibrated abstention rule requires a top score of at least "
            f"{minimum_top_score:.3f}; observed {confidence:.3f}."
        )
        model_status = "teacher_reviewed_selective"
    else:
        should_abstain = (
            confidence < SETFIT_MIN_TOP_SCORE
            or score_margin < SETFIT_MIN_SCORE_MARGIN
        )
        abstention_evidence = (
            "The synthetic-demo model abstained under its uncalibrated "
            "top-score and margin heuristics."
        )
        model_status = "experimental_synthetic"

    if should_abstain:
        return persist(MisconceptionPredictionResponse(
            predicted_category="undetermined",
            confidence=confidence,
            uncertainty_status="uncertain",
            relevant_evidence=[
                abstention_evidence,
                f"Raw top score: {confidence:.3f}; score margin: {score_margin:.3f}.",
                (
                    "The threshold was selected on separate teacher-reviewed "
                    "learner/question groups; the raw score is not a calibrated probability."
                    if is_teacher_reviewed
                    else "This experimental classifier has no teacher-reviewed learner data, so its score is not a calibrated probability."
                ),
            ] + (
                ["No step-by-step student work was supplied; a final-answer-only response limits the evidence."]
                if not request.student_work
                else []
            ),
            suggested_next_diagnostic_step=(
                "Ask the learner to show their working and have an educator review the response before assigning a misconception."
            ),
            model_status=model_status,
        ))

    if is_teacher_reviewed:
        policy = model_metadata["abstention_policy"]
        model_evidence = (
            "An abstention threshold was estimated on a separate, "
            "teacher-reviewed calibration set using independent learner/question "
            f"groups; its lower precision bound was {policy['lower_precision_bound']:.3f}. "
            "The raw SetFit score is not a calibrated probability."
        )
    else:
        model_evidence = (
            "Experimental SetFit model trained only on synthetic examples; "
            "its score is uncalibrated and not validated on learners."
        )

    return persist(MisconceptionPredictionResponse(
        predicted_category=category,
        confidence=confidence,
        uncertainty_status="uncertain",
        relevant_evidence=[
            f"The incorrect response was {request.student_response}.",
            f"The expected response was {request.expected_answer}.",
            f"Evidence quality was computed as {evidence_quality} from this learner's attempt history.",
            model_evidence,
        ] + (
            ["No step-by-step student work was supplied; a final-answer-only response limits the evidence."]
            if not request.student_work
            else []
        ),
        suggested_next_diagnostic_step=(
            "Ask a closely related prerequisite question and have an educator review this experimental prediction."
        ),
        model_status=model_status,
    ))


@app.post(
    "/api/v1/teacher/experiments/competition-classifier/predict",
    response_model=CompetitionClassifierResponse,
)
def preview_competition_classifier(
    request: CompetitionClassifierRequest,
    current_user: User = Depends(get_current_user),
) -> CompetitionClassifierResponse:
    if current_user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher role required.")
    if not COMPETITION_MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail="The separate competition classifier artifact is unavailable.",
        )

    try:
        artifact = joblib.load(COMPETITION_MODEL_PATH)
        if not isinstance(artifact, dict) or artifact.get("target") != "root_code":
            raise ValueError("The competition model artifact has an unexpected target.")
        pipeline = artifact["pipeline"]
        predictions = pipeline.predict([build_model_text(request.model_dump())])
        if len(predictions) != 1 or not str(predictions[0]).strip():
            raise ValueError("The competition model did not return one root code.")
    except (OSError, EOFError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise HTTPException(
            status_code=503,
            detail="The separate competition classifier artifact could not process this request.",
        ) from exc

    return CompetitionClassifierResponse(
        predicted_root_code=str(predictions[0]),
        status="experimental_unverified_labels",
        notice=(
            "Experimental preview only. Competition labels have not been independently "
            "verified; this result is not persisted or used by MathMitra's live diagnosis."
        ),
    )


@app.get(
    "/api/v1/curriculum/profiles",
    response_model=CurriculumProfilesResponse,
)
def curriculum_profiles() -> CurriculumProfilesResponse:
    try:
        with CURRICULUM_PROFILES_PATH.open(encoding="utf-8") as profiles_file:
            data = json.load(profiles_file)
        return CurriculumProfilesResponse.model_validate(data)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Curriculum profile data is unavailable or invalid.",
        ) from exc


@app.get(
    "/api/v1/curriculum/classes",
    response_model=CurriculumClassesResponse,
)
def curriculum_classes() -> CurriculumClassesResponse:
    return CurriculumClassesResponse(
        classes=[
            CurriculumClassOption(
                grade=grade,
                label=f"Class {grade}",
                curriculum_profile_id="in-ncert-cbse",
                chapter_data_status="pending_academic_review",
            )
            for grade in SUPPORTED_NCERT_CLASSES
        ]
    )


@app.get(
    "/api/v1/curriculum/classes/{grade}/chapters",
    response_model=CurriculumChapterListResponse,
)
def curriculum_chapters(grade: int) -> CurriculumChapterListResponse:
    if grade not in SUPPORTED_NCERT_CLASSES:
        raise HTTPException(status_code=404, detail="Curriculum class not found.")
    return CurriculumChapterListResponse(
        grade=grade,
        chapters=[],
        content_review="pending_academic_review",
        notice=(
            "The repository does not yet contain a verified NCERT chapter map for "
            "this class. Chapter names and ordering are withheld until reviewed."
        ),
    )


def load_concepts() -> list[dict]:
    concepts: list[dict] = []
    concept_directory = WORKSPACE_ROOT / "curriculum" / "concepts"
    for concept_path in sorted(concept_directory.glob("*json")):
        if "questions" in concept_path.name:
            continue
        with concept_path.open(encoding="utf-8") as concepts_file:
            concepts.extend(json.load(concepts_file).get("concepts", []))
    return concepts


def load_questions() -> list[dict]:
    questions: list[dict] = []
    concept_directory = WORKSPACE_ROOT / "curriculum" / "concepts"
    for question_path in sorted(concept_directory.glob("*questions*.json")):
        with question_path.open(encoding="utf-8") as questions_file:
            questions.extend(json.load(questions_file).get("questions", []))
    return questions


def verify_question_answer(question: dict) -> bool:
    prompt = str(question["prompt"]).strip()
    answer = str(question["answer"]).strip()
    options = [str(option).strip() for option in question.get("options", [])]
    if answer not in options or answer in question.get("distractor_tags", {}):
        return False

    from .ocr.verification import parse_latex_math

    def expression(value: str) -> sp.Expr:
        implicit_multiplication = re.sub(r"(?<=\d)(?=[a-zA-Z(])", "*", value)
        implicit_multiplication = re.sub(
            r"(?<=[a-zA-Z)])(?=[\d(])", "*", implicit_multiplication
        )
        return parse_latex_math(implicit_multiplication)

    equation_match = re.search(r"\bsolve\s+(.+?)(?:[?.]|$)", prompt, re.IGNORECASE)
    if equation_match and "=" in equation_match.group(1):
        equation = expression(equation_match.group(1))
        variable = sp.Symbol("x")
        roots = sp.solve(equation, variable)
        try:
            answer_value = expression(answer)
        except (ValueError, SyntaxError, TypeError):
            return False
        return len(roots) == 1 and sp.simplify(roots[0] - answer_value) == 0

    fractions = re.search(r"(\d+/\d+)\s*\+\s*(\d+/\d+)", prompt)
    if fractions:
        expected = sp.Rational(fractions.group(1)) + sp.Rational(fractions.group(2))
        try:
            return sp.simplify(expected - sp.Rational(answer)) == 0
        except (ValueError, ZeroDivisionError, TypeError):
            return False

    equivalent_source = re.search(
        r"equivalent to\s+(\d+/\d+)", prompt, re.IGNORECASE
    )
    if equivalent_source:
        try:
            return sp.Rational(answer) == sp.Rational(equivalent_source.group(1))
        except (ValueError, ZeroDivisionError, TypeError):
            return False

    completion = re.search(
        r"(\d+)/(\d+)\s*=\s*(\d+|\?)\s*/\s*(\d+|\?)", prompt
    )
    if completion and "?" in completion.groups():
        numerator, denominator, right_numerator, right_denominator = completion.groups()
        if right_numerator == "?":
            expected_value = sp.Rational(int(numerator) * int(right_denominator), int(denominator))
        else:
            expected_value = sp.Rational(int(right_numerator) * int(denominator), int(numerator))
        try:
            return sp.Rational(answer) == expected_value
        except (ValueError, ZeroDivisionError, TypeError):
            return False

    simplify_fraction = re.search(
        r"\bsimplify\s+(\d+/\d+)", prompt, re.IGNORECASE
    )
    if simplify_fraction:
        try:
            return sp.Rational(answer) == sp.Rational(simplify_fraction.group(1))
        except (ValueError, ZeroDivisionError, TypeError):
            return False

    simplify_match = re.search(
        r"\bsimplify\s+(.+?)(?:\s+to lowest terms)?[?.]?$", prompt, re.IGNORECASE
    )
    if simplify_match:
        try:
            return sp.simplify(
                expression(simplify_match.group(1)) - expression(answer)
            ) == 0
        except (ValueError, SyntaxError, TypeError, ZeroDivisionError):
            return False

    expand_match = re.search(r"\bexpand\s+(.+?)[?.]?$", prompt, re.IGNORECASE)
    if expand_match:
        try:
            return sp.expand(expression(expand_match.group(1))) == sp.expand(
                expression(answer)
            )
        except (ValueError, SyntaxError, TypeError, ZeroDivisionError):
            return False

    shaded = re.search(r"(\d+)\s+(?:of|out of)\s+(\d+)\s+equal parts", prompt)
    if shaded:
        return sp.Rational(answer) == sp.Rational(
            int(shaded.group(1)), int(shaded.group(2))
        )
    shaded = re.search(
        r"(\d+)\s+equal parts.*?(\d+)\s+(?:are\s+)?shaded", prompt, re.IGNORECASE
    )
    if shaded:
        return sp.Rational(answer) == sp.Rational(
            int(shaded.group(2)), int(shaded.group(1))
        )

    coloured = re.search(
        r"divided into (\d+) equal parts.*?(\d+) parts? (?:are\s+)?coloured",
        prompt,
        re.IGNORECASE,
    )
    if coloured:
        try:
            return sp.Rational(answer) == sp.Rational(
                int(coloured.group(2)), int(coloured.group(1))
            )
        except (ValueError, ZeroDivisionError, TypeError):
            return False

    statement = re.search(
        r"Which statement correctly describes the fraction (\d+)/(\d+)?",
        prompt,
        re.IGNORECASE,
    )
    if statement:
        return answer == (
            f"{int(statement.group(1))} parts out of "
            f"{int(statement.group(2))} equal parts"
        )

    shaded = re.search(
        r"(\d+)\s+(?:equal\s+)?sections.*?(\d+)\s+sections?\s+(?:are\s+)?(?:shaded|coloured)",
        prompt,
        re.IGNORECASE,
    )
    if shaded:
        return sp.Rational(answer) == sp.Rational(
            int(shaded.group(2)), int(shaded.group(1))
        )

    shaded = re.search(
        r"(\d+)\s+equal\s+(?:triangles|parts).*?(\d+)\s+(?:triangles|parts)\s+(?:are\s+)?shaded",
        prompt,
        re.IGNORECASE,
    )
    if shaded:
        return sp.Rational(answer) == sp.Rational(
            int(shaded.group(2)), int(shaded.group(1))
        )

    hours = re.search(r"What fraction of a day is (\d+) hours?", prompt, re.IGNORECASE)
    if hours:
        try:
            return sp.Rational(answer) == sp.Rational(int(hours.group(1)), 24)
        except (ValueError, ZeroDivisionError, TypeError):
            return False

    pizza = re.search(
        r"A (\d+)-piece pizza.*?(\d+) pieces? remaining",
        prompt,
        re.IGNORECASE,
    )
    if pizza:
        try:
            return sp.Rational(answer) == sp.Rational(
                int(pizza.group(2)), int(pizza.group(1))
            )
        except (ValueError, ZeroDivisionError, TypeError):
            return False

    apples = re.search(
        r"What fraction of (\d+) apples is (\d+) apples?",
        prompt,
        re.IGNORECASE,
    )
    if apples:
        try:
            return sp.Rational(answer) == sp.Rational(
                int(apples.group(2)), int(apples.group(1))
            )
        except (ValueError, ZeroDivisionError, TypeError):
            return False

    visual = question.get("visual")
    if visual:
        shaded_count = str(visual).count("●")
        total_count = shaded_count + str(visual).count("○")
        if total_count:
            return sp.Rational(answer) == sp.Rational(shaded_count, total_count)

    more_than = re.search(
        r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+more than x",
        prompt,
        re.IGNORECASE,
    )
    if more_than:
        word_numbers = {
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
            "nine": 9,
            "ten": 10,
        }
        added_value = word_numbers.get(
            more_than.group(1).lower(),
            int(more_than.group(1))
            if more_than.group(1).isdigit()
            else 0,
        )
        try:
            return sp.simplify(
                expression(answer) - (sp.Symbol("x") + added_value)
            ) == 0
        except (ValueError, SyntaxError, TypeError):
            return False

    twice_then_add = re.search(
        r"twice x.*?add\s+(\d+)", prompt, re.IGNORECASE
    )
    if twice_then_add:
        try:
            return sp.simplify(
                expression(answer)
                - (2 * sp.Symbol("x") + int(twice_then_add.group(1)))
            ) == 0
        except (ValueError, SyntaxError, TypeError):
            return False

    return False


def owner_token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def require_assessment_owner(
    assessment: AssessmentSession,
    current_user: User | None,
    owner_token: str | None,
) -> None:
    if assessment.user_id:
        if current_user is None or current_user.id != assessment.user_id:
            raise HTTPException(status_code=403, detail="Assessment owner required.")
        return
    expected = assessment.owner_token_hash
    if not owner_token or not expected:
        raise HTTPException(status_code=401, detail="Assessment owner token required.")
    if not secrets.compare_digest(owner_token_digest(owner_token), expected):
        raise HTTPException(status_code=403, detail="Invalid assessment owner token.")


@app.post("/api/v1/ocr/scan", response_model=OCRScanResponse)
async def scan_uploaded_solution(
    file: UploadFile = File(...),
    current_user: User | None = Depends(get_optional_user),
) -> OCRScanResponse:
    if file.content_type == "application/pdf":
        pdf_bytes = await file.read()
        if len(pdf_bytes) > MAX_PDF_BYTES:
            raise HTTPException(
                status_code=413,
                detail="The uploaded PDF must be 20 MB or smaller.",
            )
        try:
            pages = render_pdf_pages(pdf_bytes)
        except PDFLimitError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except PDFInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            provider = get_ocr_provider()
            lines: list[OCRLineResponse] = []
            for page_index, image_bytes in enumerate(pages, start=1):
                for line in scan_lines(image_bytes, provider):
                    lines.append(
                        OCRLineResponse(
                            line_id=f"p{page_index}-{line.line_id}",
                            latex=line.latex,
                            confidence=line.confidence,
                            bbox={**line.bbox, "page": page_index},
                            confirmed=False,
                        )
                    )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except httpx.ConnectError as exc:
            raise HTTPException(
                status_code=503,
                detail="Uni-MuMER 3B OCR service is unavailable. Check UNIMUMER_OCR_URL and service status.",
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail="The Uni-MuMER 3B OCR service could not process this PDF.",
            ) from exc
        return OCRScanResponse(
            lines=lines,
            provider=provider.__class__.__name__,
            notice=(
                f"Rendered and processed {len(pages)} PDF page(s) in memory; "
                "the PDF is not retained. Confirm or edit each line before verification."
            ),
        )

    allowed_types = {"image/jpeg", "image/png", "image/webp"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG, PNG or WebP image.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=422, detail="The uploaded image is empty.")
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="The uploaded image must be 10 MB or smaller.",
        )

    try:
        segments = segment_lines(image_bytes)
    except ValueError as exc:
        if "resolution" in str(exc):
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        raise HTTPException(
            status_code=422,
            detail="The uploaded file is not a supported readable image.",
        ) from exc
    try:
        provider = get_ocr_provider()
        lines = scan_lines(image_bytes, provider)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except httpx.ConnectError as exc:
        raise HTTPException(
            status_code=503,
            detail="Uni-MuMER 3B OCR service is unavailable. Check UNIMUMER_OCR_URL and service status.",
        ) from exc
    except (httpx.HTTPError, ValueError):
        raise HTTPException(
            status_code=502,
            detail="The Uni-MuMER 3B OCR service could not process this image.",
        )
    return OCRScanResponse(
        lines=[
            OCRLineResponse(
                line_id=line.line_id,
                latex=line.latex,
                confidence=line.confidence,
                bbox=line.bbox,
                confirmed=False,
            )
            for line in lines
        ],
        provider=provider.__class__.__name__,
        notice=(
            "The uploaded image is processed in memory and not retained. "
            "Confirm or edit each line before step verification."
        ),
    )


@app.post(
    "/api/v1/assessments/{assessment_id}/working-uploads",
    response_model=AssessmentWorkingUploadResponse,
)
async def upload_assessment_working(
    assessment_id: str,
    question_id: str = Form(...),
    retention_confirmed: bool = Form(...),
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AssessmentWorkingUploadResponse:
    if current_user.role != "student":
        raise HTTPException(status_code=403, detail="Student role required.")
    if not retention_confirmed:
        raise HTTPException(
            status_code=422,
            detail="Confirm that this upload may be retained with your assessment.",
        )
    session = (
        db.query(AssessmentSession)
        .filter(
            AssessmentSession.id == assessment_id,
            AssessmentSession.user_id == current_user.id,
        )
        .first()
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Assessment not found.")
    queue = json.loads(session.question_queue)
    if (
        session.status != "in_progress"
        or not queue
        or queue[0]["question_id"] != question_id
    ):
        raise HTTPException(status_code=409, detail="Question is not active.")

    content_type = file.content_type or ""
    size_limit = MAX_PDF_BYTES if content_type == "application/pdf" else 10 * 1024 * 1024
    if content_type not in {"application/pdf", "image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG, PNG, WebP image or PDF.",
        )
    file_bytes = await file.read(size_limit + 1)
    if not file_bytes:
        raise HTTPException(status_code=422, detail="The uploaded file is empty.")
    if len(file_bytes) > size_limit:
        raise HTTPException(status_code=413, detail="The uploaded file is too large.")

    safe_filename = Path(file.filename or "working-upload").name[:255]
    ocr_upload = UploadFile(
        file=BytesIO(file_bytes),
        filename=safe_filename,
        headers=Headers({"content-type": content_type}),
    )
    try:
        scan = await scan_uploaded_solution(ocr_upload, current_user)
    finally:
        await ocr_upload.close()
    if len(scan.lines) > 40:
        raise HTTPException(
            status_code=422,
            detail="This upload produced more than 40 OCR lines. Split the work into smaller pages.",
        )

    entry = AssessmentWorkingUpload(
        student_id=current_user.id,
        assessment_id=session.id,
        question_id=question_id,
        filename=safe_filename,
        content_type=content_type,
        file_data=file_bytes,
        ocr_lines=json.dumps(
            [line.model_dump() for line in scan.lines],
            ensure_ascii=False,
        ),
    )
    db.add(entry)
    db.commit()
    db.refresh(entry)
    return AssessmentWorkingUploadResponse(
        id=entry.id,
        assessment_id=entry.assessment_id,
        question_id=entry.question_id,
        filename=entry.filename,
        content_type=entry.content_type,
        lines=scan.lines,
        confirmed=False,
    )


@app.put(
    "/api/v1/assessments/{assessment_id}/working-uploads/{upload_id}/confirm",
    response_model=AssessmentWorkingUploadResponse,
)
def confirm_assessment_working_transcription(
    assessment_id: str,
    upload_id: str,
    request: AssessmentWorkingUploadConfirmRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AssessmentWorkingUploadResponse:
    entry = (
        db.query(AssessmentWorkingUpload)
        .filter(
            AssessmentWorkingUpload.id == upload_id,
            AssessmentWorkingUpload.assessment_id == assessment_id,
            AssessmentWorkingUpload.student_id == current_user.id,
        )
        .first()
    )
    if entry is None or entry.attempt_id is not None:
        raise HTTPException(status_code=404, detail="Working upload not found.")

    original_lines = json.loads(entry.ocr_lines)
    submitted_lines = request.lines
    if (
        len(submitted_lines) != len(original_lines)
        or {line.line_id for line in submitted_lines}
        != {line["line_id"] for line in original_lines}
    ):
        raise HTTPException(
            status_code=422,
            detail="Confirm or correct each original OCR line without adding or removing lines.",
        )
    corrected_text = "\n".join(line.latex.strip() for line in submitted_lines)
    if len(corrected_text) > 4000:
        raise HTTPException(
            status_code=422,
            detail="The confirmed transcription must be 4000 characters or fewer.",
        )
    confirmed_lines = [
        line.model_copy(update={"confirmed": True}) for line in submitted_lines
    ]
    entry.confirmed_lines = json.dumps(
        [line.model_dump() for line in confirmed_lines],
        ensure_ascii=False,
    )
    db.commit()
    return AssessmentWorkingUploadResponse(
        id=entry.id,
        assessment_id=entry.assessment_id,
        question_id=entry.question_id,
        filename=entry.filename,
        content_type=entry.content_type,
        lines=confirmed_lines,
        confirmed=True,
    )


@app.delete(
    "/api/v1/assessments/{assessment_id}/working-uploads/{upload_id}",
    status_code=204,
)
def delete_assessment_working_upload(
    assessment_id: str,
    upload_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    entry = (
        db.query(AssessmentWorkingUpload)
        .filter(
            AssessmentWorkingUpload.id == upload_id,
            AssessmentWorkingUpload.assessment_id == assessment_id,
            AssessmentWorkingUpload.student_id == current_user.id,
            AssessmentWorkingUpload.attempt_id.is_(None),
        )
        .first()
    )
    if entry is None:
        raise HTTPException(status_code=404, detail="Working upload not found.")
    db.delete(entry)
    db.commit()
    return Response(status_code=204)


@app.post("/api/v1/steps/verify", response_model=StepVerifyResponse)
def verify_solution_steps(
    request: StepVerifyRequest,
    current_user: User | None = Depends(get_optional_user),
) -> StepVerifyResponse:
    if not request.lines:
        raise HTTPException(status_code=422, detail="At least one solution line is required.")
    if len(request.lines) > 40:
        raise HTTPException(status_code=422, detail="Verify at most 40 steps at a time.")
    from .ocr.verification import verify_steps

    lines, first_invalid = verify_steps(
        [line.model_dump() for line in request.lines]
    )
    return StepVerifyResponse(
        lines=[
            VerifiedStepResponse(
                line_id=line.line_id,
                latex=line.latex,
                status=line.status,
                message=line.message,
                error_hypotheses=line.error_hypotheses,
            )
            for line in lines
        ],
        first_invalid_line_id=first_invalid,
        notice=(
            "Symbolic verification is conservative. Unsupported or unconfirmed "
            "steps are marked unverifiable, not incorrect."
        ),
    )


@app.post("/api/v1/ocr/scan-batch")
async def scan_uploaded_solution_batch(
    files: list[UploadFile] = File(...),
    current_user: User | None = Depends(get_optional_user),
) -> dict:
    if len(files) > 10:
        raise HTTPException(status_code=422, detail="Upload at most 10 solution pages.")

    all_lines: list[OCRLineResponse] = []
    providers: set[str] = set()
    page_count = 0
    allowed_types = {"image/jpeg", "image/png", "image/webp", "application/pdf"}
    if any(file.content_type == "application/pdf" for file in files):
        if len(files) != 1:
            raise HTTPException(
                status_code=422,
                detail="Upload a PDF by itself, or upload image pages without a PDF.",
            )
    try:
        provider = get_ocr_provider()
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    for page_index, file in enumerate(files, start=1):
        if file.content_type not in allowed_types:
            raise HTTPException(
                status_code=415,
                detail=f"Page {page_index} must be a JPEG, PNG, WebP image or PDF.",
            )
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(
                status_code=422,
                detail=f"Page {page_index} is empty.",
            )
        if file.content_type == "application/pdf":
            if len(image_bytes) > MAX_PDF_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="The uploaded PDF must be 20 MB or smaller.",
                )
            try:
                page_images = render_pdf_pages(image_bytes)
            except PDFLimitError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            except PDFInputError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            try:
                for pdf_page_index, pdf_image_bytes in enumerate(page_images, start=1):
                    for line in scan_lines(pdf_image_bytes, provider):
                        all_lines.append(
                            OCRLineResponse(
                                line_id=f"p{pdf_page_index}-{line.line_id}",
                                latex=line.latex,
                                confidence=line.confidence,
                                bbox={
                                    **line.bbox,
                                    "page": pdf_page_index,
                                },
                                confirmed=False,
                            )
                        )
            except httpx.ConnectError as exc:
                raise HTTPException(
                    status_code=503,
                    detail="Uni-MuMER 3B OCR service is unavailable. Check UNIMUMER_OCR_URL and service status.",
                ) from exc
            except (httpx.HTTPError, ValueError) as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Uni-MuMER 3B could not process PDF page {pdf_page_index}.",
                ) from exc
            page_count += len(page_images)
            providers.add(provider.__class__.__name__)
            continue
        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail=f"Page {page_index} exceeds 10 MB.",
            )
        try:
            lines = scan_lines(image_bytes, provider)
        except httpx.ConnectError as exc:
            raise HTTPException(
                status_code=503,
                detail="Uni-MuMER 3B OCR service is unavailable. Check UNIMUMER_OCR_URL and service status.",
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Uni-MuMER 3B could not process page {page_index}.",
            ) from exc
        page_count += 1
        for line in lines:
            all_lines.append(
                OCRLineResponse(
                    line_id=f"p{page_index}-{line.line_id}",
                    latex=line.latex,
                    confidence=line.confidence,
                    bbox={
                        **line.bbox,
                        "page": page_index,
                    },
                    confirmed=False,
                )
            )
        providers.add(provider.__class__.__name__)

    return {
        "pages": page_count,
        "lines": [line.model_dump() for line in all_lines],
        "provider": sorted(providers)[0] if providers else "none",
        "notice": (
            "All pages are processed in memory and not retained. "
            "Confirm or edit each transcription before verification."
        ),
    }


def build_line_analyses(
    topic: str,
    ordered_lines: list[OCRLineResponse],
    line_results: list,
) -> list[SolutionLineAnalysisResponse]:
    result_by_id = {item.line_id: item for item in line_results}
    fallback = {}
    sequence_text = []
    for index, line in enumerate(ordered_lines):
        result = result_by_id[line.line_id]
        if result.status == "invalid":
            hint = "Compare this line with the previous line and identify the operation that changed."
        elif result.status == "valid":
            hint = "Explain why this transformation preserves the previous equation."
        else:
            hint = "Confirm or edit this transcription before analyzing the mathematical step."
        fallback[line.line_id] = hint
        previous_line = ordered_lines[index - 1].latex if index > 0 else "none"
        next_line = ordered_lines[index + 1].latex if index + 1 < len(ordered_lines) else "none"
        sequence_text.append(
            f"{line.line_id}: previous={previous_line}; "
            f"current={line.latex}; next={next_line}; "
            f"symbolic_status={result.status}"
        )

    ai_hints = fallback.copy()
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        try:
            from groq import Groq

            completion = Groq(api_key=api_key).chat.completions.create(
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                temperature=0.1,
                timeout=20.0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a careful mathematics tutor. Analyze the ordered "
                            "OCR lines in sequence. Use symbolic_status only as evidence "
                            "and never change it or claim certainty when it is unverifiable. "
                            "Return JSON as {\"line_id\": \"short Socratic hint\"}. "
                            "Do not reveal a complete solution, and do not mention OCR "
                            "confidence unless symbolic_status is unverifiable."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Topic: {topic}\n"
                            f"Ordered lines:\n" + "\n".join(sequence_text)
                        ),
                    },
                ],
            )
            generated = completion.choices[0].message.content
            parsed = json.loads(generated) if generated else {}
            if isinstance(parsed, dict):
                for line in ordered_lines:
                    candidate = parsed.get(line.line_id)
                    if isinstance(candidate, str) and candidate.strip():
                        ai_hints[line.line_id] = candidate.strip()[:500]
        except (
            APIError,
            ImportError,
            httpx.HTTPError,
            RuntimeError,
            KeyError,
            IndexError,
            TimeoutError,
            json.JSONDecodeError,
            TypeError,
        ):
            pass

    return [
        SolutionLineAnalysisResponse(
            line_id=line.line_id,
            status=result_by_id[line.line_id].status,
            ai_hint=ai_hints[line.line_id],
        )
        for line in ordered_lines
    ]


@app.post("/api/v1/solutions/analyze", response_model=SolutionAnalysisResponse)
def analyze_confirmed_solution(
    request: SolutionAnalysisRequest,
    current_user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> SolutionAnalysisResponse:
    if len(request.lines) > 40:
        raise HTTPException(status_code=422, detail="Analyze at most 40 steps.")
    from .ocr.verification import verify_steps

    ordered_lines = sorted(
        request.lines,
        key=lambda line: (
            int(line.bbox.get("page", 1)),
            int(line.bbox.get("y", 0)),
            int(line.bbox.get("x", 0)),
        ),
    )
    line_results, first_invalid = verify_steps(
        [line.model_dump() for line in ordered_lines]
    )
    statuses = [line.status for line in line_results]
    if "invalid" in statuses:
        status = "invalid"
        invalid = next(line for line in line_results if line.status == "invalid")
        hypotheses = invalid.error_hypotheses
        combined = " ".join(hypotheses)
        if "distribution" in combined or "sign_flip" in combined:
            error_type = "conceptual"
        elif "dropped_term" in combined or "wrong_operation" in combined:
            error_type = "procedural"
        else:
            error_type = "arithmetic"
        explanation = (
            f"The first likely issue is line {invalid.line_id}: "
            f"{invalid.message} The next step should be questioned rather than "
            "declared correct."
        )
        next_hint = (
            "Compare the operation used in this line with the operation in the "
            "previous line. What quantity changed differently from the prior step?"
        )
    elif statuses and all(item == "valid" for item in statuses):
        status = "valid"
        hypotheses = []
        error_type = "unclassified"
        explanation = "The confirmed steps are symbolically consistent."
        next_hint = "Can you explain in words why each transformation preserved the equation?"
    else:
        status = "unverifiable"
        hypotheses = []
        error_type = "unclassified"
        explanation = (
            "The work is not sufficient for a confident diagnosis. "
            "Confirm the transcription and low-confidence lines first."
        )
        next_hint = "Which original line or symbol needs to be corrected or confirmed?"

    line_analyses = build_line_analyses(
        request.topic,
        ordered_lines,
        line_results,
    )

    entry = None
    if current_user is not None:
        entry = SolutionAnalysis(
            student_id=current_user.id,
            topic=request.topic,
            first_invalid_line_id=first_invalid,
            status=status,
            hypotheses=json.dumps(hypotheses),
        )
        db.add(entry)
        db.commit()
        db.refresh(entry)
    return SolutionAnalysisResponse(
        analysis_id=entry.id if entry else None,
        first_invalid_line_id=first_invalid,
        status=status,
        explanation=explanation,
        hypotheses=hypotheses,
        next_hint=next_hint,
        error_type=error_type,
        line_analyses=line_analyses,
    )


@app.post("/api/v1/solutions/challenge")
def challenge_solution_analysis(
    request: SolutionChallengeRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    entry = (
        db.query(SolutionAnalysis)
        .filter(
            SolutionAnalysis.id == request.analysis_id,
            SolutionAnalysis.student_id == current_user.id,
        )
        .first()
    )
    if entry is None:
        raise HTTPException(status_code=404, detail="Solution analysis not found.")
    entry.challenged = True
    db.commit()
    return {
        "recorded": True,
        "notice": (
            "Your challenge was recorded. The diagnosis remains unconfirmed until "
            "you and a teacher review the transcription."
        ),
    }


@app.get("/api/v1/curriculum/concepts", response_model=ConceptsResponse)
def curriculum_concepts() -> ConceptsResponse:
    try:
        return ConceptsResponse.model_validate({"concepts": load_concepts()})
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Mathematical concept data is unavailable or invalid.",
        ) from exc


LESSONS_PATH = WORKSPACE_ROOT / "curriculum" / "concepts" / "lessons.json"


@app.get(
    "/api/v1/curriculum/concepts/{concept_id}/lesson",
    response_model=ConceptLesson,
)
def curriculum_concept_lesson(
    concept_id: str,
    current_user: User | None = Depends(get_optional_user),
) -> ConceptLesson:
    concept = next(
        (item for item in load_concepts() if item["id"] == concept_id),
        None,
    )
    if concept is None:
        raise HTTPException(status_code=404, detail="Concept not found.")
    try:
        with LESSONS_PATH.open(encoding="utf-8") as lesson_file:
            lesson_data = json.load(lesson_file)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Lesson data is unavailable or invalid.",
        ) from exc
    lesson = next(
        (
            item
            for item in lesson_data.get("lessons", [])
            if item["concept_id"] == concept_id
        ),
        None,
    )
    if lesson is None:
        raise HTTPException(status_code=404, detail="Lesson not found.")

    guided = [
        AssessmentQuestion.model_validate(question)
        for question in load_questions()
        if question["concept_id"] == concept_id
    ][:3]
    learning_status: Literal["not_started", "learning"] = (
        "learning" if current_user and current_user.current_concept_id == concept_id else "not_started"
    )
    return ConceptLesson(
        concept_id=concept_id,
        concept_name=concept["name"],
        description=concept["description"],
        learning_status=learning_status,
        sections=[
            LessonSection.model_validate(section)
            for section in lesson["sections"]
        ],
        worked_examples=[
            WorkedExample.model_validate(example)
            for example in lesson["worked_examples"]
        ],
        guided_practice=guided,
        visualization=lesson["visualization"],
    )


@app.get("/api/v1/curriculum/graph", response_model=ConceptGraphResponse)
def concept_dependency_graph() -> ConceptGraphResponse:
    concepts = load_concepts()
    nodes = [
        ConceptGraphNode(
            id=concept["id"],
            name=concept["name"],
            educational_level=concept["educational_level"],
            difficulty=concept["difficulty"],
            prerequisites=concept["prerequisites"],
        )
        for concept in concepts
    ]
    edges = [
        {"from": prerequisite, "to": concept["id"]}
        for concept in concepts
        for prerequisite in concept["prerequisites"]
    ]
    return ConceptGraphResponse(nodes=nodes, edges=edges)


@app.get(
    "/api/v1/curriculum/mappings",
    response_model=ConceptMappingsResponse,
)
def curriculum_mappings() -> ConceptMappingsResponse:
    try:
        with CONCEPT_MAPPINGS_PATH.open(encoding="utf-8") as mapping_file:
            data = json.load(mapping_file)
        return ConceptMappingsResponse.model_validate(data)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Curriculum mapping data is unavailable or invalid.",
        ) from exc


@app.post("/api/v1/assessments/start", response_model=AssessmentStartResponse)
def start_assessment(
    request: AssessmentStartRequest,
    current_user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> AssessmentStartResponse:
    concepts = {concept["id"]: concept for concept in load_concepts()}
    if request.concept_id not in concepts:
        raise HTTPException(status_code=404, detail="Unknown concept.")

    questions = [
        question
        for question in load_questions()
        if question["concept_id"] == request.concept_id
    ]
    if not questions:
        raise HTTPException(
            status_code=404,
            detail="No reviewed assessment questions exist for this concept.",
        )

    assessment_id = str(uuid4())
    owner_token = secrets.token_urlsafe(32) if current_user is None else None
    queue = [{"question_id": item["id"], "depth": 0} for item in questions]
    session = AssessmentSession(
        id=assessment_id,
        user_id=current_user.id if current_user else None,
        owner_token_hash=owner_token_digest(owner_token) if owner_token else None,
        concept_id=request.concept_id,
        question_queue=json.dumps(queue),
        asked_question_ids="[]",
        status="in_progress",
    )
    db.add(session)
    db.commit()
    question = questions[0]
    return AssessmentStartResponse(
        assessment_id=assessment_id,
        owner_token=owner_token,
        question=AssessmentQuestion.model_validate(question),
        remaining=len(queue),
    )


@app.post(
    "/api/v1/assessments/subtopic-test",
    response_model=AssessmentStartResponse,
)
def start_subtopic_test(
    request: SubtopicTestStartRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AssessmentStartResponse:
    if current_user.role != "student":
        raise HTTPException(status_code=403, detail="Student role required.")
    concepts = {concept["id"]: concept for concept in load_concepts()}
    if request.concept_id not in concepts:
        raise HTTPException(status_code=404, detail="Unknown subtopic concept.")
    pool = [
        question
        for question in load_questions()
        if question["concept_id"] == request.concept_id
    ]
    if len(pool) < 5:
        raise HTTPException(
            status_code=409,
            detail="At least five reviewed questions are required for a subtopic test.",
        )
    selected: list[dict] = []
    for difficulty in ("foundation", "application", "advanced"):
        selected.extend(
            question
            for question in pool
            if question["difficulty"] == difficulty
        )
    selected = selected[:5]
    if len(selected) < 5:
        selected = pool[:5]

    assessment_id = str(uuid4())
    queue = [{"question_id": item["id"], "depth": 0} for item in selected]
    concept_name = concepts[request.concept_id]["name"]
    session = AssessmentSession(
        id=assessment_id,
        user_id=current_user.id,
        concept_id=request.concept_id,
        test_type="subtopic_test",
        test_name=f"{concept_name} - 5-question subtopic test",
        subtopic_id=request.concept_id,
        question_queue=json.dumps(queue),
        asked_question_ids="[]",
        status="in_progress",
    )
    db.add(session)
    db.commit()
    return AssessmentStartResponse(
        assessment_id=assessment_id,
        owner_token=None,
        question=AssessmentQuestion.model_validate(selected[0]),
        remaining=len(queue),
        test_type="subtopic_test",
        test_name=session.test_name,
    )


@app.post(
    "/api/v1/assessments/chapter-test",
    response_model=AssessmentStartResponse,
)
def start_chapter_test(
    request: ChapterTestStartRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AssessmentStartResponse:
    if current_user.role != "student":
        raise HTTPException(status_code=403, detail="Student role required.")
    if request.chapter_id != "prototype-fractions":
        raise HTTPException(
            status_code=409,
            detail="The 30-question chapter test is available only for the reviewed prototype fractions chapter.",
        )

    concept_ids = [
        "fractions-understanding",
        "equivalent-fractions",
        "adding-unlike-fractions",
    ]
    selected: list[dict] = []
    for concept_id in concept_ids:
        pool = [
            question
            for question in load_questions()
            if question["concept_id"] == concept_id
        ]
        if len(pool) < 10:
            raise HTTPException(
                status_code=409,
                detail="Insufficient prototype chapter questions are available.",
            )
        selected.extend(pool[:10])
    if len(selected) != 30:
        raise HTTPException(
            status_code=409,
            detail="The prototype chapter test could not be assembled to exactly 30 questions.",
        )

    assessment_id = str(uuid4())
    queue = [{"question_id": item["id"], "depth": 0} for item in selected]
    session = AssessmentSession(
        id=assessment_id,
        user_id=current_user.id,
        concept_id=request.chapter_id,
        test_type="chapter_test",
        test_name="Prototype Fractions - 30-question chapter test",
        chapter_id=request.chapter_id,
        question_queue=json.dumps(queue),
        asked_question_ids="[]",
        status="in_progress",
    )
    db.add(session)
    db.commit()
    return AssessmentStartResponse(
        assessment_id=assessment_id,
        owner_token=None,
        question=AssessmentQuestion.model_validate(selected[0]),
        remaining=len(queue),
        test_type="chapter_test",
        test_name=session.test_name,
    )


@app.post("/api/v1/assessments/answer", response_model=AssessmentAnswerResponse)
def answer_assessment(
    request: AssessmentAnswerRequest,
    current_user: User | None = Depends(get_optional_user),
    owner_token: str | None = Header(default=None, alias="X-Assessment-Owner-Token"),
    db: Session = Depends(get_db),
) -> AssessmentAnswerResponse:
    session = (
        db.query(AssessmentSession)
        .filter(AssessmentSession.id == request.assessment_id)
        .first()
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Assessment not found.")
    require_assessment_owner(session, current_user, owner_token)

    questions = {question["id"]: question for question in load_questions()}
    question = questions.get(request.question_id)
    queue: list[dict] = json.loads(session.question_queue)
    asked: list[str] = json.loads(session.asked_question_ids)
    if question is None or not queue or session.status != "in_progress":
        raise HTTPException(status_code=400, detail="Invalid assessment question.")

    current_item = queue[0]
    if current_item["question_id"] != request.question_id:
        raise HTTPException(status_code=400, detail="Question is not active.")
    if request.time_taken_ms < 0:
        raise HTTPException(status_code=422, detail="Time taken cannot be negative.")
    working_uploads: list[AssessmentWorkingUpload] = []
    if request.working_upload_ids:
        if session.user_id is None or current_user is None:
            raise HTTPException(
                status_code=403,
                detail="Sign in to attach working uploads to an assessment.",
            )
        working_uploads = (
            db.query(AssessmentWorkingUpload)
            .filter(
                AssessmentWorkingUpload.id.in_(request.working_upload_ids),
                AssessmentWorkingUpload.student_id == current_user.id,
                AssessmentWorkingUpload.assessment_id == session.id,
                AssessmentWorkingUpload.question_id == request.question_id,
                AssessmentWorkingUpload.attempt_id.is_(None),
            )
            .all()
        )
        if len(working_uploads) != len(request.working_upload_ids):
            raise HTTPException(
                status_code=404,
                detail="One or more working uploads were not found for this question.",
            )
        if any(not upload.confirmed_lines for upload in working_uploads):
            raise HTTPException(
                status_code=409,
                detail="Confirm the OCR transcription before submitting working.",
            )
    confirmed_transcriptions = [
        "\n".join(
            line["latex"].strip()
            for line in json.loads(upload.confirmed_lines or "[]")
        )
        for upload in working_uploads
    ]
    working_parts = [
        part
        for part in [
            request.working_text.strip() if request.working_text else "",
            *confirmed_transcriptions,
        ]
        if part
    ]
    combined_working_text = "\n".join(working_parts) or None
    if combined_working_text and len(combined_working_text) > 4000:
        raise HTTPException(
            status_code=422,
            detail="Combined typed and uploaded working must be 4000 characters or fewer.",
        )
    normalised_response = request.response.strip().lower()
    normalised_answer = str(question["answer"]).strip().lower()
    correct = normalised_response == normalised_answer
    is_prerequisite = question["concept_id"] != session.concept_id
    error_tag = (
        question.get("distractor_tags", {}).get(normalised_response)
        if not correct
        else None
    )
    if not correct and error_tag is None:
        error_tag = "unclassified_error"
    attempt = AssessmentAttempt(
        session_id=session.id,
        user_id=session.user_id,
        question_id=question["id"],
        question_prompt=question["prompt"],
        expected_answer=str(question["answer"]),
        answer_explanation=question["explanation"],
        concept_id=question["concept_id"],
        response=request.response.strip(),
        working_text=combined_working_text,
        correct=correct,
        time_taken_ms=request.time_taken_ms,
        confidence_before=request.confidence_before,
        error_category=error_tag,
        difficulty=question["difficulty"],
        is_prerequisite=is_prerequisite,
    )
    db.add(attempt)
    db.flush()
    for upload in working_uploads:
        upload.attempt_id = attempt.id
    confidence_state, repeated_mistake = update_bug_bank(
        db,
        session.user_id,
        session.id,
        attempt.id,
        question,
        request.response,
        correct,
        request.confidence_before,
    )
    asked.append(request.question_id)
    queue.pop(0)

    if not correct and session.test_type == "adaptive":
        concept_map = {concept["id"]: concept for concept in load_concepts()}
        concept = concept_map.get(question["concept_id"], {})
        current_depth = int(current_item["depth"])
        maximum_depth = 3
        present_ids = {
            item["question_id"] for item in queue
        } | set(asked)
        prerequisite_queue = []
        if current_depth < maximum_depth:
            for prerequisite_id in concept.get("prerequisites", []):
                prerequisite_questions = [
                    item
                    for item in questions.values()
                    if item["concept_id"] == prerequisite_id
                    and item["id"] not in present_ids
                ]
                if prerequisite_questions:
                    prerequisite_queue.append(
                        {
                            "question_id": prerequisite_questions[0]["id"],
                            "depth": current_depth + 1,
                        }
                    )
                    present_ids.add(prerequisite_questions[0]["id"])
        queue = prerequisite_queue + queue

    complete = not queue
    session.question_queue = json.dumps(queue)
    session.asked_question_ids = json.dumps(asked)
    if complete:
        session.status = "completed"
        session.completed_at = datetime.now(timezone.utc)
    db.commit()

    next_question = None
    if not complete:
        next_question = AssessmentQuestion.model_validate(
            questions[queue[0]["question_id"]]
        )

    return AssessmentAnswerResponse(
        attempt_id=attempt.id,
        correct=correct,
        explanation=question["explanation"],
        question=next_question,
        remaining=len(queue),
        complete=complete,
        confidence_pattern=confidence_state,
        repeated_mistake=repeated_mistake,
    )


@app.post("/api/v1/assessments/reflection")
def save_assessment_reflection(
    request: AssessmentReflectionRequest,
    current_user: User | None = Depends(get_optional_user),
    owner_token: str | None = Header(default=None, alias="X-Assessment-Owner-Token"),
    db: Session = Depends(get_db),
) -> dict[str, str]:
    session = (
        db.query(AssessmentSession)
        .filter(AssessmentSession.id == request.assessment_id)
        .first()
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Assessment not found.")
    require_assessment_owner(session, current_user, owner_token)
    attempt = (
        db.query(AssessmentAttempt)
        .filter(
            AssessmentAttempt.session_id == session.id,
            AssessmentAttempt.question_id == request.question_id,
        )
        .order_by(AssessmentAttempt.created_at.desc())
        .first()
    )
    if attempt is None:
        raise HTTPException(status_code=404, detail="Assessment response not found.")
    attempt.reflection_category = request.reflection_category
    attempt.partial_attempt = request.partial_attempt
    attempt.reflection_note = (
        request.reflection_note.strip() if request.reflection_note else None
    )
    db.commit()
    return {"status": "saved"}


@app.get("/api/v1/assessments/results/{assessment_id}", response_model=AssessmentResult)
def assessment_results(
    assessment_id: str,
    current_user: User | None = Depends(get_optional_user),
    owner_token: str | None = Header(default=None, alias="X-Assessment-Owner-Token"),
    db: Session = Depends(get_db),
) -> AssessmentResult:
    session = (
        db.query(AssessmentSession)
        .filter(AssessmentSession.id == assessment_id)
        .first()
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Assessment not found.")
    require_assessment_owner(session, current_user, owner_token)
    if session.status != "completed":
        raise HTTPException(status_code=409, detail="Assessment is not complete.")

    attempts = (
        db.query(AssessmentAttempt)
        .filter(AssessmentAttempt.session_id == session.id)
        .all()
    )
    target_attempts = (
        attempts
        if session.test_type == "chapter_test"
        else [
            attempt
            for attempt in attempts
            if attempt.concept_id == session.concept_id
        ]
    )
    if not target_attempts:
        raise HTTPException(status_code=409, detail="Assessment has no recorded answers.")

    concepts = {concept["id"]: concept for concept in load_concepts()}
    target = concepts.get(session.concept_id)
    correct_count = sum(attempt.correct for attempt in target_attempts)
    total_count = len(target_attempts)
    score_percent = round(100 * correct_count / total_count)
    if score_percent >= 75:
        mastery_band = "secure"
    elif score_percent >= 40:
        mastery_band = "developing"
    else:
        mastery_band = "needs_foundation"

    prerequisites = (
        [
            Concept.model_validate(concepts[prerequisite_id])
            for prerequisite_id in target["prerequisites"]
            if prerequisite_id in concepts
        ]
        if target
        else []
    )
    subtopic_totals: dict[str, list[bool]] = {}
    difficulty_totals: dict[str, list[bool]] = {}
    confidence_totals = {
        "very_unsure": 0,
        "unsure": 0,
        "somewhat_confident": 0,
        "confident": 0,
        "very_confident": 0,
    }
    concepts_by_id = concepts
    for attempt in target_attempts:
        subtopic_name = concepts_by_id.get(attempt.concept_id, {}).get(
            "name", attempt.concept_id
        )
        subtopic_totals.setdefault(subtopic_name, []).append(attempt.correct)
        difficulty_totals.setdefault(attempt.difficulty, []).append(attempt.correct)
        if attempt.confidence_before is not None:
            confidence_key = {
                1: "very_unsure",
                2: "unsure",
                3: "somewhat_confident",
                4: "confident",
                5: "very_confident",
            }.get(attempt.confidence_before)
            if confidence_key:
                confidence_totals[confidence_key] += 1
    subtopic_performance = {
        name: round(100 * sum(values) / len(values))
        for name, values in subtopic_totals.items()
    }
    difficulty_performance = {
        name: round(100 * sum(values) / len(values))
        for name, values in difficulty_totals.items()
    }

    result = AssessmentResult(
        assessment_id=assessment_id,
        concept_id=session.concept_id,
        correct=correct_count,
        total=total_count,
        score_percent=score_percent,
        mastery_band=mastery_band,
        prerequisites_to_review=prerequisites,
        subtopic_performance=subtopic_performance,
        difficulty_performance=difficulty_performance,
        confidence_distribution=confidence_totals,
    )

    if not db.query(AssessmentHistory).filter(
        AssessmentHistory.assessment_id == assessment_id
    ).first():
        db.add(
            AssessmentHistory(
                user_id=session.user_id,
                concept_id=session.concept_id,
                assessment_id=assessment_id,
                correct=correct_count,
                total=total_count,
                score_percent=score_percent,
                mastery_band=mastery_band,
            )
        )
        db.commit()
        if session.user_id:
            mastery = (
                db.query(MasteryRecord)
                .filter(
                    MasteryRecord.student_id == session.user_id,
                    MasteryRecord.concept_id == session.concept_id,
                )
                .first()
            )
            if mastery is None:
                mastery = MasteryRecord(
                    student_id=session.user_id,
                    concept_id=session.concept_id,
                    foundation_score=0,
                    application_score=0,
                    advanced_score=0,
                    evidence_count=0,
                )
                db.add(mastery)
            mastery.evidence_count = (mastery.evidence_count or 0) + 1
            for difficulty, field in (
                ("foundation", "foundation_score"),
                ("application", "application_score"),
                ("advanced", "advanced_score"),
            ):
                difficulty_attempts = (
                    db.query(AssessmentAttempt)
                    .filter(
                        AssessmentAttempt.user_id == session.user_id,
                        AssessmentAttempt.concept_id == session.concept_id,
                        AssessmentAttempt.difficulty == difficulty,
                        AssessmentAttempt.is_prerequisite.is_(False),
                    )
                    .all()
                )
                if difficulty_attempts:
                    difficulty_score = round(
                        100
                        * sum(item.correct for item in difficulty_attempts)
                        / len(difficulty_attempts)
                    )
                    setattr(mastery, field, difficulty_score)
            db.commit()
    return result


@app.get("/api/v1/student/dashboard", response_model=StudentDashboard)
def student_dashboard(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StudentDashboard:
    histories = (
        db.query(AssessmentHistory)
        .filter(AssessmentHistory.user_id == current_user.id)
        .order_by(AssessmentHistory.created_at.desc())
        .limit(10)
        .all()
    )
    if histories:
        average_score = round(
            sum(history.score_percent for history in histories) / len(histories)
        )
    else:
        average_score = 0

    concepts = {concept["id"]: concept for concept in load_concepts()}
    all_histories = (
        db.query(AssessmentHistory)
        .filter(AssessmentHistory.user_id == current_user.id)
        .order_by(AssessmentHistory.created_at.desc())
        .all()
    )
    assessment_ids = [history.assessment_id for history in all_histories]
    sessions = (
        db.query(AssessmentSession)
        .filter(
            AssessmentSession.id.in_(assessment_ids),
            AssessmentSession.user_id == current_user.id,
        )
        .all()
        if assessment_ids
        else []
    )
    sessions_by_id = {session.id: session for session in sessions}
    independent_history_by_concept: dict[str, list[AssessmentHistory]] = {}
    for history in all_histories:
        session = sessions_by_id.get(history.assessment_id)
        if (
            session is None
            or session.revision_of_id is not None
            or session.bug_bank_entry_id is not None
            or session.test_type == "chapter_test"
        ):
            continue
        independent_history_by_concept.setdefault(history.concept_id, []).append(
            history
        )
    topic_mastery: list[TopicMasterySummary] = []
    for concept_id, topic_histories in independent_history_by_concept.items():
        average_topic_score = sum(
            history.score_percent for history in topic_histories
        ) / len(topic_histories)
        topic_mastery.append(
            TopicMasterySummary(
                concept_id=concept_id,
                concept_name=concepts.get(concept_id, {}).get("name", concept_id),
                assessment_count=len(topic_histories),
                average_score=round(average_topic_score),
                status=(
                    "mastered"
                    if len(topic_histories) >= MASTERY_MIN_ASSESSMENTS
                    and average_topic_score >= MASTERY_SCORE_THRESHOLD
                    else "in_progress"
                ),
                last_assessed=topic_histories[0].created_at,
            )
        )
    topic_mastery.sort(
        key=lambda item: (item.status != "in_progress", item.concept_name.casefold())
    )
    recent: list[AssessmentResult] = []
    weak_concepts: list[str] = []
    for history in histories:
        target = concepts.get(history.concept_id)
        prerequisites = []
        if target:
            prerequisites = [
                Concept.model_validate(concepts[prerequisite_id])
                for prerequisite_id in target["prerequisites"]
                if prerequisite_id in concepts
            ]
            if history.score_percent < 75 and target["name"] not in weak_concepts:
                weak_concepts.append(target["name"])
        recent.append(
            AssessmentResult(
                assessment_id=history.assessment_id,
                concept_id=history.concept_id,
                correct=history.correct,
                total=history.total,
                score_percent=history.score_percent,
                mastery_band=history.mastery_band,
                prerequisites_to_review=prerequisites,
            )
        )

    return StudentDashboard(
        user=auth_user_schema(current_user),
        assessments_completed=len(histories),
        average_score=average_score,
        recent_assessments=recent,
        weak_concepts=weak_concepts,
        topic_mastery=topic_mastery,
    )


@app.get("/api/v1/student/bug-bank", response_model=BugBankResponse)
def student_bug_bank(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BugBankResponse:
    if current_user.role != "student":
        raise HTTPException(status_code=403, detail="Student role required.")
    concepts = {concept["id"]: concept for concept in load_concepts()}
    entries = (
        db.query(BugBankEntry)
        .filter(BugBankEntry.student_id == current_user.id)
        .order_by(BugBankEntry.last_seen.desc())
        .all()
    )
    attempts = (
        db.query(AssessmentAttempt)
        .filter(AssessmentAttempt.user_id == current_user.id)
        .order_by(AssessmentAttempt.created_at.desc())
        .limit(100)
        .all()
    )
    patterns: dict[str, int] = {}
    for attempt in attempts:
        if attempt.confidence_before is None:
            continue
        pattern = confidence_pattern(attempt.correct, attempt.confidence_before)
        patterns[pattern] = patterns.get(pattern, 0) + 1
    return BugBankResponse(
        entries=[
            BugBankItem(
                id=entry.id,
                concept_id=entry.concept_id,
                concept_name=concepts.get(entry.concept_id, {}).get(
                    "name", entry.concept_id
                ),
                error_tag=entry.error_tag,
                first_seen=entry.first_seen,
                last_seen=entry.last_seen,
                next_review_at=entry.next_review_at,
                count=entry.count,
                status=entry.status,
                priority=bug_bank_priority(entry.count),
            )
            for entry in entries
        ],
        confidence_patterns=patterns,
    )


@app.get(
    "/api/v1/student/assessments",
    response_model=StudentAssessmentHistoryResponse,
)
def student_assessment_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> StudentAssessmentHistoryResponse:
    if current_user.role != "student":
        raise HTTPException(status_code=403, detail="Student role required.")
    concepts = {concept["id"]: concept for concept in load_concepts()}
    questions = {question["id"]: question for question in load_questions()}
    histories = (
        db.query(AssessmentHistory)
        .filter(AssessmentHistory.user_id == current_user.id)
        .order_by(AssessmentHistory.created_at.desc())
        .all()
    )
    assessments: list[StudentAssessmentHistoryItem] = []
    for history in histories:
        session = (
            db.query(AssessmentSession)
            .filter(
                AssessmentSession.id == history.assessment_id,
                AssessmentSession.user_id == current_user.id,
                AssessmentSession.status == "completed",
            )
            .first()
        )
        if session is None:
            continue
        attempts = (
            db.query(AssessmentAttempt)
            .filter(
                AssessmentAttempt.session_id == session.id,
                AssessmentAttempt.user_id == current_user.id,
            )
            .order_by(AssessmentAttempt.created_at.asc())
            .all()
        )
        uploads_by_attempt: dict[str, list[AssessmentWorkingUpload]] = {}
        if attempts:
            uploads = (
                db.query(AssessmentWorkingUpload)
                .filter(
                    AssessmentWorkingUpload.student_id == current_user.id,
                    AssessmentWorkingUpload.attempt_id.in_(
                        [attempt.id for attempt in attempts]
                    ),
                )
                .order_by(AssessmentWorkingUpload.created_at.asc())
                .all()
            )
            for upload in uploads:
                if upload.attempt_id:
                    uploads_by_attempt.setdefault(upload.attempt_id, []).append(upload)
        question_details = []
        for attempt in attempts:
            question = questions.get(attempt.question_id)
            if question is None:
                raise HTTPException(
                    status_code=500,
                    detail="A recorded assessment question is unavailable.",
                )
            question_details.append(
                StudentAssessmentQuestionDetail(
                    question_id=attempt.question_id,
                    prompt=attempt.question_prompt or question["prompt"],
                    submitted_answer=attempt.response,
                    working_text=attempt.working_text,
                    working_uploads=[
                        AssessmentWorkingUploadSummary(
                            id=upload.id,
                            filename=upload.filename,
                            content_type=upload.content_type,
                            confirmed_transcription=(
                                "\n".join(
                                    line["latex"]
                                    for line in json.loads(upload.confirmed_lines)
                                )
                                if upload.confirmed_lines
                                else None
                            ),
                            created_at=upload.created_at,
                        )
                        for upload in uploads_by_attempt.get(attempt.id, [])
                    ],
                    correct_answer=attempt.expected_answer or str(question["answer"]),
                    explanation=attempt.answer_explanation or question["explanation"],
                    correct=attempt.correct,
                    confidence=attempt.confidence_before,
                    error_category=attempt.error_category,
                    reflection_category=attempt.reflection_category,
                    partial_attempt=attempt.partial_attempt,
                    reflection_note=attempt.reflection_note,
                    difficulty=attempt.difficulty,
                    is_prerequisite=attempt.is_prerequisite,
                )
            )
        assessments.append(
            StudentAssessmentHistoryItem(
                assessment_id=history.assessment_id,
                concept_id=history.concept_id,
                concept_name=(
                    session.test_name
                    if session.test_name
                    else concepts.get(history.concept_id, {}).get(
                        "name", history.concept_id
                    )
                ),
                test_type=(
                    "revision"
                    if session.revision_of_id
                    else "bug_bank_practice"
                    if session.bug_bank_entry_id
                    else session.test_type
                ),
                test_name=session.test_name,
                attempted_at=session.completed_at or history.created_at,
                correct=history.correct,
                total=history.total,
                score_percent=history.score_percent,
                mastery_band=history.mastery_band,
                revision_of_id=session.revision_of_id,
                bug_bank_entry_id=session.bug_bank_entry_id,
                questions=question_details,
            )
        )
    return StudentAssessmentHistoryResponse(assessments=assessments)


@app.get(
    "/api/v1/student/assessments/{assessment_id}/working-uploads/{upload_id}/file"
)
def get_student_assessment_working_upload(
    assessment_id: str,
    upload_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Response:
    if current_user.role != "student":
        raise HTTPException(status_code=403, detail="Student role required.")
    upload = (
        db.query(AssessmentWorkingUpload)
        .filter(
            AssessmentWorkingUpload.id == upload_id,
            AssessmentWorkingUpload.assessment_id == assessment_id,
            AssessmentWorkingUpload.student_id == current_user.id,
            AssessmentWorkingUpload.attempt_id.is_not(None),
        )
        .first()
    )
    if upload is None:
        raise HTTPException(status_code=404, detail="Working upload not found.")
    return Response(
        content=upload.file_data,
        media_type=upload.content_type,
        headers={
            "Content-Disposition": (
                f"inline; filename*=UTF-8''{quote(upload.filename, safe='')}"
            ),
            "X-Content-Type-Options": "nosniff",
        },
    )


@app.post(
    "/api/v1/student/assessments/{assessment_id}/revise",
    response_model=AssessmentStartResponse,
)
def revise_student_assessment(
    assessment_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AssessmentStartResponse:
    if current_user.role != "student":
        raise HTTPException(status_code=403, detail="Student role required.")
    original = (
        db.query(AssessmentSession)
        .filter(
            AssessmentSession.id == assessment_id,
            AssessmentSession.user_id == current_user.id,
            AssessmentSession.status == "completed",
        )
        .first()
    )
    if original is None:
        raise HTTPException(status_code=404, detail="Completed assessment not found.")
    incorrect_attempts = (
        db.query(AssessmentAttempt)
        .filter(
            AssessmentAttempt.session_id == original.id,
            AssessmentAttempt.user_id == current_user.id,
            AssessmentAttempt.concept_id == original.concept_id,
            AssessmentAttempt.correct.is_(False),
            AssessmentAttempt.is_prerequisite.is_(False),
        )
        .order_by(AssessmentAttempt.created_at.asc())
        .all()
    )
    question_ids = list(dict.fromkeys(item.question_id for item in incorrect_attempts))
    if not question_ids:
        raise HTTPException(
            status_code=409,
            detail="This assessment has no incorrect target questions to revise.",
        )
    questions = {question["id"]: question for question in load_questions()}
    if any(question_id not in questions for question_id in question_ids):
        raise HTTPException(
            status_code=500,
            detail="A recorded assessment question is unavailable.",
        )

    revision_id = str(uuid4())
    revision = AssessmentSession(
        id=revision_id,
        user_id=current_user.id,
        concept_id=original.concept_id,
        revision_of_id=original.id,
        question_queue=json.dumps(
            [{"question_id": question_id, "depth": 0} for question_id in question_ids]
        ),
        asked_question_ids="[]",
        status="in_progress",
    )
    db.add(revision)
    db.commit()
    return AssessmentStartResponse(
        assessment_id=revision_id,
        question=AssessmentQuestion.model_validate(questions[question_ids[0]]),
        remaining=len(question_ids),
    )


@app.get(
    "/api/v1/student/bug-bank/{entry_id}",
    response_model=BugBankEntryDetails,
)
def student_bug_bank_entry(
    entry_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> BugBankEntryDetails:
    if current_user.role != "student":
        raise HTTPException(status_code=403, detail="Student role required.")
    entry = (
        db.query(BugBankEntry)
        .filter(
            BugBankEntry.id == entry_id,
            BugBankEntry.student_id == current_user.id,
        )
        .first()
    )
    if entry is None:
        raise HTTPException(status_code=404, detail="Bug Bank entry not found.")

    concepts = {concept["id"]: concept for concept in load_concepts()}
    questions = {question["id"]: question for question in load_questions()}
    occurrences = (
        db.query(BugBankOccurrence)
        .filter(
            BugBankOccurrence.entry_id == entry.id,
            BugBankOccurrence.student_id == current_user.id,
        )
        .order_by(BugBankOccurrence.created_at.desc())
        .all()
    )
    attempts = {
        attempt.id: attempt
        for attempt in db.query(AssessmentAttempt)
        .filter(
            AssessmentAttempt.user_id == current_user.id,
            AssessmentAttempt.id.in_([item.attempt_id for item in occurrences]),
        )
        .all()
    }
    if any(item.attempt_id not in attempts for item in occurrences):
        raise HTTPException(
            status_code=500,
            detail="An occurrence's assessment record is unavailable.",
        )
    if any(item.question_id not in questions for item in occurrences):
        raise HTTPException(
            status_code=500,
            detail="An occurrence's question content is unavailable.",
        )
    return BugBankEntryDetails(
        id=entry.id,
        concept_id=entry.concept_id,
        concept_name=concepts.get(entry.concept_id, {}).get(
            "name", entry.concept_id
        ),
        error_tag=entry.error_tag,
        first_seen=entry.first_seen,
        last_seen=entry.last_seen,
        next_review_at=entry.next_review_at,
        count=entry.count,
        status=entry.status,
        priority=bug_bank_priority(entry.count),
        occurrences=[
            BugBankOccurrenceItem(
                attempt_id=occurrence.attempt_id,
                assessment_id=attempts[occurrence.attempt_id].session_id,
                source=occurrence.source,
                concept_id=occurrence.concept_id,
                question_id=occurrence.question_id,
                question_prompt=occurrence.question_prompt,
                response=occurrence.response,
                expected_answer=(
                    attempts[occurrence.attempt_id].expected_answer
                    or questions[occurrence.question_id]["answer"]
                ),
                explanation=(
                    attempts[occurrence.attempt_id].answer_explanation
                    or questions[occurrence.question_id]["explanation"]
                ),
                working_text=attempts[occurrence.attempt_id].working_text,
                reflection_category=attempts[occurrence.attempt_id].reflection_category,
                reflection_note=attempts[occurrence.attempt_id].reflection_note,
                error_category=occurrence.error_category,
                priority_at_time=occurrence.priority_at_time,
                created_at=occurrence.created_at,
            )
            for occurrence in occurrences
        ],
    )


@app.post(
    "/api/v1/student/bug-bank/{entry_id}/practice",
    response_model=AssessmentStartResponse,
)
def start_bug_bank_practice(
    entry_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AssessmentStartResponse:
    if current_user.role != "student":
        raise HTTPException(status_code=403, detail="Student role required.")
    entry = (
        db.query(BugBankEntry)
        .filter(
            BugBankEntry.id == entry_id,
            BugBankEntry.student_id == current_user.id,
        )
        .first()
    )
    if entry is None:
        raise HTTPException(status_code=404, detail="Bug Bank entry not found.")
    if entry.error_tag == "unclassified_error":
        raise HTTPException(
            status_code=409,
            detail="This mistake needs review before targeted practice is available.",
        )
    questions = [
        question
        for question in load_questions()
        if question["concept_id"] == entry.concept_id
        and entry.error_tag in set(question.get("distractor_tags", {}).values())
        and question["difficulty"] in {"foundation", "application"}
        and verify_question_answer(question)
    ]
    if not questions:
        raise HTTPException(
            status_code=409,
            detail="No reviewed practice questions target this mistake yet.",
        )
    assessment_id = str(uuid4())
    queue = [{"question_id": question["id"], "depth": 0} for question in questions]
    session = AssessmentSession(
        id=assessment_id,
        user_id=current_user.id,
        concept_id=entry.concept_id,
        bug_bank_entry_id=entry.id,
        question_queue=json.dumps(queue),
        asked_question_ids="[]",
        status="in_progress",
    )
    db.add(session)
    db.commit()
    return AssessmentStartResponse(
        assessment_id=assessment_id,
        question=AssessmentQuestion.model_validate(questions[0]),
        remaining=len(queue),
    )


@app.get("/api/v1/student/revision-plan", response_model=RevisionPlanResponse)
def revision_plan(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RevisionPlanResponse:
    if current_user.role != "student":
        raise HTTPException(status_code=403, detail="Student role required.")
    entries = (
        db.query(BugBankEntry)
        .filter(
            BugBankEntry.student_id == current_user.id,
            BugBankEntry.status != "resolved",
        )
        .order_by(
            BugBankEntry.next_review_at.asc(),
            BugBankEntry.count.desc(),
        )
        .limit(10)
        .all()
    )
    question_by_concept: dict[str, list[dict]] = {}
    for question in load_questions():
        question_by_concept.setdefault(question["concept_id"], []).append(question)

    exercises: list[RevisionExercise] = []
    for entry in entries:
        candidates = [
            question
            for question in question_by_concept.get(entry.concept_id, [])
            if verify_question_answer(question)
            and question["difficulty"] in {"foundation", "application"}
            and entry.error_tag
            in set(question.get("distractor_tags", {}).values())
        ]
        for question in candidates[:2]:
            exercises.append(
                RevisionExercise(
                    id=question["id"],
                    entry_id=entry.id,
                    concept_id=entry.concept_id,
                    prompt=question["prompt"],
                    difficulty=question["difficulty"],
                    error_tag=entry.error_tag,
                    next_review_at=entry.next_review_at,
                )
            )
    return RevisionPlanResponse(
        entries=exercises,
        notice=(
            "Revision exercises target an error tag from the unresolved Bug Bank "
            "entry and have answer keys that passed supported automated checks."
        ),
    )


@app.get("/api/v1/teacher/dashboard", response_model=TeacherDashboard)
def teacher_dashboard(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TeacherDashboard:
    if current_user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher role required.")

    owned_classes = (
        db.query(ClassRoom.id)
        .filter(ClassRoom.teacher_id == current_user.id)
        .all()
    )
    class_ids = [class_row[0] for class_row in owned_classes]
    enrollments = (
        db.query(StudentClass.student_id)
        .filter(StudentClass.class_id.in_(class_ids))
        .all()
        if class_ids
        else []
    )
    student_ids = sorted({row[0] for row in enrollments})
    students = len(student_ids)
    histories = (
        db.query(AssessmentHistory)
        .filter(AssessmentHistory.user_id.in_(student_ids))
        .all()
        if student_ids
        else []
    )
    average_score = (
        round(sum(history.score_percent for history in histories) / len(histories))
        if histories
        else 0
    )
    concepts = {concept["id"]: concept for concept in load_concepts()}
    weak_concepts: list[str] = []
    for history in histories:
        target = concepts.get(history.concept_id)
        if history.score_percent < 75 and target:
            name = target["name"]
            if name not in weak_concepts:
                weak_concepts.append(name)

    return TeacherDashboard(
        demonstration=False,
        student_count=students,
        assessments_completed=len(histories),
        average_score=average_score,
        common_weak_concepts=weak_concepts,
    )


@app.post("/api/v1/teacher/classes", response_model=ClassResponse)
def create_class(
    request: CreateClassRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ClassResponse:
    if current_user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher role required.")
    name = request.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Class name is required.")
    classroom = ClassRoom(
        name=name,
        teacher_id=current_user.id,
        curriculum_profile_id=request.curriculum_profile_id,
        grade_or_level=request.grade_or_level,
    )
    db.add(classroom)
    db.commit()
    db.refresh(classroom)
    return ClassResponse(
        id=classroom.id,
        name=classroom.name,
        teacher_id=classroom.teacher_id,
        curriculum_profile_id=classroom.curriculum_profile_id,
        grade_or_level=classroom.grade_or_level,
    )


@app.get("/api/v1/teacher/classes", response_model=list[ClassResponse])
def list_classes(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[ClassResponse]:
    if current_user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher role required.")
    classrooms = (
        db.query(ClassRoom)
        .filter(ClassRoom.teacher_id == current_user.id)
        .order_by(ClassRoom.created_at.desc())
        .all()
    )
    return [
        ClassResponse(
            id=classroom.id,
            name=classroom.name,
            teacher_id=classroom.teacher_id,
            curriculum_profile_id=classroom.curriculum_profile_id,
            grade_or_level=classroom.grade_or_level,
        )
        for classroom in classrooms
    ]


@app.post("/api/v1/teacher/classes/{class_id}/students")
def enroll_student(
    class_id: str,
    request: EnrollStudentRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    if current_user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher role required.")
    classroom = db.query(ClassRoom).filter(ClassRoom.id == class_id).first()
    if classroom is None or classroom.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Class not found.")
    student = (
        db.query(User)
        .filter(User.email == request.student_email.strip().lower())
        .first()
    )
    if student is None or student.role != "student":
        raise HTTPException(status_code=404, detail="Student account not found.")
    existing = (
        db.query(StudentClass)
        .filter(
            StudentClass.class_id == class_id,
            StudentClass.student_id == student.id,
        )
        .first()
    )
    if existing:
        return {"enrolled": True, "student_id": student.id}
    db.add(StudentClass(class_id=class_id, student_id=student.id))
    db.commit()
    return {"enrolled": True, "student_id": student.id}


@app.post(
    "/api/v1/teacher/interventions",
    response_model=InterventionResponse,
)
def create_intervention(
    request: InterventionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InterventionResponse:
    if current_user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher role required.")
    classroom = (
        db.query(ClassRoom)
        .filter(
            ClassRoom.id == request.class_id,
            ClassRoom.teacher_id == current_user.id,
        )
        .first()
    )
    if classroom is None:
        raise HTTPException(status_code=404, detail="Class not found.")
    enrollment = (
        db.query(StudentClass)
        .filter(
            StudentClass.class_id == classroom.id,
            StudentClass.student_id == request.student_id,
        )
        .first()
    )
    if enrollment is None:
        raise HTTPException(status_code=404, detail="Student is not enrolled in this class.")
    student = db.query(User).filter(User.id == request.student_id).first()
    if student is None or student.role != "student":
        raise HTTPException(status_code=404, detail="Student not found.")
    if request.concept_id not in {concept["id"] for concept in load_concepts()}:
        raise HTTPException(status_code=404, detail="Concept not found.")
    recommendation = request.recommendation.strip()
    if not recommendation:
        raise HTTPException(status_code=422, detail="Recommendation is required.")
    intervention = TeacherIntervention(
        teacher_id=current_user.id,
        student_id=request.student_id,
        concept_id=request.concept_id,
        recommendation=recommendation,
    )
    db.add(intervention)
    db.commit()
    db.refresh(intervention)
    return InterventionResponse(
        id=intervention.id,
        student_id=intervention.student_id,
        concept_id=intervention.concept_id,
        recommendation=intervention.recommendation,
        status=intervention.status,
    )


@app.get("/api/v1/teacher/interventions")
def list_interventions(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[dict]:
    if current_user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher role required.")
    interventions = (
        db.query(TeacherIntervention)
        .filter(TeacherIntervention.teacher_id == current_user.id)
        .order_by(TeacherIntervention.created_at.desc())
        .all()
    )
    students = {
        user.id: user.name
        for user in db.query(User).filter(
            User.id.in_([item.student_id for item in interventions])
        ).all()
    } if interventions else {}
    concepts = {concept["id"]: concept["name"] for concept in load_concepts()}
    return [
        {
            "id": item.id,
            "student_id": item.student_id,
            "student_name": students.get(item.student_id, "Student"),
            "concept_id": item.concept_id,
            "concept_name": concepts.get(item.concept_id, item.concept_id),
            "recommendation": item.recommendation,
            "status": item.status,
            "created_at": item.created_at,
        }
        for item in interventions
    ]


@app.patch("/api/v1/teacher/interventions/{intervention_id}")
def update_intervention_status(
    intervention_id: str,
    request: InterventionStatusRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    if current_user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher role required.")
    intervention = (
        db.query(TeacherIntervention)
        .filter(
            TeacherIntervention.id == intervention_id,
            TeacherIntervention.teacher_id == current_user.id,
        )
        .first()
    )
    if intervention is None:
        raise HTTPException(status_code=404, detail="Intervention not found.")
    intervention.status = request.status
    db.commit()
    return {"id": intervention.id, "status": intervention.status}


@app.get("/api/v1/teacher/classes/{class_id}/progress")
def class_progress(
    class_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    if current_user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher role required.")
    classroom = db.query(ClassRoom).filter(ClassRoom.id == class_id).first()
    if classroom is None or classroom.teacher_id != current_user.id:
        raise HTTPException(status_code=404, detail="Class not found.")
    enrollments = db.query(StudentClass).filter(
        StudentClass.class_id == class_id
    ).all()
    student_ids = [item.student_id for item in enrollments]
    histories = (
        db.query(AssessmentHistory)
        .filter(AssessmentHistory.user_id.in_(student_ids))
        .all()
        if student_ids
        else []
    )
    average = (
        round(sum(item.score_percent for item in histories) / len(histories))
        if histories
        else 0
    )
    weak: list[str] = []
    concepts = {concept["id"]: concept for concept in load_concepts()}
    for item in histories:
        target = concepts.get(item.concept_id)
        if item.score_percent < 75 and target and target["name"] not in weak:
            weak.append(target["name"])
    topic_scores: dict[str, list[int]] = {}
    topic_students: dict[str, set[str]] = {}
    for history in histories:
        topic_scores.setdefault(history.concept_id, []).append(history.score_percent)
        if history.user_id:
            topic_students.setdefault(history.concept_id, set()).add(history.user_id)
    topic_mastery = [
        {
            "concept_id": topic_id,
            "topic_name": concepts.get(topic_id, {}).get("name", topic_id),
            "average_score": round(sum(scores) / len(scores)),
            "student_count": len(topic_students.get(topic_id, set())),
        }
        for topic_id, scores in topic_scores.items()
    ]
    topic_mastery.sort(key=lambda item: item["average_score"])
    students = (
        db.query(User)
        .filter(User.id.in_(student_ids), User.role == "student")
        .order_by(User.name)
        .all()
        if student_ids
        else []
    )
    attempts = (
        db.query(AssessmentAttempt)
        .filter(
            AssessmentAttempt.user_id.in_(student_ids),
            AssessmentAttempt.error_category.is_not(None),
        )
        .all()
        if student_ids
        else []
    )
    misconception_counts: dict[tuple[str, str], int] = {}
    for attempt in attempts:
        if attempt.error_category:
            key = (attempt.concept_id, attempt.error_category)
            misconception_counts[key] = misconception_counts.get(key, 0) + 1
    return {
        "class_id": class_id,
        "class_name": classroom.name,
        "student_count": len(student_ids),
        "assessment_count": len(histories),
        "average_score": average,
        "common_weak_concepts": weak,
        "topic_mastery": topic_mastery,
        "students": [
            {"id": student.id, "name": student.name, "email": student.email}
            for student in students
        ],
        "misconception_heatmap": [
            {
                "concept_id": topic_id,
                "topic_name": concepts.get(topic_id, {}).get("name", topic_id),
                "error_tag": error_tag,
                "count": count,
            }
            for (topic_id, error_tag), count in sorted(misconception_counts.items())
        ],
    }


@app.get("/api/v1/teacher/classes/{class_id}/students/{student_id}")
def teacher_student_detail(
    class_id: str,
    student_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    if current_user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher role required.")
    classroom = (
        db.query(ClassRoom)
        .filter(
            ClassRoom.id == class_id,
            ClassRoom.teacher_id == current_user.id,
        )
        .first()
    )
    if classroom is None:
        raise HTTPException(status_code=404, detail="Class not found.")
    enrollment = (
        db.query(StudentClass)
        .filter(
            StudentClass.class_id == class_id,
            StudentClass.student_id == student_id,
        )
        .first()
    )
    if enrollment is None:
        raise HTTPException(status_code=404, detail="Student is not enrolled in this class.")
    student = db.query(User).filter(User.id == student_id).first()
    if student is None:
        raise HTTPException(status_code=404, detail="Student not found.")
    histories = (
        db.query(AssessmentHistory)
        .filter(AssessmentHistory.user_id == student_id)
        .order_by(AssessmentHistory.created_at.desc())
        .all()
    )
    bugs = (
        db.query(BugBankEntry)
        .filter(BugBankEntry.student_id == student_id)
        .order_by(BugBankEntry.last_seen.desc())
        .all()
    )
    interventions = (
        db.query(TeacherIntervention)
        .filter(
            TeacherIntervention.teacher_id == current_user.id,
            TeacherIntervention.student_id == student_id,
        )
        .order_by(TeacherIntervention.created_at.desc())
        .all()
    )
    concepts = {concept["id"]: concept["name"] for concept in load_concepts()}
    return {
        "student": {"id": student.id, "name": student.name, "email": student.email},
        "recent_assessments": [
            {
                "assessment_id": item.assessment_id,
                "concept_id": item.concept_id,
                "concept_name": concepts.get(item.concept_id, item.concept_id),
                "score_percent": item.score_percent,
                "mastery_band": item.mastery_band,
            }
            for item in histories[:10]
        ],
        "bug_bank": [
            {
                "concept_id": item.concept_id,
                "concept_name": concepts.get(item.concept_id, item.concept_id),
                "error_tag": item.error_tag,
                "count": item.count,
                "status": item.status,
            }
            for item in bugs
        ],
        "interventions": [
            {
                "id": item.id,
                "concept_name": concepts.get(item.concept_id, item.concept_id),
                "recommendation": item.recommendation,
                "status": item.status,
            }
            for item in interventions
        ],
    }


@app.get(
    "/api/v1/teacher/classes/{class_id}/remedial-worksheet",
    response_model=RemedialWorksheetResponse,
)
def remedial_worksheet(
    class_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> RemedialWorksheetResponse:
    if current_user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher role required.")
    classroom = (
        db.query(ClassRoom)
        .filter(
            ClassRoom.id == class_id,
            ClassRoom.teacher_id == current_user.id,
        )
        .first()
    )
    if classroom is None:
        raise HTTPException(status_code=404, detail="Class not found.")
    enrollments = (
        db.query(StudentClass)
        .filter(StudentClass.class_id == classroom.id)
        .all()
    )
    student_ids = [enrollment.student_id for enrollment in enrollments]
    histories = (
        db.query(AssessmentHistory)
        .filter(AssessmentHistory.user_id.in_(student_ids))
        .all()
        if student_ids
        else []
    )
    if not histories:
        raise HTTPException(
            status_code=409,
            detail="No class assessment evidence exists to target a remedial worksheet.",
        )
    topic_scores: dict[str, list[int]] = {}
    for history in histories:
        topic_scores.setdefault(history.concept_id, []).append(history.score_percent)
    concept_id = min(
        topic_scores,
        key=lambda topic: sum(topic_scores[topic]) / len(topic_scores[topic]),
    )
    questions = [
        question
        for question in load_questions()
        if question["concept_id"] == concept_id
        and verify_question_answer(question)
    ][:8]
    if not questions:
        raise HTTPException(
            status_code=409,
            detail="No independently verifiable worksheet questions are available for this topic.",
        )
    return RemedialWorksheetResponse(
        class_id=class_id,
        concept_id=concept_id,
        questions=[
            WorksheetQuestion.model_validate(question)
            for question in questions
        ],
        answers_verified=all(verify_question_answer(question) for question in questions),
        notice=(
            "Questions target the class's lowest recorded topic average. Answer keys "
            "were checked against the supported symbolic or arithmetic rules."
        ),
    )
