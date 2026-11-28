import json
import io
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

import joblib
import pandas as pd
import httpx
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .auth import (
    create_access_token,
    get_current_user,
    get_optional_user,
    hash_password,
    verify_password,
)
from .database import Base, engine, get_db
from .models import (
    AssessmentHistory,
    ClassRoom,
    MasteryRecord,
    StudentClass,
    TeacherIntervention,
    User,
    VideoRecommendationCache,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
configured_tesseract = os.getenv("TESSERACT_CMD")
if configured_tesseract:
    pytesseract.pytesseract.tesseract_cmd = configured_tesseract
CURRICULUM_PROFILES_PATH = WORKSPACE_ROOT / "curriculum" / "profiles.json"
CONCEPTS_PATH = WORKSPACE_ROOT / "curriculum" / "concepts" / "fractions.json"
QUESTIONS_PATH = WORKSPACE_ROOT / "curriculum" / "concepts" / "questions.json"
MODEL_PATH = WORKSPACE_ROOT / "ml" / "artifacts" / "misconception_classifier.joblib"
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


class AssessmentQuestion(BaseModel):
    id: str
    concept_id: str
    difficulty: str
    prompt: str
    options: list[str]
    visual: str | None = None


class AssessmentStartResponse(BaseModel):
    assessment_id: str
    question: AssessmentQuestion
    remaining: int


class AssessmentAnswerRequest(BaseModel):
    assessment_id: str
    question_id: str
    response: str
    time_taken_seconds: int = 0


class AssessmentAnswerResponse(BaseModel):
    correct: bool
    explanation: str
    question: AssessmentQuestion | None
    remaining: int
    complete: bool


class AssessmentResult(BaseModel):
    assessment_id: str
    concept_id: str
    correct: int
    total: int
    score_percent: int
    mastery_band: Literal["needs_foundation", "developing", "secure"]
    prerequisites_to_review: list[Concept]


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str
    role: Literal["student", "teacher"] = "student"
    curriculum_profile_id: str = "in-ncert-cbse"
    educational_level: str = "middle"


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


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: AuthUser


class StudentDashboard(BaseModel):
    user: AuthUser
    assessments_completed: int
    average_score: int
    recent_assessments: list[AssessmentResult]
    weak_concepts: list[str]


class MisconceptionPredictionRequest(BaseModel):
    educational_level: str
    curriculum_profile: str
    topic: str
    question_id: str
    expected_answer: str
    student_response: str
    evidence_quality: Literal["low", "medium", "high"] = "low"


class MisconceptionPredictionResponse(BaseModel):
    predicted_category: str
    confidence: float
    uncertainty_status: Literal["low_uncertainty", "uncertain", "insufficient_evidence"]
    relevant_evidence: list[str]
    suggested_next_diagnostic_step: str


class TutorRequest(BaseModel):
    message: str
    educational_level: str = "middle"
    curriculum_profile: str = "in-ncert-cbse"
    topic: str = "adding-unlike-fractions"
    student_response: str | None = None


class TutorResponse(BaseModel):
    answer: str
    source: Literal["groq", "reviewed_fallback"]
    uncertainty_notice: str
    suggested_practice: list[str]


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
    student_id: str
    concept_id: str
    recommendation: str


class InterventionResponse(BaseModel):
    id: str
    student_id: str
    concept_id: str
    recommendation: str
    status: str


class OCRCheckResponse(BaseModel):
    extracted_text: str
    normalized_text: str
    expected_answer: str
    matches_expected: bool
    confidence_percent: int
    uncertainty_status: Literal["low_uncertainty", "uncertain", "insufficient_evidence"]
    feedback: str


ASSESSMENTS: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="MathMitra API",
    description="API foundation for the MathMitra learning platform.",
    version="0.2.0",
    lifespan=lifespan,
)


Base.metadata.create_all(bind=engine)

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
    ASSESSMENTS.clear()
    return {"reset": True, "demonstration": True}


def auth_user_schema(user: User) -> AuthUser:
    return AuthUser(
        id=user.id,
        name=user.name,
        email=user.email,
        role=user.role,
        curriculum_profile_id=user.curriculum_profile_id,
        educational_level=user.educational_level,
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


def reviewed_fraction_fallback(topic: str, student_response: str | None) -> str:
    if topic == "adding-unlike-fractions":
        if student_response:
            return (
                "Let us check your response step by step. First find a common denominator. "
                "For 1/4 + 1/2, rewrite 1/2 as 2/4. Then add the numerators: "
                "1/4 + 2/4 = 3/4. Do not add the denominators. "
                f"The submitted response {student_response} may indicate denominator or operation confusion."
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
    return (
        "Start by identifying the given quantity, what operation the question asks for, "
        "and an equivalent form that is easier to work with. Avoid using a formula "
        "until you can explain why it applies."
    )


@app.post("/api/v1/tutor/explain", response_model=TutorResponse)
def tutor_explain(
    request: TutorRequest,
    current_user: User | None = Depends(get_optional_user),
) -> TutorResponse:
    fallback = reviewed_fraction_fallback(request.topic, request.student_response)
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return TutorResponse(
            answer=fallback,
            source="reviewed_fallback",
            uncertainty_notice=(
                "This is a reviewed fallback explanation. Groq is not configured."
            ),
            suggested_practice=[
                "Explain why 1/2 can be written as 2/4.",
                "Find 1/3 + 1/6.",
                "Check whether 3/6 can be simplified.",
            ],
        )

    try:
        from groq import Groq

        age_context = (
            "Use clear, encouraging age-appropriate language."
            if request.educational_level in ("primary", "middle")
            else "Use clear and appropriately rigorous language."
        )
        user_context = (
            f"Curriculum profile: {request.curriculum_profile}. "
            f"Educational level: {request.educational_level}. "
            f"Current topic: {request.topic}. "
        )
        if current_user:
            user_context += f"Learner level: {current_user.educational_level}. "
        if request.student_response:
            user_context += f"The learner submitted: {request.student_response}. "

        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            temperature=0.2,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are MathMitra, a mathematics learning tutor. Teach conceptual "
                        "reasoning, show steps, and encourage the learner to verify work. "
                        f"{age_context} Do not treat a single wrong answer as proof of a "
                        "misconception. Keep personal data out of the answer."
                    ),
                },
                {
                    "role": "user",
                    "content": f"{user_context}\nLearner question: {request.message}",
                },
            ],
        )
        answer = completion.choices[0].message.content
        if not answer:
            raise RuntimeError("Groq returned no explanation.")
        return TutorResponse(
            answer=answer.strip(),
            source="groq",
            uncertainty_notice=(
                "AI-generated explanation: verify important calculations and use "
                "the reviewed fallback if anything appears inconsistent."
            ),
            suggested_practice=[
                "Try one parallel example with a different denominator.",
                "Rewrite the result in simplest form.",
                "Explain each step in words.",
            ],
        )
    except Exception:
        return TutorResponse(
            answer=fallback,
            source="reviewed_fallback",
            uncertainty_notice=(
                "Groq was unavailable or returned an invalid response. This is a "
                "reviewed fallback explanation."
            ),
            suggested_practice=[
                "Explain why 1/2 can be written as 2/4.",
                "Find 1/3 + 1/6.",
                "Check whether 3/6 can be simplified.",
            ],
        )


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
) -> dict:
    concepts = {concept["id"]: concept for concept in load_concepts()}
    if concept_id not in concepts:
        raise HTTPException(status_code=404, detail="Unknown concept.")
    target = concepts[concept_id]
    steps = [
        {
            "concept_id": prerequisite_id,
            "concept": concepts[prerequisite_id]["name"],
            "action": "review",
        }
        for prerequisite_id in target["prerequisites"]
        if prerequisite_id in concepts
    ]
    steps.append(
        {
            "concept_id": target["id"],
            "concept": target["name"],
            "action": "learn_and_practice",
        }
    )
    return {
        "learner_level": (
            current_user.educational_level if current_user else "middle"
        ),
        "steps": steps,
        "notice": (
            "This recommendation is prerequisite-aware, not a claim of confirmed "
            "student mastery."
        ),
    }


@app.post(
    "/api/v1/diagnostics/predict",
    response_model=MisconceptionPredictionResponse,
)
def predict_misconception(
    request: MisconceptionPredictionRequest,
) -> MisconceptionPredictionResponse:
    if request.student_response.strip() == request.expected_answer.strip():
        raise HTTPException(
            status_code=422,
            detail="A correct answer does not need misconception classification.",
        )
    if request.evidence_quality == "low":
        return MisconceptionPredictionResponse(
            predicted_category="insufficient evidence",
            confidence=0.0,
            uncertainty_status="insufficient_evidence",
            relevant_evidence=[
                "Only one incorrect response was observed.",
                "The prototype classifier requires repeated or prerequisite evidence.",
            ],
            suggested_next_diagnostic_step=(
                "Ask one prerequisite question and compare the response pattern."
            ),
        )
    if not MODEL_PATH.exists():
        return MisconceptionPredictionResponse(
            predicted_category="insufficient evidence",
            confidence=0.0,
            uncertainty_status="insufficient_evidence",
            relevant_evidence=[
                "The misconception classifier artifact is not available.",
                "No classification should be inferred from this response alone.",
            ],
            suggested_next_diagnostic_step=(
                "Use a prerequisite review and verify understanding with more attempts."
            ),
        )

    try:
        artifact = joblib.load(MODEL_PATH)
        pipeline = artifact["pipeline"]
        features = pd.DataFrame(
            [
                {
                    "educational_level": request.educational_level,
                    "curriculum_profile": request.curriculum_profile,
                    "topic": request.topic,
                    "question_id": request.question_id,
                    "expected_answer": request.expected_answer,
                    "student_response": request.student_response,
                }
            ]
        )
        probabilities = pipeline.predict_proba(features)[0]
        index = probabilities.argmax()
        confidence = float(probabilities[index])
        category = str(pipeline.classes_[index])
    except (OSError, KeyError, ValueError):
        return MisconceptionPredictionResponse(
            predicted_category="insufficient evidence",
            confidence=0.0,
            uncertainty_status="insufficient_evidence",
            relevant_evidence=["The trained classifier could not process this request."],
            suggested_next_diagnostic_step=(
                "Retry with a reviewed question and collect another attempt."
            ),
        )

    uncertain = confidence < 0.45
    return MisconceptionPredictionResponse(
        predicted_category="insufficient evidence" if uncertain else category,
        confidence=confidence,
        uncertainty_status="uncertain" if uncertain else "low_uncertainty",
        relevant_evidence=[
            f"The incorrect response was {request.student_response}.",
            f"The expected response was {request.expected_answer}.",
            f"Classifier evidence quality was marked {request.evidence_quality}.",
        ],
        suggested_next_diagnostic_step=(
            "Ask a closely related prerequisite question before treating this as a confirmed misconception."
            if uncertain
            else "Compare this prediction with at least one additional attempt and then recommend a targeted review."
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


def normalize_ocr_math(text: str) -> str:
    normalized = text.strip().lower()
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00d7": "*",
        "\u00f7": "/",
        "\u221a": "sqrt",
        "\u00bd": "1/2",
        "\u00bc": "1/4",
        "\u00be": "3/4",
    }
    for old, new in replacements.items():
        normalized = normalized.replace(old, new)
    normalized = re.sub(r"(?i)\b(answer|result)\b", "", normalized)
    normalized = re.sub(r"\s+", "", normalized)
    normalized = normalized.replace("–", "-").replace("—", "-")
    return normalized


def extract_final_answer(normalized_text: str) -> str:
    if "=" in normalized_text:
        return normalize_ocr_math(normalized_text.rsplit("=", 1)[-1])
    lines = normalized_text.splitlines()
    return normalize_ocr_math(lines[-1]) if lines else normalized_text


@app.post("/api/v1/ocr/check", response_model=OCRCheckResponse)
async def check_uploaded_solution(
    file: UploadFile = File(...),
    question_id: str = Form(...),
) -> OCRCheckResponse:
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

    questions = {question["id"]: question for question in load_questions()}
    question = questions.get(question_id)
    if question is None:
        raise HTTPException(status_code=404, detail="Unknown assessment question.")
    expected_answer = str(question["answer"])

    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            source.load()
            if source.width * source.height > 60_000_000:
                raise HTTPException(
                    status_code=413,
                    detail="The uploaded image resolution is too large.",
                )
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((2400, 2400))
            image = ImageOps.autocontrast(ImageOps.grayscale(image))
            image = image.filter(ImageFilter.MedianFilter(size=3))
            image = ImageEnhance.Contrast(image).enhance(2.0)
    except HTTPException:
        raise
    except (OSError, ValueError):
        raise HTTPException(
            status_code=422,
            detail="The uploaded file is not a readable image.",
        )

    try:
        extracted_text = pytesseract.image_to_string(
            image,
            config="--psm 6",
            lang="eng",
        ).strip()
        data = pytesseract.image_to_data(
            image,
            config="--psm 6",
            lang="eng",
            output_type=pytesseract.Output.DICT,
        )
        confidences = [
            float(confidence)
            for confidence in data.get("conf", [])
            if str(confidence).replace(".", "", 1).isdigit()
            and float(confidence) >= 0
        ]
        confidence_percent = (
            round(sum(confidences) / len(confidences))
            if confidences
            else 0
        )
    except (pytesseract.TesseractNotFoundError, OSError):
        return OCRCheckResponse(
            extracted_text="",
            normalized_text="",
            expected_answer=expected_answer,
            matches_expected=False,
            confidence_percent=0,
            uncertainty_status="insufficient_evidence",
            feedback=(
                "OCR is unavailable because the Tesseract engine could not run. "
                "Please enter the answer manually."
            ),
        )

    normalized_full = normalize_ocr_math(extracted_text)
    candidate = extract_final_answer(extracted_text)
    normalized_expected = normalize_ocr_math(expected_answer)
    matches = bool(
        candidate == normalized_expected
        or normalized_full == normalized_expected
        or (
            len(normalized_expected) <= 12
            and re.search(
                rf"(^|[^a-z0-9]){re.escape(normalized_expected)}([^a-z0-9]|$)",
                normalized_full,
            )
        )
    )

    if not extracted_text:
        uncertainty_status: Literal[
            "low_uncertainty",
            "uncertain",
            "insufficient_evidence",
        ] = "insufficient_evidence"
        feedback = "No readable mathematical text was detected."
    elif confidence_percent < 55:
        uncertainty_status = "uncertain"
        feedback = "The image was OCR-readable but the confidence is low."
    elif matches:
        uncertainty_status = "low_uncertainty"
        feedback = "The uploaded solution appears to contain the expected result."
    else:
        uncertainty_status = "uncertain"
        feedback = (
            "The uploaded text does not clearly match the expected result. "
            "Review the student's steps rather than assuming the whole solution is wrong."
        )

    return OCRCheckResponse(
        extracted_text=extracted_text,
        normalized_text=candidate or normalized_full,
        expected_answer=expected_answer,
        matches_expected=matches,
        confidence_percent=confidence_percent,
        uncertainty_status=uncertainty_status,
        feedback=feedback,
    )


@app.get("/api/v1/curriculum/concepts", response_model=ConceptsResponse)
def curriculum_concepts() -> ConceptsResponse:
    try:
        return ConceptsResponse.model_validate({"concepts": load_concepts()})
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Mathematical concept data is unavailable or invalid.",
        ) from exc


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
    ASSESSMENTS[assessment_id] = {
        "concept_id": request.concept_id,
        "user_id": current_user.id if current_user else None,
        "queue": [question["id"] for question in questions],
        "asked": [],
        "correct": 0,
        "total": 0,
    }
    state = ASSESSMENTS[assessment_id]
    question = next(
        item for item in load_questions() if item["id"] == state["queue"][0]
    )
    return AssessmentStartResponse(
        assessment_id=assessment_id,
        question=AssessmentQuestion.model_validate(question),
        remaining=len(state["queue"]),
    )


@app.post("/api/v1/assessments/answer", response_model=AssessmentAnswerResponse)
def answer_assessment(request: AssessmentAnswerRequest) -> AssessmentAnswerResponse:
    state = ASSESSMENTS.get(request.assessment_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Assessment not found.")

    questions = {question["id"]: question for question in load_questions()}
    question = questions.get(request.question_id)
    if question is None or not state["queue"]:
        raise HTTPException(status_code=400, detail="Invalid assessment question.")

    if state["queue"][0] != request.question_id:
        raise HTTPException(status_code=400, detail="Question is not active.")

    normalised_response = request.response.strip().lower()
    normalised_answer = str(question["answer"]).strip().lower()
    correct = normalised_response == normalised_answer
    state["asked"].append(request.question_id)
    state["total"] += 1
    if correct:
        state["correct"] += 1
    else:
        concept = next(
            item
            for item in load_concepts()
            if item["id"] == state["concept_id"]
        )
        for prerequisite_id in concept["prerequisites"]:
            prerequisite_questions = [
                item
                for item in load_questions()
                if item["concept_id"] == prerequisite_id
                and item["id"] not in state["asked"]
            ]
            if prerequisite_questions:
                state["queue"].append(prerequisite_questions[0]["id"])

    state["queue"].pop(0)
    complete = not state["queue"]
    next_question = None
    if not complete:
        next_question = AssessmentQuestion.model_validate(
            questions[state["queue"][0]]
        )

    return AssessmentAnswerResponse(
        correct=correct,
        explanation=question["explanation"],
        question=next_question,
        remaining=len(state["queue"]),
        complete=complete,
    )


@app.get("/api/v1/assessments/results/{assessment_id}", response_model=AssessmentResult)
def assessment_results(
    assessment_id: str,
    db: Session = Depends(get_db),
) -> AssessmentResult:
    state = ASSESSMENTS.get(assessment_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Assessment not found.")
    if state["total"] == 0:
        raise HTTPException(status_code=409, detail="Assessment has no recorded answers.")

    concepts = {concept["id"]: concept for concept in load_concepts()}
    target = concepts[state["concept_id"]]
    score_percent = round(100 * state["correct"] / state["total"])
    if score_percent >= 75:
        mastery_band = "secure"
    elif score_percent >= 40:
        mastery_band = "developing"
    else:
        mastery_band = "needs_foundation"

    prerequisites = [
        Concept.model_validate(concepts[prerequisite_id])
        for prerequisite_id in target["prerequisites"]
        if prerequisite_id in concepts
    ]

    result = AssessmentResult(
        assessment_id=assessment_id,
        concept_id=state["concept_id"],
        correct=state["correct"],
        total=state["total"],
        score_percent=score_percent,
        mastery_band=mastery_band,
        prerequisites_to_review=prerequisites,
    )

    if not db.query(AssessmentHistory).filter(
        AssessmentHistory.assessment_id == assessment_id
    ).first():
        db.add(
            AssessmentHistory(
                user_id=state["user_id"],
                concept_id=state["concept_id"],
                assessment_id=assessment_id,
                correct=state["correct"],
                total=state["total"],
                score_percent=score_percent,
                mastery_band=mastery_band,
            )
        )
        db.commit()
        if state["user_id"]:
            mastery = (
                db.query(MasteryRecord)
                .filter(
                    MasteryRecord.student_id == state["user_id"],
                    MasteryRecord.concept_id == state["concept_id"],
                )
                .first()
            )
            if mastery is None:
                mastery = MasteryRecord(
                    student_id=state["user_id"],
                    concept_id=state["concept_id"],
                    foundation_score=0,
                    application_score=0,
                    advanced_score=0,
                    evidence_count=0,
                )
                db.add(mastery)
            mastery.evidence_count = (mastery.evidence_count or 0) + 1
            mastery.foundation_score = max(
                mastery.foundation_score or 0,
                score_percent,
            )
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
    )


@app.get("/api/v1/teacher/dashboard", response_model=TeacherDashboard)
def teacher_dashboard(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TeacherDashboard:
    if current_user.role != "teacher":
        raise HTTPException(status_code=403, detail="Teacher role required.")

    students = db.query(User).filter(User.role == "student").count()
    histories = db.query(AssessmentHistory).all()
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
    return {
        "class_id": class_id,
        "class_name": classroom.name,
        "student_count": len(student_ids),
        "assessment_count": len(histories),
        "average_score": average,
        "common_weak_concepts": weak,
    }
