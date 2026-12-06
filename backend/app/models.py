from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20), default="student", index=True)
    curriculum_profile_id: Mapped[str] = mapped_column(
        String(100),
        default="in-ncert-cbse",
    )
    educational_level: Mapped[str] = mapped_column(String(50), default="middle")
    selected_class: Mapped[int | None] = mapped_column(Integer, nullable=True)
    current_concept_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )


class AssessmentHistory(Base):
    __tablename__ = "assessment_history"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    user_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    concept_id: Mapped[str] = mapped_column(String(100), index=True)
    assessment_id: Mapped[str] = mapped_column(String(36), unique=True)
    correct: Mapped[int] = mapped_column(Integer)
    total: Mapped[int] = mapped_column(Integer)
    score_percent: Mapped[int] = mapped_column(Integer)
    mastery_band: Mapped[str] = mapped_column(String(30))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )


class AssessmentSession(Base):
    __tablename__ = "assessment_sessions"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    user_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    owner_token_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    concept_id: Mapped[str] = mapped_column(String(100), index=True)
    test_type: Mapped[str] = mapped_column(String(30), default="adaptive", index=True)
    test_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    chapter_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    subtopic_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    revision_of_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    bug_bank_entry_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    question_queue: Mapped[str] = mapped_column(Text)
    asked_question_ids: Mapped[str] = mapped_column(Text, default="[]")
    status: Mapped[str] = mapped_column(String(20), default="in_progress", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )


class AssessmentAttempt(Base):
    __tablename__ = "assessment_attempts"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    session_id: Mapped[str] = mapped_column(String(36), index=True)
    user_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    question_id: Mapped[str] = mapped_column(String(100), index=True)
    question_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    expected_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    answer_explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    concept_id: Mapped[str] = mapped_column(String(100), index=True)
    response: Mapped[str] = mapped_column(Text)
    working_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    correct: Mapped[bool] = mapped_column(Boolean)
    time_taken_ms: Mapped[int] = mapped_column(Integer, default=0)
    confidence_before: Mapped[int | None] = mapped_column(Integer, nullable=True)
    error_category: Mapped[str | None] = mapped_column(String(100), nullable=True)
    reflection_category: Mapped[str | None] = mapped_column(String(60), nullable=True)
    partial_attempt: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    reflection_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    difficulty: Mapped[str] = mapped_column(String(30))
    is_prerequisite: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )


class AssessmentWorkingUpload(Base):
    __tablename__ = "assessment_working_uploads"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    student_id: Mapped[str] = mapped_column(String(36), index=True)
    assessment_id: Mapped[str] = mapped_column(String(36), index=True)
    question_id: Mapped[str] = mapped_column(String(100), index=True)
    attempt_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    filename: Mapped[str] = mapped_column(String(255))
    content_type: Mapped[str] = mapped_column(String(100))
    file_data: Mapped[bytes] = mapped_column(LargeBinary)
    ocr_lines: Mapped[str] = mapped_column(Text)
    confirmed_lines: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class MisconceptionPrediction(Base):
    __tablename__ = "misconception_predictions"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    student_id: Mapped[str] = mapped_column(String(36), index=True)
    question_id: Mapped[str] = mapped_column(String(100), index=True)
    response: Mapped[str] = mapped_column(Text)
    predicted_category: Mapped[str] = mapped_column(String(100))
    confidence: Mapped[float] = mapped_column(Float)
    uncertainty_status: Mapped[str] = mapped_column(String(40))
    model_status: Mapped[str | None] = mapped_column(String(40), nullable=True)
    evidence_count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class BugBankEntry(Base):
    __tablename__ = "bug_bank_entries"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    student_id: Mapped[str] = mapped_column(String(36), index=True)
    concept_id: Mapped[str] = mapped_column(String(100), index=True)
    error_tag: Mapped[str] = mapped_column(String(100), index=True)
    first_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    next_review_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    count: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(20), default="persisting")
    correct_streak: Mapped[int] = mapped_column(Integer, default=0)


class BugBankOccurrence(Base):
    __tablename__ = "bug_bank_occurrences"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    entry_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("bug_bank_entries.id", ondelete="CASCADE"),
        index=True,
    )
    attempt_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("assessment_attempts.id", ondelete="CASCADE"),
        unique=True,
    )
    student_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
    )
    source: Mapped[str] = mapped_column(String(40), default="adaptive_assessment")
    concept_id: Mapped[str] = mapped_column(String(100), index=True)
    question_id: Mapped[str] = mapped_column(String(100), index=True)
    question_prompt: Mapped[str] = mapped_column(Text)
    response: Mapped[str] = mapped_column(Text)
    error_category: Mapped[str] = mapped_column(String(100))
    priority_at_time: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )


class ClassRoom(Base):
    __tablename__ = "classes"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    name: Mapped[str] = mapped_column(String(120), index=True)
    teacher_id: Mapped[str] = mapped_column(String(36), index=True)
    curriculum_profile_id: Mapped[str] = mapped_column(
        String(100),
        default="in-ncert-cbse",
    )
    grade_or_level: Mapped[str] = mapped_column(String(50), default="middle")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )


class StudentClass(Base):
    __tablename__ = "student_classes"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    class_id: Mapped[str] = mapped_column(String(36), index=True)
    student_id: Mapped[str] = mapped_column(String(36), index=True)


class MasteryRecord(Base):
    __tablename__ = "mastery_records"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    student_id: Mapped[str] = mapped_column(String(36), index=True)
    concept_id: Mapped[str] = mapped_column(String(100), index=True)
    foundation_score: Mapped[int] = mapped_column(Integer, default=0)
    application_score: Mapped[int] = mapped_column(Integer, default=0)
    advanced_score: Mapped[int] = mapped_column(Integer, default=0)
    evidence_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )


class TeacherIntervention(Base):
    __tablename__ = "teacher_interventions"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    teacher_id: Mapped[str] = mapped_column(String(36), index=True)
    student_id: Mapped[str] = mapped_column(String(36), index=True)
    concept_id: Mapped[str] = mapped_column(String(100), index=True)
    recommendation: Mapped[str] = mapped_column(String(500))
    status: Mapped[str] = mapped_column(String(20), default="open", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )


class TutorSession(Base):
    __tablename__ = "tutor_sessions"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    student_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    topic: Mapped[str] = mapped_column(String(100), index=True)
    history: Mapped[str] = mapped_column(Text, default="[]")
    unresolved_misconception: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )
    struggle_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
    )


class SolutionAnalysis(Base):
    __tablename__ = "solution_analyses"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    student_id: Mapped[str] = mapped_column(String(36), index=True)
    topic: Mapped[str] = mapped_column(String(100), index=True)
    first_invalid_line_id: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(String(30), default="unverifiable")
    hypotheses: Mapped[str] = mapped_column(Text, default="[]")
    challenged: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )


class VideoRecommendationCache(Base):
    __tablename__ = "video_recommendation_cache"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )
    search_key: Mapped[str] = mapped_column(String(500), index=True)
    video_id: Mapped[str] = mapped_column(String(100))
    title: Mapped[str] = mapped_column(String(300))
    channel_name: Mapped[str] = mapped_column(String(200))
    embed_url: Mapped[str] = mapped_column(String(300))
    source_url: Mapped[str] = mapped_column(String(300))
    compatibility_score: Mapped[int] = mapped_column(Integer)
    review_status: Mapped[str] = mapped_column(String(20), default="unverified")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
    )
