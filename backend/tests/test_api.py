from fastapi.testclient import TestClient
import httpx
import io
import json
from uuid import uuid4
import cv2
import fitz
import numpy as np
from sqlalchemy import create_engine, inspect, text
import pytest

from backend.app.database import SessionLocal
from backend.app.models import (
    AssessmentAttempt,
    AssessmentHistory,
    AssessmentSession,
    AssessmentWorkingUpload,
    BugBankEntry,
    BugBankOccurrence,
    MisconceptionPrediction,
    SolutionAnalysis,
    TutorSession,
)
import backend.app.main as main_module
from backend.app.main import app, load_questions, verify_question_answer


client = TestClient(app)


def test_initialize_database_migrates_existing_prediction_table(monkeypatch, tmp_path) -> None:
    legacy_engine = create_engine(f"sqlite:///{tmp_path / 'legacy.db'}")
    with legacy_engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE misconception_predictions ("
                "id VARCHAR(36) PRIMARY KEY, "
                "student_id VARCHAR(36) NOT NULL, "
                "question_id VARCHAR(100) NOT NULL, "
                "response TEXT NOT NULL, "
                "predicted_category VARCHAR(100) NOT NULL, "
                "confidence FLOAT NOT NULL, "
                "uncertainty_status VARCHAR(40) NOT NULL, "
                "evidence_count INTEGER NOT NULL, "
                "created_at DATETIME NOT NULL)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO misconception_predictions "
                "(id, student_id, question_id, response, predicted_category, "
                "confidence, uncertainty_status, evidence_count, created_at) "
                "VALUES ('legacy-id', 'student-id', 'q1', 'answer', 'unknown', "
                "0, 'insufficient_evidence', 1, CURRENT_TIMESTAMP)"
            )
        )

    monkeypatch.setattr(main_module, "engine", legacy_engine)
    main_module.initialize_database()

    columns = {
        column["name"]: column
        for column in inspect(legacy_engine).get_columns("misconception_predictions")
    }
    assert columns["model_status"]["nullable"] is True
    with legacy_engine.connect() as connection:
        row = connection.execute(
            text(
                "SELECT id, model_status FROM misconception_predictions "
                "WHERE id = 'legacy-id'"
            )
        ).one()
    assert row == ("legacy-id", None)
    legacy_engine.dispose()


def create_auth_headers(email: str, role: str = "student") -> dict[str, str]:
    registration = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Test Account",
            "email": email,
            "password": "safe-demo-password",
            "role": role,
        },
    )
    if registration.status_code == 409:
        registration = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": "safe-demo-password"},
        )
    assert registration.status_code == 200
    return {"Authorization": f"Bearer {registration.json()['access_token']}"}


def test_health_endpoint_reports_service_status() -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "mathmitra-api"}


def test_curriculum_profiles_distinguish_prototype_from_planned() -> None:
    response = client.get("/api/v1/curriculum/profiles")

    assert response.status_code == 200
    profiles = response.json()["profiles"]
    by_id = {profile["id"]: profile for profile in profiles}

    assert by_id["in-ncert-cbse"]["status"] == "prototype"
    assert by_id["international-cambridge"]["status"] == "planned"
    assert "no syllabus mappings" in by_id["international-ib"]["content_review"]


def test_ncert_class_catalog_does_not_invent_unreviewed_chapters() -> None:
    classes = client.get("/api/v1/curriculum/classes")

    assert classes.status_code == 200
    assert [item["grade"] for item in classes.json()["classes"]] == [6, 7, 8]
    assert all(
        item["chapter_data_status"] == "pending_academic_review"
        for item in classes.json()["classes"]
    )

    chapters = client.get("/api/v1/curriculum/classes/6/chapters")
    assert chapters.status_code == 200
    assert chapters.json()["chapters"] == []
    assert chapters.json()["content_review"] == "pending_academic_review"
    assert "withheld" in chapters.json()["notice"]
    assert client.get("/api/v1/curriculum/classes/9/chapters").status_code == 404


def test_student_class_selection_persists_and_is_role_protected() -> None:
    headers = create_auth_headers(f"class-selection-{uuid4()}@example.test")

    selected = client.put(
        "/api/v1/student/class",
        headers=headers,
        json={"grade": 7},
    )

    assert selected.status_code == 200
    assert selected.json()["selected_class"] == 7
    assert client.get("/api/v1/auth/me", headers=headers).json()["selected_class"] == 7
    assert client.put(
        "/api/v1/student/class",
        headers=headers,
        json={"grade": 5},
    ).status_code == 422

    teacher_headers = create_auth_headers(
        f"class-selection-teacher-{uuid4()}@example.test",
        role="teacher",
    )
    assert client.put(
        "/api/v1/student/class",
        headers=teacher_headers,
        json={"grade": 7},
    ).status_code == 403


def test_student_learning_position_is_saved_and_validated() -> None:
    headers = create_auth_headers(f"learning-position-{uuid4()}@example.test")

    saved = client.put(
        "/api/v1/student/learning-position",
        headers=headers,
        json={"concept_id": "equivalent-fractions"},
    )

    assert saved.status_code == 200
    assert saved.json()["current_concept_id"] == "equivalent-fractions"
    assert client.get("/api/v1/auth/me", headers=headers).json()[
        "current_concept_id"
    ] == "equivalent-fractions"
    assert client.put(
        "/api/v1/student/learning-position",
        headers=headers,
        json={"concept_id": "not-a-curriculum-concept"},
    ).status_code == 404


def test_initialize_database_adds_student_class_without_losing_users(
    monkeypatch,
    tmp_path,
) -> None:
    legacy_engine = create_engine(f"sqlite:///{tmp_path / 'legacy-users.db'}")
    with legacy_engine.begin() as connection:
        connection.execute(
            text(
                "CREATE TABLE users ("
                "id VARCHAR(36) PRIMARY KEY, "
                "name VARCHAR(120) NOT NULL, "
                "email VARCHAR(255) NOT NULL UNIQUE, "
                "password_hash VARCHAR(255) NOT NULL, "
                "role VARCHAR(20) NOT NULL, "
                "curriculum_profile_id VARCHAR(100) NOT NULL, "
                "educational_level VARCHAR(50) NOT NULL, "
                "created_at DATETIME NOT NULL)"
            )
        )
        connection.execute(
            text(
                "INSERT INTO users (id, name, email, password_hash, role, "
                "curriculum_profile_id, educational_level, created_at) "
                "VALUES ('legacy-user', 'Legacy Student', 'legacy@example.test', "
                "'hash', 'student', 'in-ncert-cbse', 'middle', CURRENT_TIMESTAMP)"
            )
        )

    monkeypatch.setattr(main_module, "engine", legacy_engine)
    main_module.initialize_database()
    columns = {
        column["name"]
        for column in inspect(legacy_engine).get_columns("users")
    }
    assert "selected_class" in columns
    assert "current_concept_id" in columns
    with legacy_engine.connect() as connection:
        row = connection.execute(
            text("SELECT name, selected_class FROM users WHERE id = 'legacy-user'")
        ).one()
    assert row == ("Legacy Student", None)
    legacy_engine.dispose()


def test_concepts_expose_prerequisite_graph() -> None:
    response = client.get("/api/v1/curriculum/concepts")

    assert response.status_code == 200
    concepts = {concept["id"]: concept for concept in response.json()["concepts"]}
    assert concepts["adding-unlike-fractions"]["prerequisites"] == [
        "fractions-understanding",
        "equivalent-fractions",
    ]


def test_original_concept_lesson_exposes_sections_examples_and_guided_practice() -> None:
    headers = create_auth_headers(f"lesson-{uuid4()}@example.test")
    response = client.get(
        "/api/v1/curriculum/concepts/adding-unlike-fractions/lesson",
        headers=headers,
    )

    assert response.status_code == 200
    lesson = response.json()
    assert lesson["concept_id"] == "adding-unlike-fractions"
    assert lesson["learning_status"] in {"not_started", "learning"}
    assert len(lesson["sections"]) >= 3
    assert len(lesson["worked_examples"]) >= 1
    assert len(lesson["guided_practice"]) >= 3
    assert lesson["worked_examples"][0]["answer"] == "3/4"
    assert lesson["visualization"] == "common-denominator"
    assert client.get(
        "/api/v1/curriculum/concepts/unknown-lesson/lesson",
        headers=headers,
    ).status_code == 404


def test_formal_subtopic_and_chapter_tests_use_fixed_question_counts() -> None:
    headers = create_auth_headers(f"formal-tests-{uuid4()}@example.test")

    subtopic = client.post(
        "/api/v1/assessments/subtopic-test",
        headers=headers,
        json={"concept_id": "adding-unlike-fractions"},
    )
    assert subtopic.status_code == 200
    subtopic_data = subtopic.json()
    assert subtopic_data["test_type"] == "subtopic_test"
    assert subtopic_data["remaining"] == 5

    subtopic_answers = 0
    subtopic_question = subtopic_data["question"]
    subtopic_assessment_id = subtopic_data["assessment_id"]
    questions = {item["id"]: item for item in load_questions()}
    while True:
        answer = client.post(
            "/api/v1/assessments/answer",
            headers=headers,
            json={
                "assessment_id": subtopic_assessment_id,
                "question_id": subtopic_question["id"],
                "response": str(questions[subtopic_question["id"]]["answer"]),
                "confidence_before": 3,
            },
        )
        assert answer.status_code == 200
        subtopic_answers += 1
        if answer.json()["complete"]:
            break
        subtopic_question = answer.json()["question"]
    assert subtopic_answers == 5
    subtopic_result = client.get(
        f"/api/v1/assessments/results/{subtopic_assessment_id}",
        headers=headers,
    )
    assert subtopic_result.status_code == 200
    subtopic_result_data = subtopic_result.json()
    assert subtopic_result_data["subtopic_performance"]
    assert subtopic_result_data["difficulty_performance"]
    assert subtopic_result_data["confidence_distribution"]

    chapter = client.post(
        "/api/v1/assessments/chapter-test",
        headers=headers,
        json={"chapter_id": "prototype-fractions"},
    )
    assert chapter.status_code == 200
    chapter_data = chapter.json()
    assert chapter_data["test_type"] == "chapter_test"
    assert chapter_data["remaining"] == 30

    chapter_answers = 0
    chapter_question = chapter_data["question"]
    chapter_assessment_id = chapter_data["assessment_id"]
    while True:
        answer = client.post(
            "/api/v1/assessments/answer",
            headers=headers,
            json={
                "assessment_id": chapter_assessment_id,
                "question_id": chapter_question["id"],
                "response": str(questions[chapter_question["id"]]["answer"]),
                "confidence_before": 3,
            },
        )
        assert answer.status_code == 200
        chapter_answers += 1
        if answer.json()["complete"]:
            break
        chapter_question = answer.json()["question"]
    assert chapter_answers == 30
    chapter_result = client.get(
        f"/api/v1/assessments/results/{chapter_assessment_id}",
        headers=headers,
    )
    assert chapter_result.status_code == 200

    history = client.get("/api/v1/student/assessments", headers=headers)
    assert history.status_code == 200
    test_items = {
        item["assessment_id"]: item
        for item in history.json()["assessments"]
    }
    assert test_items[subtopic_assessment_id]["test_type"] == "subtopic_test"
    assert test_items[chapter_assessment_id]["test_type"] == "chapter_test"


def test_adaptive_assessment_returns_result_and_explanation() -> None:
    started = client.post(
        "/api/v1/assessments/start",
        json={"concept_id": "adding-unlike-fractions"},
    )
    assert started.status_code == 200
    started_data = started.json()
    assessment_id = started_data["assessment_id"]
    question = started_data["question"]
    owner_headers = {
        "X-Assessment-Owner-Token": started_data["owner_token"]
    }

    answered = client.post(
        "/api/v1/assessments/answer",
        headers=owner_headers,
        json={
            "assessment_id": assessment_id,
            "question_id": question["id"],
            "response": "1/6",
            "confidence_before": 4,
            "time_taken_ms": 12000,
        },
    )
    assert answered.status_code == 200
    assert answered.json()["correct"] is False
    assert answered.json()["explanation"]
    assert answered.json()["question"]["concept_id"] in {
        "fractions-understanding",
        "equivalent-fractions",
    }

    while not answered.json()["complete"]:
        next_question = answered.json()["question"]
        answered = client.post(
            "/api/v1/assessments/answer",
            headers=owner_headers,
            json={
                "assessment_id": assessment_id,
                "question_id": next_question["id"],
                "response": next_question["options"][0],
            },
        )
        assert answered.status_code == 200

    results = client.get(
        f"/api/v1/assessments/results/{assessment_id}",
        headers=owner_headers,
    )
    assert results.status_code == 200
    assert results.json()["concept_id"] == "adding-unlike-fractions"
    assert results.json()["total"] >= 2


def test_assessment_results_require_owner_capability() -> None:
    started = client.post(
        "/api/v1/assessments/start",
        json={"concept_id": "adding-unlike-fractions"},
    ).json()
    response = client.get(
        f"/api/v1/assessments/results/{started['assessment_id']}"
    )
    assert response.status_code == 401


def test_diagnostics_require_authentication_but_guest_ocr_validates_upload() -> None:
    diagnostic = client.post(
        "/api/v1/diagnostics/predict",
        json={
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
            "question_id": "frac-004",
            "expected_answer": "3/4",
            "student_response": "1/6",
        },
    )
    ocr = client.post(
        "/api/v1/ocr/scan",
        files={"file": ("solution.png", b"not-image", "image/png")},
    )
    assert diagnostic.status_code == 401
    assert ocr.status_code == 422


def test_production_secret_must_be_configured(monkeypatch) -> None:
    from backend.app.auth import validate_secret_configuration

    monkeypatch.setenv("MATHMITRA_ENV", "production")
    monkeypatch.delenv("MATHMITRA_SECRET_KEY", raising=False)
    import pytest

    with pytest.raises(RuntimeError, match="MATHMITRA_SECRET_KEY"):
        validate_secret_configuration()


def test_empty_development_secret_uses_local_fallback(monkeypatch) -> None:
    from backend.app.auth import validate_secret_configuration

    monkeypatch.setenv("MATHMITRA_ENV", "development")
    monkeypatch.setenv("MATHMITRA_SECRET_KEY", "")
    validate_secret_configuration()


def test_registration_login_and_dashboard_history() -> None:
    email = "student-mathmitra@example.test"
    registration = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Demo Student",
            "email": email,
            "password": "safe-demo-password",
            "role": "student",
            "curriculum_profile_id": "in-ncert-cbse",
            "educational_level": "middle",
        },
    )
    if registration.status_code == 409:
        registration = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": "safe-demo-password"},
        )
    assert registration.status_code in (200, 409)
    if registration.status_code == 409:
        return

    auth = registration.json()
    headers = {"Authorization": f"Bearer {auth['access_token']}"}

    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == email

    started = client.post(
        "/api/v1/assessments/start",
        json={"concept_id": "adding-unlike-fractions"},
        headers=headers,
    )
    assert started.status_code == 200
    assessment_id = started.json()["assessment_id"]
    answered = client.post(
        "/api/v1/assessments/answer",
        headers=headers,
        json={
            "assessment_id": assessment_id,
            "question_id": started.json()["question"]["id"],
            "response": "3/4",
        },
    )

    while not answered.json()["complete"]:
        next_question = answered.json()["question"]
        answered = client.post(
            "/api/v1/assessments/answer",
            headers=headers,
            json={
                "assessment_id": assessment_id,
                "question_id": next_question["id"],
                "response": next_question["options"][0],
            },
        )

    results = client.get(
        f"/api/v1/assessments/results/{assessment_id}",
        headers=headers,
    )
    assert results.status_code == 200

    dashboard = client.get("/api/v1/student/dashboard", headers=headers)
    assert dashboard.status_code == 200
    assert dashboard.json()["user"]["email"] == email
    assert dashboard.json()["assessments_completed"] >= 1


def test_student_dashboard_mastery_excludes_non_independent_evidence() -> None:
    headers = create_auth_headers(
        f"topic-mastery-evidence-{uuid4()}@example.test"
    )
    student_id = client.get("/api/v1/auth/me", headers=headers).json()["id"]
    concept_id = "adding-unlike-fractions"

    def add_assessment(
        session_id: str,
        revision_of_id: str | None = None,
        bug_bank_entry_id: str | None = None,
    ) -> None:
        with SessionLocal() as db:
            db.add(
                AssessmentSession(
                    id=session_id,
                    user_id=student_id,
                    concept_id=concept_id,
                    revision_of_id=revision_of_id,
                    bug_bank_entry_id=bug_bank_entry_id,
                    question_queue="[]",
                    asked_question_ids="[]",
                    status="completed",
                )
            )
            db.add(
                AssessmentHistory(
                    user_id=student_id,
                    concept_id=concept_id,
                    assessment_id=session_id,
                    correct=5,
                    total=5,
                    score_percent=100,
                    mastery_band="secure",
                )
            )
            db.commit()

    first_assessment_id = str(uuid4())
    add_assessment(first_assessment_id)
    add_assessment(str(uuid4()), revision_of_id=first_assessment_id)
    add_assessment(str(uuid4()), bug_bank_entry_id=str(uuid4()))

    dashboard = client.get("/api/v1/student/dashboard", headers=headers)
    assert dashboard.status_code == 200
    topic = dashboard.json()["topic_mastery"][0]
    assert topic["assessment_count"] == 1
    assert topic["status"] == "in_progress"

    add_assessment(str(uuid4()))
    add_assessment(str(uuid4()))

    dashboard = client.get("/api/v1/student/dashboard", headers=headers)
    topic = next(
        item
        for item in dashboard.json()["topic_mastery"]
        if item["concept_id"] == concept_id
    )
    assert topic["assessment_count"] == 3
    assert topic["average_score"] == 100
    assert topic["status"] == "mastered"


def test_me_requires_authentication() -> None:
    response = client.get("/api/v1/auth/me")
    assert response.status_code == 401


def test_misconception_prediction_requires_evidence() -> None:
    headers = create_auth_headers("prediction-low@example.test")
    response = client.post(
        "/api/v1/diagnostics/predict",
        headers=headers,
        json={
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
            "question_id": "frac-004",
            "expected_answer": "3/4",
            "student_response": "1/6",
        },
    )
    assert response.status_code == 200
    assert response.json()["uncertainty_status"] == "insufficient_evidence"
    assert response.json()["model_status"] == "unavailable"
    assert "prerequisite" in response.json()["suggested_next_diagnostic_step"].lower()
    user_id = client.get("/api/v1/auth/me", headers=headers).json()["id"]
    with SessionLocal() as db:
        prediction = (
            db.query(MisconceptionPrediction)
            .filter(
                MisconceptionPrediction.student_id == user_id,
                MisconceptionPrediction.question_id == "frac-004",
            )
            .order_by(MisconceptionPrediction.created_at.desc())
            .first()
        )
    assert prediction is not None
    assert prediction.uncertainty_status == "insufficient_evidence"
    assert prediction.model_status == "unavailable"


def test_misconception_prediction_requires_distinct_question_evidence(
    monkeypatch,
) -> None:
    headers = create_auth_headers(f"prediction-repeat-{uuid4()}@example.test")
    user_id = client.get("/api/v1/auth/me", headers=headers).json()["id"]
    with SessionLocal() as db:
        for response_value in ("1/6", "1/9"):
            db.add(
                AssessmentAttempt(
                    session_id=f"synthetic-test-{uuid4()}",
                    user_id=user_id,
                    question_id="frac-004",
                    concept_id="adding-unlike-fractions",
                    response=response_value,
                    correct=False,
                    time_taken_ms=1000,
                    confidence_before=3,
                    error_category="adds_across_both_terms",
                    difficulty="application",
                    is_prerequisite=False,
                )
            )
        db.commit()

    def fail_if_classified(*_args, **_kwargs):
        raise AssertionError("The classifier must not use repeated same-question evidence.")

    monkeypatch.setattr(
        main_module,
        "predict_setfit_misconception",
        fail_if_classified,
    )
    response = client.post(
        "/api/v1/diagnostics/predict",
        headers=headers,
        json={
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
            "question_id": "frac-004",
            "expected_answer": "3/4",
            "student_response": "1/6",
        },
    )

    assert response.status_code == 200
    assert response.json()["uncertainty_status"] == "insufficient_evidence"
    assert "distinct questions" in " ".join(response.json()["relevant_evidence"])


def test_misconception_prediction_handles_correct_answer() -> None:
    headers = create_auth_headers("prediction-correct@example.test")
    response = client.post(
        "/api/v1/diagnostics/predict",
        headers=headers,
        json={
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
            "question_id": "frac-004",
            "expected_answer": "3/4",
            "student_response": "3/4",
        },
    )
    assert response.status_code == 422


def test_setfit_misconception_prediction_uses_repeated_attempts_and_persists(
    monkeypatch,
    tmp_path,
) -> None:
    headers = create_auth_headers(f"prediction-evidence-{uuid4()}@example.test")
    user_id = client.get("/api/v1/auth/me", headers=headers).json()["id"]
    with SessionLocal() as db:
        for question_id, response_value in (
            ("frac-004", "1/6"),
            ("frac-005", "1/9"),
            ("frac-011", "2/6"),
        ):
            db.add(
                AssessmentAttempt(
                    session_id=f"synthetic-test-{uuid4()}",
                    user_id=user_id,
                    question_id=question_id,
                    concept_id="adding-unlike-fractions",
                    response=response_value,
                    correct=False,
                    time_taken_ms=1000,
                    confidence_before=4,
                    error_category="adds_across_both_terms",
                    difficulty="application",
                    is_prerequisite=False,
                )
            )
        db.commit()
    model_path = tmp_path / "setfit-model"
    model_path.mkdir()
    monkeypatch.setattr(main_module, "SETFIT_MODEL_PATH", model_path)
    observed: list[tuple[str, str]] = []

    def fake_predict(model_path: str, text: str) -> tuple[str, float, float]:
        observed.append((model_path, text))
        return "incorrect mathematical operation", 0.81, 0.52

    monkeypatch.setattr(main_module, "predict_setfit_misconception", fake_predict)
    monkeypatch.setattr(
        main_module,
        "load_setfit_model_metadata",
        lambda _path: {"status": "experimental_synthetic_demo"},
    )

    response = client.post(
        "/api/v1/diagnostics/predict",
        headers=headers,
        json={
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
            "question_id": "frac-004",
            "expected_answer": "3/4",
            "student_response": "1/6",
            "question_prompt": "Add 1/2 and 1/4.",
            "student_work": "1+1 / 2+4 = 2/6",
        },
    )
    assert response.status_code == 200
    assert response.json()["uncertainty_status"] == "uncertain"
    assert response.json()["model_status"] == "experimental_synthetic"
    assert response.json()["predicted_category"] == "incorrect mathematical operation"
    assert "uncalibrated" in response.json()["relevant_evidence"][-1]
    assert len(observed) == 1
    assert observed[0][0] == str(model_path)
    assert "Student response: 1/6." in observed[0][1]
    assert "Question: Add 1/2 and 1/4." in observed[0][1]
    assert "Student work: 1+1 / 2+4 = 2/6." in observed[0][1]
    with SessionLocal() as db:
        prediction = (
            db.query(MisconceptionPrediction)
            .filter(
                MisconceptionPrediction.student_id == user_id,
                MisconceptionPrediction.question_id == "frac-004",
            )
            .first()
        )
    assert prediction is not None
    assert prediction.evidence_count == 3
    assert prediction.model_status == "experimental_synthetic"


def test_misconception_prediction_abstains_on_low_or_ambiguous_scores(
    monkeypatch,
    tmp_path,
) -> None:
    headers = create_auth_headers(f"prediction-abstain-{uuid4()}@example.test")
    user_id = client.get("/api/v1/auth/me", headers=headers).json()["id"]
    with SessionLocal() as db:
        for question_id, response_value in (
            ("frac-004", "1/6"),
            ("frac-005", "1/9"),
        ):
            db.add(
                AssessmentAttempt(
                    session_id=f"synthetic-test-{uuid4()}",
                    user_id=user_id,
                    question_id=question_id,
                    concept_id="adding-unlike-fractions",
                    response=response_value,
                    correct=False,
                    time_taken_ms=1000,
                    confidence_before=4,
                    error_category="adds_across_both_terms",
                    difficulty="application",
                    is_prerequisite=False,
                )
            )
        db.commit()
    model_path = tmp_path / "setfit-model"
    model_path.mkdir()
    monkeypatch.setattr(main_module, "SETFIT_MODEL_PATH", model_path)
    observed_texts: list[str] = []

    def fake_predict(_model_path: str, text: str) -> tuple[str, float, float]:
        observed_texts.append(text)
        return "incorrect mathematical operation", 0.52, 0.04

    monkeypatch.setattr(main_module, "predict_setfit_misconception", fake_predict)
    monkeypatch.setattr(
        main_module,
        "load_setfit_model_metadata",
        lambda _path: {"status": "experimental_synthetic_demo"},
    )

    response = client.post(
        "/api/v1/diagnostics/predict",
        headers=headers,
        json={
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
            "question_id": "frac-004",
            "expected_answer": "3/4",
            "student_response": "1/6",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["predicted_category"] == "undetermined"
    assert result["uncertainty_status"] == "uncertain"
    assert result["model_status"] == "experimental_synthetic"
    assert "abstained" in " ".join(result["relevant_evidence"])
    assert "show their working" in result["suggested_next_diagnostic_step"]
    assert "Question: Find 1/4 + 1/2." in observed_texts[0]
    assert "final-answer-only" in " ".join(result["relevant_evidence"])


@pytest.mark.parametrize(
    ("score", "expected_category"),
    [
        (0.70, "incorrect mathematical operation"),
        (0.60, "undetermined"),
    ],
)
def test_teacher_reviewed_model_uses_calibrated_abstention_threshold(
    monkeypatch,
    tmp_path,
    score: float,
    expected_category: str,
) -> None:
    headers = create_auth_headers(f"prediction-reviewed-{uuid4()}@example.test")
    user_id = client.get("/api/v1/auth/me", headers=headers).json()["id"]
    with SessionLocal() as db:
        for question_id, response_value in (
            ("frac-004", "1/6"),
            ("frac-005", "1/9"),
        ):
            db.add(
                AssessmentAttempt(
                    session_id=f"reviewed-test-{uuid4()}",
                    user_id=user_id,
                    question_id=question_id,
                    concept_id="adding-unlike-fractions",
                    response=response_value,
                    correct=False,
                    time_taken_ms=1000,
                    confidence_before=4,
                    error_category="adds_across_both_terms",
                    difficulty="application",
                    is_prerequisite=False,
                )
            )
        db.commit()
    model_path = tmp_path / "teacher-reviewed-model"
    model_path.mkdir()
    monkeypatch.setattr(main_module, "SETFIT_MODEL_PATH", model_path)
    monkeypatch.setattr(
        main_module,
        "predict_setfit_misconception",
        lambda _path, _text: ("incorrect mathematical operation", score, 0.05),
    )
    monkeypatch.setattr(
        main_module,
        "load_setfit_model_metadata",
        lambda _path: {
            "status": "teacher_reviewed_selective",
            "abstention_policy": {
                "minimum_top_score": 0.65,
                "target_precision": 0.90,
                "confidence_level": 0.95,
                "lower_precision_bound": 0.91,
            },
        },
    )

    response = client.post(
        "/api/v1/diagnostics/predict",
        headers=headers,
        json={
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
            "question_id": "frac-004",
            "expected_answer": "3/4",
            "student_response": "1/6",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["predicted_category"] == expected_category
    assert result["model_status"] == "teacher_reviewed_selective"
    if score >= 0.65:
        assert "not a calibrated probability" in " ".join(
            result["relevant_evidence"]
        )
    else:
        assert "calibrated abstention rule" in " ".join(
            result["relevant_evidence"]
        )


def test_misconception_model_returns_uncertainty_status() -> None:
    headers = create_auth_headers("prediction-model@example.test")
    response = client.post(
        "/api/v1/diagnostics/predict",
        headers=headers,
        json={
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
            "question_id": "frac-004",
            "expected_answer": "3/4",
            "student_response": "1/6",
        },
    )
    assert response.status_code == 200
    assert response.json()["uncertainty_status"] == "insufficient_evidence"


def test_competition_classifier_preview_is_teacher_only() -> None:
    headers = create_auth_headers("competition-preview-student@example.test")
    response = client.post(
        "/api/v1/teacher/experiments/competition-classifier/predict",
        headers=headers,
        json={
            "grade": "8",
            "topic_name": "Fractions",
            "question_text": "Add the fractions.",
            "transcription_steps": "The student added both numerators and denominators.",
        },
    )

    assert response.status_code == 403


def test_teacher_competition_preview_uses_separate_model_without_persisting(
    monkeypatch,
    tmp_path,
) -> None:
    headers = create_auth_headers(
        "competition-preview-teacher@example.test",
        role="teacher",
    )
    model_path = tmp_path / "competition-model.joblib"
    model_path.write_bytes(b"test artifact placeholder")
    monkeypatch.setattr(main_module, "COMPETITION_MODEL_PATH", model_path)
    observed_texts: list[str] = []

    class FakePipeline:
        def predict(self, texts: list[str]) -> list[str]:
            observed_texts.extend(texts)
            return ["FRA-01"]

    monkeypatch.setattr(
        main_module.joblib,
        "load",
        lambda _path: {"target": "root_code", "pipeline": FakePipeline()},
    )
    request_data = {
        "grade": "8",
        "topic_name": "Fractions",
        "question_text": "Add the fractions.",
        "transcription_steps": "The student added both numerators and denominators.",
    }

    response = client.post(
        "/api/v1/teacher/experiments/competition-classifier/predict",
        headers=headers,
        json=request_data,
    )

    assert response.status_code == 200
    assert response.json()["predicted_root_code"] == "FRA-01"
    assert response.json()["status"] == "experimental_unverified_labels"
    assert "not persisted" in response.json()["notice"]
    assert observed_texts == [
        "grade 8 topic Fractions question Add the fractions. "
        "student work The student added both numerators and denominators."
    ]


def test_teacher_competition_preview_reports_missing_model(monkeypatch, tmp_path) -> None:
    headers = create_auth_headers(
        "competition-preview-missing-teacher@example.test",
        role="teacher",
    )
    monkeypatch.setattr(
        main_module,
        "COMPETITION_MODEL_PATH",
        tmp_path / "missing-competition-model.joblib",
    )

    response = client.post(
        "/api/v1/teacher/experiments/competition-classifier/predict",
        headers=headers,
        json={
            "grade": "8",
            "topic_name": "Fractions",
            "question_text": "Add the fractions.",
            "transcription_steps": "The student added both numerators and denominators.",
        },
    )

    assert response.status_code == 503
    assert "artifact is unavailable" in response.json()["detail"]


def test_teacher_competition_preview_rejects_another_classifier_artifact(
    monkeypatch,
    tmp_path,
) -> None:
    headers = create_auth_headers(
        "competition-preview-wrong-model-teacher@example.test",
        role="teacher",
    )
    model_path = tmp_path / "wrong-target-model.joblib"
    model_path.write_bytes(b"test artifact placeholder")
    monkeypatch.setattr(main_module, "COMPETITION_MODEL_PATH", model_path)
    monkeypatch.setattr(
        main_module.joblib,
        "load",
        lambda _path: {"target": "synthetic_category", "pipeline": object()},
    )

    response = client.post(
        "/api/v1/teacher/experiments/competition-classifier/predict",
        headers=headers,
        json={
            "grade": "8",
            "topic_name": "Fractions",
            "question_text": "Add the fractions.",
            "transcription_steps": "The student added both numerators and denominators.",
        },
    )

    assert response.status_code == 503
    assert "could not process" in response.json()["detail"]


def test_tutor_uses_reviewed_fallback_when_groq_is_unconfigured(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    response = client.post(
        "/api/v1/tutor/explain",
        json={
            "message": "How do I add 1/4 and 1/2?",
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
        },
    )
    assert response.status_code == 200
    assert response.json()["source"] == "reviewed_fallback"
    assert response.json()["hint_level"] == "nudge"
    assert not response.json()["solution_steps"]
    assert "3/4" not in response.json()["answer"]


def test_tutor_full_solution_steps_are_symbolically_verified(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    response = client.post(
        "/api/v1/tutor/explain",
        json={
            "message": "Help me solve a linear equation",
            "topic": "linear-equations",
            "hint_level": "full_solution",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["steps_verified"] is True
    assert data["solution_steps"] == ["3*x - 6 = 12", "3*x = 18", "x = 6"]
    assert data["suggested_practice"]
    assert all("fraction" not in item.lower() for item in data["suggested_practice"])


def test_confidence_and_bug_bank_updates_from_attempts() -> None:
    headers = create_auth_headers(f"bug-bank-{uuid4()}@example.test")
    started = client.post(
        "/api/v1/assessments/start",
        headers=headers,
        json={"concept_id": "adding-unlike-fractions"},
    ).json()
    first = client.post(
        "/api/v1/assessments/answer",
        headers=headers,
        json={
            "assessment_id": started["assessment_id"],
            "question_id": started["question"]["id"],
            "response": "1/6",
            "confidence_before": 5,
        },
    )
    assert first.status_code == 200
    assert first.json()["confidence_pattern"] == "confident_wrong"

    next_question = first.json()["question"]
    question_map = {question["id"]: question for question in load_questions()}
    while next_question["concept_id"] != "adding-unlike-fractions":
        follow_up = client.post(
            "/api/v1/assessments/answer",
            headers=headers,
            json={
                "assessment_id": started["assessment_id"],
                "question_id": next_question["id"],
                "response": question_map[next_question["id"]]["answer"],
                "confidence_before": 3,
            },
        )
        assert follow_up.status_code == 200
        next_question = follow_up.json()["question"]
    second = client.post(
        "/api/v1/assessments/answer",
        headers=headers,
        json={
            "assessment_id": started["assessment_id"],
            "question_id": next_question["id"],
            "response": "1/2",
            "confidence_before": 1,
        },
    )
    assert second.status_code == 200
    assert second.json()["confidence_pattern"] == "unsure_right"

    bug_bank = client.get("/api/v1/student/bug-bank", headers=headers)
    assert bug_bank.status_code == 200
    result = bug_bank.json()
    assert result["entries"][0]["status"] == "improving"
    assert result["entries"][0]["count"] == 1
    assert result["confidence_patterns"]["confident_wrong"] == 1
    assert result["confidence_patterns"]["unsure_right"] == 1


def test_repeated_supported_mistake_records_occurrences_and_escalates_priority() -> None:
    headers = create_auth_headers(f"repeated-mistake-{uuid4()}@example.test")
    student_id = client.get("/api/v1/auth/me", headers=headers).json()["id"]
    question_ids = ("frac-004", "frac-005")
    session_ids = []
    with SessionLocal() as db:
        for question_id in question_ids:
            session = AssessmentSession(
                user_id=student_id,
                concept_id="adding-unlike-fractions",
                question_queue=(
                    '[{"question_id":"%s","depth":0}]' % question_id
                ),
                asked_question_ids="[]",
                status="in_progress",
            )
            db.add(session)
            db.flush()
            session_ids.append(session.id)
        db.commit()

    first = client.post(
        "/api/v1/assessments/answer",
        headers=headers,
        json={
            "assessment_id": session_ids[0],
            "question_id": "frac-004",
            "response": "1/6",
        },
    )
    second_request = {
        "assessment_id": session_ids[1],
        "question_id": "frac-005",
        "response": "2/9",
    }
    second = client.post(
        "/api/v1/assessments/answer",
        headers=headers,
        json=second_request,
    )

    assert first.status_code == 200
    assert first.json()["repeated_mistake"] is None
    assert second.status_code == 200
    alert = second.json()["repeated_mistake"]
    assert alert["category"] == "added_numerators_and_denominators"
    assert alert["occurrence_count"] == 2
    assert alert["priority"] == "high"
    assert alert["entry_id"]
    assert alert["occurrence_id"]

    duplicate = client.post(
        "/api/v1/assessments/answer",
        headers=headers,
        json=second_request,
    )
    assert duplicate.status_code == 400
    details = client.get(
        f"/api/v1/student/bug-bank/{alert['entry_id']}",
        headers=headers,
    )
    assert details.status_code == 200
    detail_data = details.json()
    assert detail_data["count"] == 2
    assert detail_data["priority"] == "high"
    assert {item["question_id"] for item in detail_data["occurrences"]} == set(
        question_ids
    )
    first_occurrence = next(
        item
        for item in detail_data["occurrences"]
        if item["question_id"] == "frac-004"
    )
    assert first_occurrence["expected_answer"] == "3/4"
    assert first_occurrence["explanation"]
    assert first_occurrence["assessment_id"] == session_ids[0]
    assert first_occurrence["attempt_id"]
    assert {item["priority_at_time"] for item in detail_data["occurrences"]} == {
        "medium",
        "high",
    }
    assert detail_data["next_review_at"] is not None
    revision_plan = client.get(
        "/api/v1/student/revision-plan",
        headers=headers,
    )
    assert revision_plan.status_code == 200
    assert any(
        item["entry_id"] == alert["entry_id"]
        and item["error_tag"] == "added_numerators_and_denominators"
        for item in revision_plan.json()["entries"]
    )

    question_map = {question["id"]: question for question in load_questions()}
    practice = client.post(
        f"/api/v1/student/bug-bank/{alert['entry_id']}/practice",
        headers=headers,
    )
    assert practice.status_code == 200
    practice_data = practice.json()
    assert alert["category"] in set(
        question_map[practice_data["question"]["id"]]["distractor_tags"].values()
    )
    practice_question = practice_data["question"]
    while True:
        correct_response = client.post(
            "/api/v1/assessments/answer",
            headers=headers,
            json={
                "assessment_id": practice_data["assessment_id"],
                "question_id": practice_question["id"],
                "response": question_map[practice_question["id"]]["answer"],
            },
        )
        assert correct_response.status_code == 200
        if correct_response.json()["complete"]:
            break
        practice_question = correct_response.json()["question"]
    practice_result = client.get(
        f"/api/v1/assessments/results/{practice_data['assessment_id']}",
        headers=headers,
    )
    assert practice_result.status_code == 200
    practice_history = client.get("/api/v1/student/assessments", headers=headers)
    practice_record = next(
        item
        for item in practice_history.json()["assessments"]
        if item["assessment_id"] == practice_data["assessment_id"]
    )
    assert practice_record["bug_bank_entry_id"] == alert["entry_id"]

    after_correct_practice = client.get(
        f"/api/v1/student/bug-bank/{alert['entry_id']}",
        headers=headers,
    ).json()
    assert after_correct_practice["status"] == "resolved"
    assert after_correct_practice["next_review_at"] is None

    with SessionLocal() as db:
        repeated_session = AssessmentSession(
            user_id=student_id,
            concept_id="adding-unlike-fractions",
            question_queue='[{"question_id":"frac-004","depth":0}]',
            asked_question_ids="[]",
            status="in_progress",
        )
        db.add(repeated_session)
        db.commit()
        repeated_session_id = repeated_session.id
    reopened = client.post(
        "/api/v1/assessments/answer",
        headers=headers,
        json={
            "assessment_id": repeated_session_id,
            "question_id": "frac-004",
            "response": "1/6",
        },
    )
    assert reopened.status_code == 200
    assert reopened.json()["repeated_mistake"]["occurrence_count"] == 3
    reopened_details = client.get(
        f"/api/v1/student/bug-bank/{alert['entry_id']}",
        headers=headers,
    ).json()
    assert reopened_details["status"] == "reappeared"
    assert reopened_details["priority"] == "critical"
    assert len(reopened_details["occurrences"]) == 3

    other_student = create_auth_headers(f"other-student-{uuid4()}@example.test")
    assert client.post(
        f"/api/v1/student/bug-bank/{alert['entry_id']}/practice",
        headers=other_student,
    ).status_code == 404
    assert client.get(
        f"/api/v1/student/bug-bank/{alert['entry_id']}",
        headers=other_student,
    ).status_code == 404
    with SessionLocal() as db:
        assert (
            db.query(BugBankEntry)
            .filter(BugBankEntry.id == alert["entry_id"])
            .one()
            .count
            == 3
        )
        assert (
            db.query(BugBankOccurrence)
            .filter(BugBankOccurrence.entry_id == alert["entry_id"])
            .count()
            == 3
        )


def test_student_assessment_history_and_revision_preserve_original_result() -> None:
    headers = create_auth_headers(f"assessment-history-{uuid4()}@example.test")
    question_map = {question["id"]: question for question in load_questions()}
    started = client.post(
        "/api/v1/assessments/start",
        headers=headers,
        json={"concept_id": "adding-unlike-fractions"},
    ).json()
    original_id = started["assessment_id"]
    question = started["question"]
    first_question_id = question["id"]
    wrong_answer = next(
        option
        for option in question["options"]
        if option.strip().lower()
        != str(question_map[question["id"]]["answer"]).strip().lower()
    )
    while True:
        response = client.post(
            "/api/v1/assessments/answer",
            headers=headers,
            json={
                "assessment_id": original_id,
                "question_id": question["id"],
                "response": (
                    wrong_answer
                    if question["id"] == first_question_id
                    else question_map[question["id"]]["answer"]
                ),
                "confidence_before": 4,
            },
        )
        assert response.status_code == 200
        if response.json()["complete"]:
            break
        question = response.json()["question"]

    original_result = client.get(
        f"/api/v1/assessments/results/{original_id}",
        headers=headers,
    )
    assert original_result.status_code == 200
    saved_score = original_result.json()["score_percent"]
    history = client.get("/api/v1/student/assessments", headers=headers)
    assert history.status_code == 200
    original_record = history.json()["assessments"][0]
    assert original_record["assessment_id"] == original_id
    incorrect_record = next(
        item for item in original_record["questions"] if not item["correct"]
    )
    assert incorrect_record["question_id"] == first_question_id
    assert incorrect_record["correct_answer"] == question_map[first_question_id]["answer"]

    revision = client.post(
        f"/api/v1/student/assessments/{original_id}/revise",
        headers=headers,
    )
    assert revision.status_code == 200
    revision_data = revision.json()
    assert revision_data["assessment_id"] != original_id
    assert revision_data["question"]["id"] == first_question_id
    revision_answer = client.post(
        "/api/v1/assessments/answer",
        headers=headers,
        json={
            "assessment_id": revision_data["assessment_id"],
            "question_id": first_question_id,
            "response": question_map[first_question_id]["answer"],
            "confidence_before": 5,
        },
    )
    assert revision_answer.status_code == 200
    assert revision_answer.json()["complete"] is True
    revision_result = client.get(
        f"/api/v1/assessments/results/{revision_data['assessment_id']}",
        headers=headers,
    )
    assert revision_result.status_code == 200
    assert revision_result.json()["score_percent"] == 100

    history_after_revision = client.get(
        "/api/v1/student/assessments",
        headers=headers,
    )
    assert history_after_revision.status_code == 200
    records = history_after_revision.json()["assessments"]
    original_after_revision = next(
        item for item in records if item["assessment_id"] == original_id
    )
    revision_record = next(
        item for item in records
        if item["assessment_id"] == revision_data["assessment_id"]
    )
    assert original_after_revision["score_percent"] == saved_score
    assert revision_record["revision_of_id"] == original_id

    other_student = create_auth_headers(f"other-history-{uuid4()}@example.test")
    other_history = client.get(
        "/api/v1/student/assessments",
        headers=other_student,
    )
    assert other_history.status_code == 200
    assert original_id not in {
        item["assessment_id"] for item in other_history.json()["assessments"]
    }
    assert client.post(
        f"/api/v1/student/assessments/{original_id}/revise",
        headers=other_student,
    ).status_code == 404


def test_student_reflection_is_saved_to_the_correct_attempt() -> None:
    headers = create_auth_headers(f"assessment-reflection-{uuid4()}@example.test")
    question_map = {question["id"]: question for question in load_questions()}
    started = client.post(
        "/api/v1/assessments/start",
        headers=headers,
        json={"concept_id": "adding-unlike-fractions"},
    ).json()
    session_id = started["assessment_id"]
    question = started["question"]
    wrong_answer = next(
        option
        for option in question["options"]
        if option.strip().lower()
        != str(question_map[question["id"]]["answer"]).strip().lower()
    )
    answered = client.post(
        "/api/v1/assessments/answer",
        headers=headers,
        json={
            "assessment_id": session_id,
            "question_id": question["id"],
            "response": wrong_answer,
            "working_text": "1/2 + 1/3 = 2/5",
        },
    )
    assert answered.status_code == 200
    assert answered.json()["attempt_id"]
    reflected = client.post(
        "/api/v1/assessments/reflection",
        headers=headers,
        json={
            "assessment_id": session_id,
            "question_id": question["id"],
            "reflection_category": "stuck_midway",
            "partial_attempt": True,
            "reflection_note": "I could not find a common denominator.",
        },
    )
    assert reflected.status_code == 200
    assert reflected.json() == {"status": "saved"}

    next_question = answered.json()["question"]
    while next_question is not None:
        continuation = client.post(
            "/api/v1/assessments/answer",
            headers=headers,
            json={
                "assessment_id": session_id,
                "question_id": next_question["id"],
                "response": question_map[next_question["id"]]["answer"],
            },
        )
        assert continuation.status_code == 200
        next_question = continuation.json()["question"]
    result = client.get(
        f"/api/v1/assessments/results/{session_id}",
        headers=headers,
    )
    assert result.status_code == 200
    history = client.get("/api/v1/student/assessments", headers=headers)
    recorded_question = next(
        item
        for item in history.json()["assessments"][0]["questions"]
        if item["question_id"] == question["id"]
    )
    assert recorded_question["reflection_category"] == "stuck_midway"
    assert recorded_question["partial_attempt"] is True
    assert recorded_question["reflection_note"] == "I could not find a common denominator."
    assert recorded_question["working_text"] == "1/2 + 1/3 = 2/5"


def test_question_chain_has_code_checked_tagged_items() -> None:
    questions = load_questions()
    assert 30 <= len(questions) <= 50
    assert len({question["id"] for question in questions}) == len(questions)
    for question in questions:
        assert question["answer"] in question["options"]
        assert verify_question_answer(question), question["id"]
        tags = question.get("distractor_tags", {})
        assert question["answer"] not in tags
        assert set(question["options"]) - {question["answer"]} <= set(tags)


def test_teacher_class_progress_and_remedial_worksheet_are_scoped() -> None:
    teacher_headers = create_auth_headers(f"teacher-{uuid4()}@example.test", "teacher")
    student_headers = create_auth_headers(f"student-{uuid4()}@example.test")
    student_id = client.get("/api/v1/auth/me", headers=student_headers).json()["id"]
    created_class = client.post(
        "/api/v1/teacher/classes",
        headers=teacher_headers,
        json={"name": "Fraction support group", "grade_or_level": "middle"},
    )
    assert created_class.status_code == 200
    class_id = created_class.json()["id"]
    enrolled = client.post(
        f"/api/v1/teacher/classes/{class_id}/students",
        headers=teacher_headers,
        json={"student_email": client.get(
            "/api/v1/auth/me", headers=student_headers
        ).json()["email"]},
    )
    assert enrolled.status_code == 200

    question_map = {question["id"]: question for question in load_questions()}
    started = client.post(
        "/api/v1/assessments/start",
        headers=student_headers,
        json={"concept_id": "adding-unlike-fractions"},
    ).json()
    question = started["question"]
    while True:
        answered = client.post(
            "/api/v1/assessments/answer",
            headers=student_headers,
            json={
                "assessment_id": started["assessment_id"],
                "question_id": question["id"],
                "response": question_map[question["id"]]["answer"],
                "confidence_before": 4,
            },
        )
        assert answered.status_code == 200
        if answered.json()["complete"]:
            break
        question = answered.json()["question"]
    result = client.get(
        f"/api/v1/assessments/results/{started['assessment_id']}",
        headers=student_headers,
    )
    assert result.status_code == 200

    progress = client.get(
        f"/api/v1/teacher/classes/{class_id}/progress",
        headers=teacher_headers,
    )
    assert progress.status_code == 200
    assert progress.json()["students"][0]["id"] == student_id
    assert progress.json()["topic_mastery"][0]["concept_id"] == "adding-unlike-fractions"

    worksheet = client.get(
        f"/api/v1/teacher/classes/{class_id}/remedial-worksheet",
        headers=teacher_headers,
    )
    assert worksheet.status_code == 200
    assert worksheet.json()["answers_verified"] is True
    assert worksheet.json()["questions"]

    intervention = client.post(
        "/api/v1/teacher/interventions",
        headers=teacher_headers,
        json={
            "class_id": class_id,
            "student_id": student_id,
            "concept_id": "adding-unlike-fractions",
            "recommendation": "Use the checked remedial worksheet.",
        },
    )
    assert intervention.status_code == 200
    outsider_headers = create_auth_headers(f"outsider-{uuid4()}@example.test")
    outsider_id = client.get(
        "/api/v1/auth/me", headers=outsider_headers
    ).json()["id"]
    outsider_intervention = client.post(
        "/api/v1/teacher/interventions",
        headers=teacher_headers,
        json={
            "class_id": class_id,
            "student_id": outsider_id,
            "concept_id": "adding-unlike-fractions",
            "recommendation": "Must not target a student outside this class.",
        },
    )
    assert outsider_intervention.status_code == 404
    teacher_summary = client.get(
        "/api/v1/teacher/dashboard",
        headers=teacher_headers,
    )
    assert teacher_summary.status_code == 200
    assert teacher_summary.json()["student_count"] == 1


def test_practice_and_learning_path_endpoints() -> None:
    practice = client.post(
        "/api/v1/practice/generate",
        json={
            "concept_id": "adding-unlike-fractions",
            "difficulty": "foundation",
        },
    )
    assert practice.status_code == 200
    assert len(practice.json()["questions"]) >= 1

    path = client.get(
        "/api/v1/learning-path/recommend",
        params={"concept_id": "adding-unlike-fractions"},
    )
    assert path.status_code == 200
    assert path.json()["steps"][0]["concept_id"] == "fractions-understanding"


def test_video_recommendation_does_not_invent_a_link() -> None:
    response = client.get(
        "/api/v1/videos/recommend",
        params={"topic": "adding-unlike-fractions"},
    )
    assert response.status_code == 200
    assert response.json()["recommendations"] == []
    assert "guessed or invented" in response.json()["notice"]


def test_apify_video_search_returns_only_valid_youtube_embeds(
    monkeypatch,
) -> None:
    monkeypatch.setenv("APIFY_API_TOKEN", "test-token")
    monkeypatch.setenv(
        "APIFY_YOUTUBE_ACTOR_ID",
        "streamers/youtube-scraper",
    )

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> list[dict]:
            return [
                {
                    "title": "Adding unlike fractions with a common denominator",
                    "channelName": "Math Example",
                    "videoId": "dQw4w9WgXcQ",
                    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                },
                {
                    "title": "Invalid result",
                    "channelName": "Unknown",
                    "videoId": "not-a-valid-id",
                },
            ]

    def fake_post(*args, **kwargs) -> FakeResponse:
        return FakeResponse()

    monkeypatch.setattr(httpx, "post", fake_post)
    response = client.get(
        "/api/v1/videos/recommend",
        params={
            "topic": "adding-unlike-fractions",
            "problem": "How to find a common denominator",
            "educational_level": "middle",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert len(data["recommendations"]) == 1
    assert data["recommendations"][0]["embed_url"].startswith(
        "https://www.youtube.com/embed/"
    )
    assert data["recommendations"][0]["review_status"] == "unverified"


def test_ocr_rejects_non_image_upload() -> None:
    headers = create_auth_headers("ocr-invalid@example.test")
    response = client.post(
        "/api/v1/ocr/scan",
        headers=headers,
        files={"file": ("solution.txt", b"3/4", "text/plain")},
    )
    assert response.status_code == 415


def test_ocr_scan_returns_per_line_transcription_and_bbox(monkeypatch) -> None:
    headers = create_auth_headers("ocr-image@example.test")
    image = np.full((300, 800, 3), 255, dtype=np.uint8)
    cv2.putText(image, "x+1", (150, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 6)
    encoded, buffer = cv2.imencode(".png", image)
    assert encoded

    class FakeOCRProvider:
        def recognize_line(self, line_image: np.ndarray) -> tuple[str, float]:
            assert line_image.size > 0
            return "x+1", 0.91

    monkeypatch.setattr(
        main_module, "get_ocr_provider", lambda: FakeOCRProvider()
    )

    response = client.post(
        "/api/v1/ocr/scan",
        headers=headers,
        files={"file": ("solution.png", buffer.tobytes(), "image/png")},
    )
    assert response.status_code == 200
    line = response.json()["lines"][0]
    assert line["latex"] == "x+1"
    assert line["confidence"] == 0.91
    assert line["confirmed"] is False
    assert line["bbox"]["width"] > 0
    assert line["bbox"]["height"] > 0


def test_demo_solution_upload_and_analysis_work_without_sign_in(monkeypatch) -> None:
    image = np.full((300, 800, 3), 255, dtype=np.uint8)
    cv2.putText(image, "x+1", (150, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 6)
    encoded, buffer = cv2.imencode(".png", image)
    assert encoded

    class FakeOCRProvider:
        def recognize_line(self, line_image: np.ndarray) -> tuple[str, float]:
            assert line_image.size > 0
            return "x+1", 0.91

    monkeypatch.setattr(
        main_module, "get_ocr_provider", lambda: FakeOCRProvider()
    )
    scan = client.post(
        "/api/v1/ocr/scan",
        files={"file": ("working.png", buffer.tobytes(), "image/png")},
    )
    assert scan.status_code == 200
    lines = scan.json()["lines"]
    lines[0]["confirmed"] = True

    verification = client.post("/api/v1/steps/verify", json={"lines": lines})
    assert verification.status_code == 200

    topic = f"guest-demo-{uuid4()}"
    analysis = client.post(
        "/api/v1/solutions/analyze",
        json={"topic": topic, "lines": lines},
    )
    assert analysis.status_code == 200
    assert analysis.json()["analysis_id"] is None

    with SessionLocal() as db:
        assert db.query(SolutionAnalysis).filter_by(topic=topic).count() == 0


def test_guest_tutor_session_is_not_persisted(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    topic = f"guest-question-{uuid4()}"
    response = client.post(
        "/api/v1/tutor/session",
        json={
            "topic": topic,
            "message": "A garden is 4 m by 6 m. What is its area?",
            "student_response": "24 square metres",
            "student_work": "4 times 6",
            "confidence_before": 4,
            "hint_level": "nudge",
        },
    )

    assert response.status_code == 200
    assert response.json()["session_id"] is None
    with SessionLocal() as db:
        assert db.query(TutorSession).filter_by(topic=topic).count() == 0


def test_assessment_working_upload_is_corrected_retained_and_private(monkeypatch) -> None:
    headers = create_auth_headers(f"working-upload-{uuid4()}@example.test")
    image = np.full((300, 800, 3), 255, dtype=np.uint8)
    cv2.putText(image, "x+1", (150, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 6)
    encoded, buffer = cv2.imencode(".png", image)
    assert encoded

    class FakeOCRProvider:
        def recognize_line(self, line_image: np.ndarray) -> tuple[str, float]:
            assert line_image.size > 0
            return "x+1", 0.91

    monkeypatch.setattr(main_module, "get_ocr_provider", lambda: FakeOCRProvider())
    started = client.post(
        "/api/v1/assessments/start",
        headers=headers,
        json={"concept_id": "adding-unlike-fractions"},
    )
    assert started.status_code == 200
    assessment_id = started.json()["assessment_id"]
    question = started.json()["question"]
    upload_url = f"/api/v1/assessments/{assessment_id}/working-uploads"

    rejected_consent = client.post(
        upload_url,
        headers=headers,
        data={"question_id": question["id"], "retention_confirmed": "false"},
        files={"file": ("solution.png", buffer.tobytes(), "image/png")},
    )
    assert rejected_consent.status_code == 422

    uploaded = client.post(
        upload_url,
        headers=headers,
        data={"question_id": question["id"], "retention_confirmed": "true"},
        files={"file": ("solution.png", buffer.tobytes(), "image/png")},
    )
    assert uploaded.status_code == 200
    upload_data = uploaded.json()
    assert upload_data["confirmed"] is False
    assert upload_data["lines"][0]["latex"] == "x+1"

    unconfirmed_submission = client.post(
        "/api/v1/assessments/answer",
        headers=headers,
        json={
            "assessment_id": assessment_id,
            "question_id": question["id"],
            "response": load_questions()[0]["answer"],
            "working_upload_ids": [upload_data["id"]],
        },
    )
    assert unconfirmed_submission.status_code == 409

    corrected_lines = upload_data["lines"]
    corrected_lines[0]["latex"] = "x+2"
    confirmed = client.put(
        f"{upload_url}/{upload_data['id']}/confirm",
        headers=headers,
        json={"lines": corrected_lines},
    )
    assert confirmed.status_code == 200
    assert confirmed.json()["confirmed"] is True
    assert confirmed.json()["lines"][0]["confirmed"] is True

    expected_answers = {item["id"]: item["answer"] for item in load_questions()}
    current_question = question
    first_answer = True
    while True:
        answer = client.post(
            "/api/v1/assessments/answer",
            headers=headers,
            json={
                "assessment_id": assessment_id,
                "question_id": current_question["id"],
                "response": expected_answers[current_question["id"]],
                "working_upload_ids": [upload_data["id"]] if first_answer else [],
            },
        )
        assert answer.status_code == 200
        data = answer.json()
        if data["complete"]:
            break
        current_question = data["question"]
        first_answer = False

    result = client.get(
        f"/api/v1/assessments/results/{assessment_id}",
        headers=headers,
    )
    assert result.status_code == 200

    with SessionLocal() as db:
        saved_upload = (
            db.query(AssessmentWorkingUpload)
            .filter(AssessmentWorkingUpload.id == upload_data["id"])
            .one()
        )
        saved_attempt = (
            db.query(AssessmentAttempt)
            .filter(AssessmentAttempt.id == saved_upload.attempt_id)
            .one()
        )
        assert saved_upload.file_data == buffer.tobytes()
        assert saved_upload.confirmed_lines is not None
        assert saved_attempt.working_text is not None
        assert "x+2" in saved_attempt.working_text

    history = client.get("/api/v1/student/assessments", headers=headers)
    assessment = next(
        item
        for item in history.json()["assessments"]
        if item["assessment_id"] == assessment_id
    )
    question_detail = next(
        item for item in assessment["questions"] if item["question_id"] == question["id"]
    )
    assert question_detail["working_uploads"][0]["confirmed_transcription"] == "x+2"
    original = client.get(
        f"/api/v1/student/assessments/{assessment_id}/working-uploads/"
        f"{upload_data['id']}/file",
        headers=headers,
    )
    assert original.status_code == 200
    assert original.content == buffer.tobytes()

    other_student_headers = create_auth_headers(f"other-working-upload-{uuid4()}@example.test")
    private_file = client.get(
        f"/api/v1/student/assessments/{assessment_id}/working-uploads/"
        f"{upload_data['id']}/file",
        headers=other_student_headers,
    )
    assert private_file.status_code == 404


def test_ocr_scan_accepts_pdf_and_reports_page_number(monkeypatch) -> None:
    headers = create_auth_headers("ocr-pdf@example.test")
    document = fitz.open()
    page = document.new_page(width=400, height=200)
    page.insert_text((40, 100), "x + 1")
    pdf_bytes = document.tobytes()
    document.close()

    class FakeOCRProvider:
        def recognize_line(self, line_image: np.ndarray) -> tuple[str, None]:
            assert line_image.size > 0
            return "x+1", None

    monkeypatch.setattr(
        main_module, "get_ocr_provider", lambda: FakeOCRProvider()
    )

    response = client.post(
        "/api/v1/ocr/scan",
        headers=headers,
        files={"file": ("notes.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "FakeOCRProvider"
    assert "1 PDF page(s)" in data["notice"]
    assert data["lines"][0]["latex"] == "x+1"
    assert data["lines"][0]["bbox"]["page"] == 1
    assert data["lines"][0]["confirmed"] is False


def test_ocr_scan_rejects_pdf_over_page_limit() -> None:
    headers = create_auth_headers("ocr-pdf-limit@example.test")
    document = fitz.open()
    for _ in range(11):
        document.new_page(width=400, height=200)
    pdf_bytes = document.tobytes()
    document.close()

    response = client.post(
        "/api/v1/ocr/scan",
        headers=headers,
        files={"file": ("too-many-pages.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 413
    assert "upload at most 10 pages" in response.json()["detail"]


def test_ocr_scan_rejects_unreadable_pdf() -> None:
    headers = create_auth_headers("ocr-pdf-invalid@example.test")
    response = client.post(
        "/api/v1/ocr/scan",
        headers=headers,
        files={"file": ("not-a-pdf.pdf", b"not a pdf", "application/pdf")},
    )

    assert response.status_code == 422
    assert "readable PDF" in response.json()["detail"]


def test_ocr_scan_batch_accepts_a_single_pdf(monkeypatch) -> None:
    headers = create_auth_headers("ocr-pdf-batch@example.test")
    document = fitz.open()
    page = document.new_page(width=400, height=200)
    page.insert_text((40, 100), "x + 1")
    pdf_bytes = document.tobytes()
    document.close()

    class FakeOCRProvider:
        def recognize_line(self, line_image: np.ndarray) -> tuple[str, None]:
            assert line_image.size > 0
            return "x+1", None

    monkeypatch.setattr(
        main_module, "get_ocr_provider", lambda: FakeOCRProvider()
    )

    response = client.post(
        "/api/v1/ocr/scan-batch",
        headers=headers,
        files={"files": ("notes.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["pages"] == 1
    assert data["lines"][0]["bbox"]["page"] == 1


def test_ocr_scan_batch_rejects_pdf_mixed_with_images() -> None:
    headers = create_auth_headers("ocr-mixed-batch@example.test")
    document = fitz.open()
    document.new_page(width=400, height=200)
    pdf_bytes = document.tobytes()
    document.close()

    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    encoded, buffer = cv2.imencode(".png", image)
    assert encoded

    response = client.post(
        "/api/v1/ocr/scan-batch",
        headers=headers,
        files=[
            ("files", ("notes.pdf", pdf_bytes, "application/pdf")),
            ("files", ("page.png", buffer.tobytes(), "image/png")),
        ],
    )

    assert response.status_code == 422
    assert "PDF by itself" in response.json()["detail"]


def test_ocr_scan_reports_unavailable_unimumer_service(monkeypatch) -> None:
    headers = create_auth_headers("ocr-service-unavailable@example.test")
    image = np.full((300, 800, 3), 255, dtype=np.uint8)
    cv2.putText(image, "x+1", (150, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 6)
    encoded, buffer = cv2.imencode(".png", image)
    assert encoded

    class UnavailableOCRProvider:
        def recognize_line(self, line_image: np.ndarray) -> tuple[str, None]:
            raise httpx.ConnectError(
                "connection refused",
                request=httpx.Request("POST", "http://127.0.0.1:8002/recognize"),
            )

    monkeypatch.setattr(
        main_module,
        "get_ocr_provider",
        lambda: UnavailableOCRProvider(),
    )

    response = client.post(
        "/api/v1/ocr/scan",
        headers=headers,
        files={"file": ("solution.png", buffer.tobytes(), "image/png")},
    )

    assert response.status_code == 503
    assert "Check UNIMUMER_OCR_URL" in response.json()["detail"]


def test_step_verification_is_conservative_and_reports_first_invalid() -> None:
    headers = create_auth_headers("ocr-verify@example.test")
    response = client.post(
        "/api/v1/steps/verify",
        headers=headers,
        json={
            "lines": [
                {
                    "line_id": "line-1",
                    "latex": "x+1",
                    "confidence": 0.9,
                    "confirmed": True,
                    "bbox": {"x": 0, "y": 0, "width": 10, "height": 10},
                },
                {
                    "line_id": "line-2",
                    "latex": "x+1",
                    "confidence": 0.9,
                    "confirmed": True,
                    "bbox": {"x": 0, "y": 10, "width": 10, "height": 10},
                },
                {
                    "line_id": "line-3",
                    "latex": "x+2",
                    "confidence": 0.9,
                    "confirmed": True,
                    "bbox": {"x": 0, "y": 20, "width": 10, "height": 10},
                },
                {
                    "line_id": "line-4",
                    "latex": "x+3",
                    "confidence": 0.99,
                    "confirmed": False,
                    "bbox": {"x": 0, "y": 30, "width": 10, "height": 10},
                },
                {
                    "line_id": "line-5",
                    "latex": "x+4",
                    "confidence": 0.2,
                    "confirmed": True,
                    "bbox": {"x": 0, "y": 40, "width": 10, "height": 10},
                },
                {
                    "line_id": "line-6",
                    "latex": "\\unknown{x}",
                    "confidence": 0.9,
                    "confirmed": True,
                    "bbox": {"x": 0, "y": 50, "width": 10, "height": 10},
                },
            ]
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["first_invalid_line_id"] == "line-3"
    assert [line["status"] for line in data["lines"]] == [
        "unverifiable",
        "valid",
        "invalid",
        "unverifiable",
        "unverifiable",
        "unverifiable",
    ]


def test_confirmed_ocr_line_can_be_verified_after_manual_review() -> None:
    headers = create_auth_headers(f"ocr-confirmed-low-confidence-{uuid4()}@example.test")
    response = client.post(
        "/api/v1/steps/verify",
        headers=headers,
        json={
            "lines": [
                {
                    "line_id": "line-1",
                    "latex": "x+1",
                    "confidence": 0.9,
                    "confirmed": True,
                    "bbox": {"x": 0, "y": 0, "width": 10, "height": 10},
                },
                {
                    "line_id": "line-2",
                    "latex": "x+1",
                    "confidence": 0.2,
                    "confirmed": True,
                    "bbox": {"x": 0, "y": 10, "width": 10, "height": 10},
                },
            ]
        },
    )

    assert response.status_code == 200
    assert [line["status"] for line in response.json()["lines"]] == [
        "unverifiable",
        "valid",
    ]


def test_demo_endpoints_are_isolated_and_resettable() -> None:
    student = client.get("/api/v1/demo/student")
    teacher = client.get("/api/v1/demo/teacher")
    reset = client.post("/api/v1/demo/reset")

    assert student.status_code == 200
    assert student.json()["demonstration"] is True
    assert teacher.status_code == 200
    assert teacher.json()["demonstration"] is True
    assert reset.status_code == 200
    assert reset.json() == {"reset": True, "demonstration": True}


def test_teacher_dashboard_requires_teacher_role() -> None:
    email = "student-role-check@example.test"
    registration = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Role Check",
            "email": email,
            "password": "safe-demo-password",
            "role": "student",
        },
    )
    if registration.status_code == 409:
        registration = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": "safe-demo-password"},
        )
    token = registration.json()["access_token"]
    response = client.get(
        "/api/v1/teacher/dashboard",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 403


def test_teacher_dashboard_returns_registered_summary() -> None:
    email = "teacher-mathmitra@example.test"
    registration = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Demo Teacher",
            "email": email,
            "password": "safe-demo-password",
            "role": "teacher",
        },
    )
    if registration.status_code == 409:
        registration = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": "safe-demo-password"},
        )

    assert registration.status_code == 200
    token = registration.json()["access_token"]
    response = client.get(
        "/api/v1/teacher/dashboard",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    assert response.json()["demonstration"] is False


def test_linear_equation_content_and_assessment_exist() -> None:
    concepts = client.get("/api/v1/curriculum/concepts")
    assert concepts.status_code == 200
    ids = {item["id"] for item in concepts.json()["concepts"]}
    assert "linear-equations" in ids

    started = client.post(
        "/api/v1/assessments/start",
        json={"concept_id": "linear-equations"},
    )
    assert started.status_code == 200
    assert started.json()["question"]["id"] == "alg-003"


def test_teacher_class_create_list_and_student_enrollment() -> None:
    teacher_email = "class-teacher@example.test"
    student_email = "class-student@example.test"

    teacher_registration = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Class Teacher",
            "email": teacher_email,
            "password": "safe-demo-password",
            "role": "teacher",
        },
    )
    if teacher_registration.status_code == 409:
        teacher_registration = client.post(
            "/api/v1/auth/login",
            json={"email": teacher_email, "password": "safe-demo-password"},
        )
    teacher_token = teacher_registration.json()["access_token"]
    teacher_headers = {"Authorization": f"Bearer {teacher_token}"}

    student_registration = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Class Student",
            "email": student_email,
            "password": "safe-demo-password",
            "role": "student",
        },
    )
    if student_registration.status_code == 409:
        student_registration = client.post(
            "/api/v1/auth/login",
            json={"email": student_email, "password": "safe-demo-password"},
        )
    assert student_registration.status_code == 200

    created = client.post(
        "/api/v1/teacher/classes",
        json={
            "name": "Algebra 8A",
            "curriculum_profile_id": "in-ncert-cbse",
            "grade_or_level": "middle",
        },
        headers=teacher_headers,
    )
    assert created.status_code == 200
    class_id = created.json()["id"]

    listed = client.get("/api/v1/teacher/classes", headers=teacher_headers)
    assert listed.status_code == 200
    assert any(item["id"] == class_id for item in listed.json())

    enrolled = client.post(
        f"/api/v1/teacher/classes/{class_id}/students",
        json={"student_email": student_email},
        headers=teacher_headers,
    )
    assert enrolled.status_code == 200
    assert enrolled.json()["enrolled"] is True


def test_international_concept_mappings_are_labeled_prototype() -> None:
    response = client.get("/api/v1/curriculum/mappings")
    assert response.status_code == 200
    mapping = next(
        item
        for item in response.json()["mappings"]
        if item["concept_id"] == "equivalent-fractions"
    )
    assert "international-cambridge" in mapping["profiles"]
    assert mapping["review_status"] == "prototype_mapping"
    assert "official" in mapping["review_note"]


def test_teacher_intervention_requires_teacher_role() -> None:
    email = "intervention-student@example.test"
    registration = client.post(
        "/api/v1/auth/register",
        json={
            "name": "Intervention Student",
            "email": email,
            "password": "safe-demo-password",
            "role": "student",
        },
    )
    if registration.status_code == 409:
        registration = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": "safe-demo-password"},
        )
    token = registration.json()["access_token"]
    response = client.post(
        "/api/v1/teacher/interventions",
        json={
            "class_id": "not-a-class",
            "student_id": registration.json()["user"]["id"],
            "concept_id": "adding-unlike-fractions",
            "recommendation": "Review equivalent fractions.",
        },
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 403


def test_adaptive_learning_path_reports_prerequisites_and_difficulty() -> None:
    headers = create_auth_headers(f"adaptive-{uuid4()}@example.test")
    response = client.get(
        "/api/v1/learning-path/recommend",
        params={"concept_id": "adding-unlike-fractions"},
        headers=headers,
    )
    assert response.status_code == 200
    data = response.json()
    assert data["recommended_difficulty"] in {
        "foundation",
        "application",
        "advanced",
    }
    assert data["mastery_source"] == "assessment evidence"
    assert any(step["concept_id"] == "equivalent-fractions" for step in data["steps"])


def test_persistent_tutor_session_returns_checked_hint() -> None:
    headers = create_auth_headers(f"tutor-{uuid4()}@example.test")
    response = client.post(
        "/api/v1/tutor/session",
        headers=headers,
        json={
            "topic": "linear-equations",
            "message": "Help me solve a linear equation",
            "student_response": "I subtracted the wrong side",
            "misconception": "possible_wrong_operation",
            "hint_level": "nudge",
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["session_id"]
    assert data["hint_level"] == "nudge"

    continued = client.post(
        "/api/v1/tutor/session",
        headers=headers,
        json={
            "topic": "linear-equations",
            "message": "Continue the hint",
            "session_id": data["session_id"],
            "hint_level": "concept_hint",
        },
    )
    assert continued.status_code == 200
    assert continued.json()["session_id"] == data["session_id"]


def test_uploaded_question_tutor_session_records_confidence_and_work(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    headers = create_auth_headers(f"uploaded-question-{uuid4()}@example.test")
    response = client.post(
        "/api/v1/tutor/session",
        headers=headers,
        json={
            "topic": "uploaded-question",
            "message": "A garden is 4 m by 6 m. What is its area?",
            "student_response": "24 square metres",
            "student_work": "4 times 6",
            "confidence_before": 4,
            "hint_level": "nudge",
        },
    )
    assert response.status_code == 200
    assert response.json()["session_id"]
    assert "general-question fallback" in response.json()["uncertainty_notice"]

    with SessionLocal() as db:
        session = db.get(TutorSession, response.json()["session_id"])
        turns = json.loads(session.history)
    student_turn = turns[0]
    assert student_turn["confidence_before"] == 4
    assert student_turn["student_response"] == "24 square metres"
    assert student_turn["student_work"] == "4 times 6"


def test_solution_analysis_returns_conservative_invalid_diagnosis() -> None:
    headers = create_auth_headers(f"solution-{uuid4()}@example.test")
    response = client.post(
        "/api/v1/solutions/analyze",
        headers=headers,
        json={
            "topic": "linear-equations",
            "lines": [
                {
                    "line_id": "line-1",
                    "latex": "2x+3=11",
                    "confidence": 0.95,
                    "bbox": {"x": 0, "y": 0, "width": 100, "height": 20},
                    "confirmed": True,
                },
                {
                    "line_id": "line-2",
                    "latex": "2x=14",
                    "confidence": 0.95,
                    "bbox": {"x": 0, "y": 20, "width": 100, "height": 20},
                    "confirmed": True,
                },
            ],
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "invalid"
    assert data["first_invalid_line_id"] == "line-2"
    assert data["hypotheses"]
    assert len(data["line_analyses"]) == 2
    assert data["line_analyses"][0]["line_id"] == "line-1"
    assert data["line_analyses"][1]["line_id"] == "line-2"
    assert data["line_analyses"][1]["status"] == "invalid"
    assert data["line_analyses"][1]["ai_hint"]


def test_concept_graph_and_revision_plan_are_available() -> None:
    headers = create_auth_headers(f"graph-{uuid4()}@example.test")
    graph = client.get("/api/v1/curriculum/graph")
    assert graph.status_code == 200
    assert graph.json()["nodes"]
    assert graph.json()["edges"]

    revision = client.get(
        "/api/v1/student/revision-plan",
        headers=headers,
    )
    assert revision.status_code == 200
    assert isinstance(revision.json()["entries"], list)


def test_teacher_intervention_status_and_student_detail_are_scoped() -> None:
    teacher_headers = create_auth_headers(f"teacher-{uuid4()}@example.test", "teacher")
    student_headers = create_auth_headers(f"student-{uuid4()}@example.test")
    student_id = client.get("/api/v1/auth/me", headers=student_headers).json()["id"]
    created = client.post(
        "/api/v1/teacher/classes",
        headers=teacher_headers,
        json={"name": "Revision class", "grade_or_level": "middle"},
    )
    class_id = created.json()["id"]
    student_email = client.get("/api/v1/auth/me", headers=student_headers).json()["email"]
    assert client.post(
        f"/api/v1/teacher/classes/{class_id}/students",
        headers=teacher_headers,
        json={"student_email": student_email},
    ).status_code == 200

    intervention = client.post(
        "/api/v1/teacher/interventions",
        headers=teacher_headers,
        json={
            "class_id": class_id,
            "student_id": student_id,
            "concept_id": "equivalent-fractions",
            "recommendation": "Review equivalent fractions.",
        },
    )
    assert intervention.status_code == 200
    intervention_id = intervention.json()["id"]

    updated = client.patch(
        f"/api/v1/teacher/interventions/{intervention_id}",
        headers=teacher_headers,
        json={"status": "in_progress"},
    )
    assert updated.status_code == 200
    assert updated.json()["status"] == "in_progress"

    listed = client.get("/api/v1/teacher/interventions", headers=teacher_headers)
    assert listed.status_code == 200
    assert any(item["id"] == intervention_id for item in listed.json())

    detail = client.get(
        f"/api/v1/teacher/classes/{class_id}/students/{student_id}",
        headers=teacher_headers,
    )
    assert detail.status_code == 200
    assert detail.json()["student"]["id"] == student_id
