from fastapi.testclient import TestClient
import httpx
import io
from uuid import uuid4
import cv2
import fitz
import numpy as np
from sqlalchemy import create_engine, inspect, text
import pytest

from backend.app.database import SessionLocal
from backend.app.models import AssessmentAttempt, MisconceptionPrediction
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


def test_concepts_expose_prerequisite_graph() -> None:
    response = client.get("/api/v1/curriculum/concepts")

    assert response.status_code == 200
    concepts = {concept["id"]: concept for concept in response.json()["concepts"]}
    assert concepts["adding-unlike-fractions"]["prerequisites"] == [
        "fractions-understanding",
        "equivalent-fractions",
    ]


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


def test_diagnostics_and_ocr_require_authentication() -> None:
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
    assert ocr.status_code == 401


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


def test_ocr_scan_reports_unavailable_unimernet_service(monkeypatch) -> None:
    headers = create_auth_headers("ocr-service-unavailable@example.test")
    image = np.full((300, 800, 3), 255, dtype=np.uint8)
    cv2.putText(image, "x+1", (150, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 6)
    encoded, buffer = cv2.imencode(".png", image)
    assert encoded

    class UnavailableOCRProvider:
        def recognize_line(self, line_image: np.ndarray) -> tuple[str, None]:
            raise httpx.ConnectError(
                "connection refused",
                request=httpx.Request("POST", "http://127.0.0.1:8001/recognize"),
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
    assert "Start the local OCR service" in response.json()["detail"]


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
