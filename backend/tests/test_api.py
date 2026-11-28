from fastapi.testclient import TestClient
import httpx
import io
from PIL import Image, ImageDraw, ImageFont

from backend.app.main import app


client = TestClient(app)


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

    answered = client.post(
        "/api/v1/assessments/answer",
        json={
            "assessment_id": assessment_id,
            "question_id": question["id"],
            "response": "1/6",
        },
    )
    assert answered.status_code == 200
    assert answered.json()["correct"] is False
    assert answered.json()["explanation"]

    while not answered.json()["complete"]:
        next_question = answered.json()["question"]
        answered = client.post(
            "/api/v1/assessments/answer",
            json={
                "assessment_id": assessment_id,
                "question_id": next_question["id"],
                "response": next_question["options"][0],
            },
        )
        assert answered.status_code == 200

    results = client.get(f"/api/v1/assessments/results/{assessment_id}")
    assert results.status_code == 200
    assert results.json()["concept_id"] == "adding-unlike-fractions"
    assert results.json()["total"] >= 2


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
    response = client.post(
        "/api/v1/diagnostics/predict",
        json={
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
            "question_id": "frac-004",
            "expected_answer": "3/4",
            "student_response": "1/6",
            "evidence_quality": "low",
        },
    )
    assert response.status_code == 200
    assert response.json()["uncertainty_status"] == "insufficient_evidence"
    assert "prerequisite" in response.json()["suggested_next_diagnostic_step"].lower()


def test_misconception_prediction_handles_correct_answer() -> None:
    response = client.post(
        "/api/v1/diagnostics/predict",
        json={
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
            "question_id": "frac-004",
            "expected_answer": "3/4",
            "student_response": "3/4",
            "evidence_quality": "high",
        },
    )
    assert response.status_code == 422


def test_misconception_model_returns_uncertainty_status() -> None:
    response = client.post(
        "/api/v1/diagnostics/predict",
        json={
            "educational_level": "middle",
            "curriculum_profile": "in-ncert-cbse",
            "topic": "adding-unlike-fractions",
            "question_id": "frac-004",
            "expected_answer": "3/4",
            "student_response": "1/6",
            "evidence_quality": "medium",
        },
    )
    assert response.status_code == 200
    assert response.json()["uncertainty_status"] in (
        "low_uncertainty",
        "uncertain",
    )
    assert 0.0 <= response.json()["confidence"] <= 1.0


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
    assert "3/4" in response.json()["answer"]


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
    response = client.post(
        "/api/v1/ocr/check",
        files={"file": ("solution.txt", b"3/4", "text/plain")},
        data={"question_id": "frac-004"},
    )
    assert response.status_code == 415


def test_ocr_extracts_fraction_from_generated_image() -> None:
    image = Image.new("RGB", (800, 300), "white")
    drawing = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 140)
    except OSError:
        font = ImageFont.load_default()
    drawing.text((250, 70), "3/4", fill="black", font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    response = client.post(
        "/api/v1/ocr/check",
        files={"file": ("solution.png", buffer.getvalue(), "image/png")},
        data={"question_id": "frac-004"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["matches_expected"] is True
    assert data["expected_answer"] == "3/4"
    assert data["uncertainty_status"] in (
        "low_uncertainty",
        "uncertain",
        "insufficient_evidence",
    )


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
            "student_id": registration.json()["user"]["id"],
            "concept_id": "adding-unlike-fractions",
            "recommendation": "Review equivalent fractions.",
        },
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 403
