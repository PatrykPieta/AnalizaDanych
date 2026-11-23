"""
Testy jednostkowe i integracyjne modułu ML oraz REST API (Osoba 3: Inżynier ML).
"""

from pathlib import Path
import sys
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.ml.predict import SalaryPredictor
from src.backend.main import app


@pytest.fixture(scope="module")
def predictor():
    return SalaryPredictor()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


# ============================================================================
# Testy modułu ML (SalaryPredictor)
# ============================================================================

def test_model_loads_successfully(predictor):
    """Sprawdza, czy wagi modelu zostały załadowane."""
    assert predictor.is_loaded
    assert predictor._model is not None
    assert predictor._transformer is not None


def test_predict_seniority_monotonicity(predictor):
    """Sprawdza regułę biznesową: Senior powinien zarabiać więcej niż Junior przy tym samym stosie."""
    junior_res = predictor.predict_one(
        category="python",
        seniority="junior",
        workplace_type="remote",
        city="Warszawa",
        primary_contract_type="b2b",
        skills=["Python", "Git"],
        title="Junior Python Developer",
    )

    senior_res = predictor.predict_one(
        category="python",
        seniority="senior",
        workplace_type="remote",
        city="Warszawa",
        primary_contract_type="b2b",
        skills=["Python", "Git", "Docker", "AWS", "Kubernetes"],
        title="Senior Python Architect",
    )

    pred_junior = junior_res["predicted_salary_monthly"]
    pred_senior = senior_res["predicted_salary_monthly"]

    assert pred_junior > 4000.0, "Zarobki juniora powinny być powyżej płacy minimalnej"
    assert pred_senior > pred_junior, "Senior musi zarabiać więcej niż Junior"
    assert senior_res["salary_range_low"] <= pred_senior <= senior_res["salary_range_high"]


def test_matched_skills_detection(predictor):
    """Sprawdza, czy rozpoznawane są popularne technologie."""
    res = predictor.predict_one(
        category="javascript",
        seniority="mid",
        skills=["React", "TypeScript", "NonExistentTechnologyXYZ"],
    )
    assert "React" in res["matched_skills"]
    assert "TypeScript" in res["matched_skills"]
    assert "NonExistentTechnologyXYZ" not in res["matched_skills"]


# ============================================================================
# Testy REST API (FastAPI)
# ============================================================================

def test_api_root_serves_html_ui(client):
    """Sprawdza, czy strona główna serwuje interfejs graficzny kalkulatora."""
    response = client.get("/")
    assert response.status_code == 200
    assert "IT Salary Predictor" in response.text
    assert "text/html" in response.headers.get("content-type", "")


def test_api_status_json(client):
    """Sprawdza endpoint statusu JSON."""
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert data["project"] == "IT-Salary-Predictor API"
    assert data["status"] == "online"



def test_api_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_api_metadata(client):
    response = client.get("/api/metadata")
    assert response.status_code == 200
    data = response.json()
    assert "categories" in data
    assert "seniorities" in data
    assert "popular_skills" in data
    assert len(data["popular_skills"]) > 10


def test_api_metrics(client):
    response = client.get("/api/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "test_metrics" in data
    assert "r2_score" in data["test_metrics"]
    assert "mae_pln" in data["test_metrics"]


def test_api_predict_endpoint(client):
    payload = {
        "category": "devops",
        "seniority": "senior",
        "workplace_type": "remote",
        "city": "Kraków",
        "primary_contract_type": "b2b",
        "skills": ["Kubernetes", "Docker", "Terraform", "AWS", "CI/CD"],
        "title": "Senior Cloud DevOps Engineer",
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["predicted_salary_monthly"] >= 15000.0
    assert data["currency"] == "PLN"
    assert data["contract_type"] == "B2B"
    assert len(data["matched_skills"]) >= 3


def test_api_batch_predict(client):
    payload = {
        "offers": [
            {"category": "java", "seniority": "junior", "skills": ["Java"]},
            {"category": "java", "seniority": "senior", "skills": ["Java", "Spring Boot", "Kafka"]},
        ]
    }
    response = client.post("/api/batch-predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["count"] == 2
    assert len(data["predictions"]) == 2
    assert data["predictions"][1]["predicted_salary_monthly"] > data["predictions"][0]["predicted_salary_monthly"]


def test_api_validation_error(client):
    """Wysyłanie pustego body powinno skutkować błędem 422."""
    response = client.post("/api/predict", json={})
    assert response.status_code == 422
