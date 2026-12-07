"""
IT-Salary-Predictor: REST API Backend (Osoba 3: Inżynier ML).

Serwuje wagi modelu uczenia maszynowego przez interfejs REST API (FastAPI).
Udostępnia endpointy predykcyjne dla kalkulatora stawek oraz metadane dla frontendu.
"""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Dołączenie ścieżki projektu
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

STATIC_DIR = Path(__file__).resolve().parent / "static"

from src.ml.predict import SalaryPredictor
from src.pipeline.db import query_market_stats_from_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("SalaryAPI")

# Globalna instancja predyktora
predictor: Optional[SalaryPredictor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Zarządza cyklem życia aplikacji i załadowaniem wag modelu."""
    global predictor
    logger.info("Inicjalizacja serwisu REST API i ładowanie wag modelu...")
    try:
        predictor = SalaryPredictor()
        logger.info("Model salary_model.joblib załadowany pomyślnie.")
    except Exception as e:
        logger.warning(
            "Nie udało się załadować modelu przy starcie (%s). "
            "Uruchom 'python src/ml/train.py', aby wytrenować wagi.",
            e,
        )
        predictor = None
    yield
    logger.info("Zamykanie serwisu REST API.")


app = FastAPI(
    title="IT-Salary-Predictor API",
    description=(
        "Produkcyjne API predykcji stawek rynkowych w polskiej branży IT "
        "wytrenowane na ofertach pracy z portalu JustJoin.it (Projekt Analiza Danych AGH)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Konfiguracja CORS (umożliwia odpytywanie z aplikacji Vue 3 / Vite)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")



# ============================================================================
# Schematy Pydantic (Request / Response)
# ============================================================================

class SalaryPredictionRequest(BaseModel):
    category: str = Field(
        ...,
        description="Główna kategoria technologiczna (np. 'python', 'java', 'devops', 'data', 'javascript')",
        examples=["python"],
    )
    seniority: str = Field(
        default="mid",
        description="Poziom doświadczenia: 'intern', 'junior', 'mid', 'senior', 'manager', 'c_level'",
        examples=["senior"],
    )
    workplace_type: str = Field(
        default="remote",
        description="Model pracy: 'remote', 'hybrid', 'office'",
        examples=["remote"],
    )
    city: str = Field(
        default="Warszawa",
        description="Lokalizacja biura lub zamieszkania (np. 'Warszawa', 'Kraków', 'Wrocław')",
        examples=["Warszawa"],
    )
    is_remote: Optional[bool] = Field(
        default=None,
        description="Czy praca jest w 100% zdalna (jeśli puste, wyliczane z workplace_type)",
    )
    primary_contract_type: str = Field(
        default="b2b",
        description="Typ umowy: 'b2b' (stawka netto) lub 'uop' (stawka brutto)",
        examples=["b2b"],
    )
    skills: List[str] = Field(
        default=[],
        max_length=10,
        description="Lista technologii i umiejętności kandydata (maksymalnie 10)",
        examples=[["Python", "Docker", "AWS", "FastAPI", "PostgreSQL"]],
    )
    title: Optional[str] = Field(
        default="",
        description="Opcjonalny tytuł stanowiska (np. 'Senior Cloud DevOps Engineer')",
        examples=["Senior Python Backend Developer"],
    )


class SalaryPredictionResponse(BaseModel):
    predicted_salary_monthly: float = Field(..., description="Estymowana średnia stawka miesięczna w PLN")
    salary_range_low: float = Field(..., description="Dolna granica przewidywanych widełek rynkowych")
    salary_range_high: float = Field(..., description="Górna granica przewidywanych widełek rynkowych")
    currency: str = Field(default="PLN", description="Waluta wynagrodzenia")
    contract_type: str = Field(..., description="Forma rozliczenia (B2B / UOP)")
    seniority: str = Field(..., description="Uwzględniony poziom doświadczenia")
    category: str = Field(..., description="Kategoria technologiczna")
    workplace_type: str = Field(..., description="Tryb pracy")
    city: str = Field(..., description="Miasto")
    matched_skills: List[str] = Field(default=[], description="Technologie rozpoznane przez model")
    skills_count: int = Field(..., description="Liczba podanych umiejętności")
    model_used: str = Field(..., description="Nazwa użytego algorytmu")


class BatchPredictionRequest(BaseModel):
    offers: List[SalaryPredictionRequest] = Field(..., description="Lista profili do oszacowania")


class BatchPredictionResponse(BaseModel):
    count: int
    predictions: List[SalaryPredictionResponse]


# ============================================================================
# Endpointy REST API
# ============================================================================

@app.get("/", tags=["UI & Status"])
def root_endpoint(request: Request):
    """
    Dla przeglądarek internetowych serwuje nowoczesny kalkulator stawek (HTML/Tailwind UI).
    Dla zapytań API (Accept: application/json) zwraca status serwisu w formacie JSON.
    """
    accept = request.headers.get("accept", "")
    index_html = STATIC_DIR / "index.html"
    if ("text/html" in accept or "application/json" not in accept) and index_html.exists():
        return FileResponse(index_html, media_type="text/html")

    return JSONResponse(
        {
            "project": "IT-Salary-Predictor API",
            "author_role": "Osoba 3: Inżynier ML",
            "status": "online",
            "model_loaded": predictor.is_loaded if predictor else False,
            "docs_url": "/docs",
            "ui_url": "/",
            "endpoints": {
                "predict": "POST /api/predict",
                "batch_predict": "POST /api/batch-predict",
                "metadata": "GET /api/metadata",
                "metrics": "GET /api/metrics",
                "market_stats": "GET /api/market-stats",
                "health": "GET /health",
            },
        }
    )


@app.get("/api/status", tags=["Status"])
def api_status() -> Dict[str, Any]:
    """Zwraca metadane i status serwisu w JSON."""
    return {
        "project": "IT-Salary-Predictor API",
        "author_role": "Osoba 3: Inżynier ML",
        "status": "online",
        "model_loaded": predictor.is_loaded if predictor else False,
        "docs_url": "/docs",
    }



@app.get("/health", tags=["Status"])
def healthcheck() -> Dict[str, Any]:
    """Endpoint sprawdzający stan zdrowia serwisu."""
    if not predictor or not predictor.is_loaded:
        return {
            "status": "degraded",
            "message": "Model nie został załadowany. Wytrenuj go za pomocą python src/ml/train.py",
        }
    return {"status": "ok", "model": predictor._bundle.get("model_name", "RandomForest")}


@app.get("/api/metadata", tags=["Metadata"])
def get_metadata() -> Dict[str, Any]:
    """Zwraca metadane (kategorie, technologie, miasta) dla komponentów formularza we frontendzie."""
    if not predictor or not predictor.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model nie jest dostępny. Wytrenuj model przed odpytaniem.",
        )
    return predictor.get_metadata()


@app.get("/api/metrics", tags=["Metadata"])
def get_model_metrics() -> Dict[str, Any]:
    """Zwraca metryki jakości modelu (R^2, MAE, RMSE) oraz ważność cech."""
    metrics_path = PROJECT_ROOT / "models" / "metrics.json"
    if metrics_path.exists():
        import json
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    if predictor and predictor.is_loaded:
        return {
            "test_metrics": predictor._metrics,
            "top_features": predictor._bundle.get("top_feature_importances", {}),
        }

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="Brak pliku metryk models/metrics.json.",
    )


@app.get("/api/market-stats", tags=["Database Analytics"])
def get_market_stats() -> Dict[str, Any]:
    """Zwraca zagregowane statystyki rynku IT bezpośrednio z relacyjnej bazy danych (PostgreSQL / SQLite)."""
    try:
        return query_market_stats_from_db()
    except Exception as e:
        logger.exception("Błąd odczytu statystyk z bazy danych: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Błąd zapytania SQL: {str(e)}",
        )


@app.post(
    "/api/predict",
    response_model=SalaryPredictionResponse,
    tags=["Predictions"],
    summary="Prognoza wynagrodzenia dla pojedynczego profilu / oferty",
)
def predict_salary(request: SalaryPredictionRequest) -> SalaryPredictionResponse:
    """
    Przyjmuje profil stanowiska (kategoria, doświadczenie, technologie, miasto, forma umowy)
    i zwraca predykcję średniego wynagrodzenia wraz z przedziałem rynkowym.
    """
    if not predictor or not predictor.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model nie jest załadowany. Uruchom najpierw: python src/ml/train.py",
        )

    try:
        result = predictor.predict_one(
            category=request.category,
            seniority=request.seniority,
            workplace_type=request.workplace_type,
            city=request.city,
            is_remote=request.is_remote,
            primary_contract_type=request.primary_contract_type,
            skills=request.skills,
            title=request.title or "",
        )
        return SalaryPredictionResponse(**result)
    except Exception as e:
        logger.exception("Błąd podczas predykcji stawki: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Błąd obliczania predykcji: {str(e)}",
        )


@app.post(
    "/api/batch-predict",
    response_model=BatchPredictionResponse,
    tags=["Predictions"],
    summary="Wsadowa predykcja dla wielu ofert naraz",
)
def batch_predict(request: BatchPredictionRequest) -> BatchPredictionResponse:
    """Pozwala na jednoczesne oszacowanie stawek dla listy ofert."""
    if not predictor or not predictor.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model nie jest załadowany.",
        )

    results = []
    for offer in request.offers:
        pred = predictor.predict_one(
            category=offer.category,
            seniority=offer.seniority,
            workplace_type=offer.workplace_type,
            city=offer.city,
            is_remote=offer.is_remote,
            primary_contract_type=offer.primary_contract_type,
            skills=offer.skills,
            title=offer.title or "",
        )
        results.append(SalaryPredictionResponse(**pred))

    return BatchPredictionResponse(count=len(results), predictions=results)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.backend.main:app", host="0.0.0.0", port=8000, reload=True)
