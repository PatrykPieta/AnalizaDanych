"""
IT-Salary-Predictor: Salary Predictor & Inference Service.

Wczytuje zserializowany model z 'models/salary_model.joblib' i wykonuje szybkie
predykcje stawek wynagrodzeń dla pojedynczych lub wielu ofert.
"""

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "salary_model.joblib"


class SalaryPredictor:
    """Interfejs predykcji stawek rynkowych dla backendu FastAPI."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self._bundle: Optional[Dict[str, Any]] = None
        self._model = None
        self._transformer = None
        self._metrics = {}
        self._mae = 3890.0  # fallback MAE
        self.load()

    def load(self) -> None:
        """Ładuje model i transformator cech z pliku."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Brak zapisanego modelu pod ścieżką: {self.model_path}. "
                "Uruchom najpierw: python src/ml/train.py"
            )

        self._bundle = joblib.load(self.model_path)
        self._model = self._bundle["model"]
        self._transformer = self._bundle["transformer"]
        self._metrics = self._bundle.get("metrics", {})
        self._mae = float(self._metrics.get("mae_pln", 3890.0))

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._transformer is not None

    def get_metadata(self) -> Dict[str, Any]:
        """Zwraca metadane: dostępne kategorie, seniority, miasta i technologie."""
        if not self.is_loaded:
            return {}

        return {
            "model_name": self._bundle.get("model_name", "RandomForest"),
            "categories": self._transformer.categories_,
            "seniorities": ["intern", "junior", "mid", "senior", "manager", "c_level"],
            "workplace_types": self._transformer.workplace_types_,
            "contract_types": ["b2b", "uop"],
            "cities": [
                "Warszawa",
                "Kraków",
                "Wrocław",
                "Trójmiasto (Gdańsk/Gdynia/Sopot)",
                "Poznań",
                "Aglomeracja Śląska (Katowice)",
                "Łódź",
                "Inne",
            ],
            "popular_skills": self._transformer.vocabulary_skills_,
            "metrics": self._metrics,
        }

    def predict_one(
        self,
        category: str,
        seniority: str = "mid",
        workplace_type: str = "remote",
        city: str = "Warszawa",
        is_remote: Optional[bool] = None,
        primary_contract_type: str = "b2b",
        skills: Optional[List[str]] = None,
        title: str = "",
    ) -> Dict[str, Any]:
        """Wykonuje predykcję stawki dla pojedynczego profilu / oferty."""
        if not self.is_loaded:
            raise RuntimeError("Model nie został załadowany.")

        skills = skills or []
        if is_remote is None:
            is_remote = workplace_type.lower() == "remote"

        input_dict = {
            "category": category.lower(),
            "seniority": seniority.lower(),
            "workplace_type": workplace_type.lower(),
            "city": city,
            "is_remote": is_remote,
            "primary_contract_type": primary_contract_type.lower(),
            "skills": skills,
            "skills_count": len(skills),
            "title": title,
        }

        # Transformacja cech
        X = self._transformer.transform_single(input_dict)

        # Predykcja
        if self._bundle.get("use_log_target", True):
            pred_log = self._model.predict(X)[0]
            pred_salary = float(np.expm1(pred_log))
        else:
            pred_salary = float(self._model.predict(X)[0])

        # Zaokrąglenie do 100 PLN (standard rynkowy)
        pred_salary = round(pred_salary, -2)

        # Estymacja widełek rynkowych na bazie błędu MAE
        band_margin = max(self._mae, pred_salary * 0.12)
        range_low = max(3500.0, round(pred_salary - band_margin, -2))
        range_high = round(pred_salary + band_margin, -2)

        # Dopasowane rozpoznane umiejętności
        vocab_lower = {s.lower(): s for s in self._transformer.vocabulary_skills_}
        matched = [vocab_lower[s.lower()] for s in skills if s.lower() in vocab_lower]

        return {
            "predicted_salary_monthly": pred_salary,
            "salary_range_low": range_low,
            "salary_range_high": range_high,
            "currency": "PLN",
            "contract_type": primary_contract_type.upper(),
            "seniority": seniority,
            "category": category,
            "workplace_type": workplace_type,
            "city": city,
            "matched_skills": matched,
            "skills_count": len(skills),
            "model_used": self._bundle.get("model_name", "RandomForest"),
        }
