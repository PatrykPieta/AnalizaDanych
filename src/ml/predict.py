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
MAX_SKILLS = 10

# Realne połowy szerokości widełek z ofert JustJoin.it wg seniority i typu umowy
BAND_PCT_BY_SENIORITY_CONTRACT: Dict[str, Dict[str, float]] = {
    "intern": {"b2b": 0.08, "uop": 0.08},
    "junior": {"b2b": 0.12, "uop": 0.14},
    "mid": {"b2b": 0.10, "uop": 0.14},
    "senior": {"b2b": 0.10, "uop": 0.14},
    "manager": {"b2b": 0.09, "uop": 0.13},
    "c_level": {"b2b": 0.14, "uop": 0.16},
}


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

    def _raw_predict(self, input_dict: Dict[str, Any]) -> float:
        """Wykonuje surową (niezaokrągloną) predykcję modelu dla słownika wejściowego."""
        X = self._transformer.transform_single(input_dict)
        if self._bundle.get("use_log_target", True):
            pred_log = self._model.predict(X)[0]
            return float(np.expm1(pred_log))
        return float(self._model.predict(X)[0])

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

        raw_skills = skills or []
        seen_skills = set()
        deduped: List[str] = []
        for sk in raw_skills:
            cleaned_sk = str(sk).strip()
            if cleaned_sk and cleaned_sk.lower() not in seen_skills:
                seen_skills.add(cleaned_sk.lower())
                deduped.append(cleaned_sk)
        skills = deduped[:MAX_SKILLS]

        if is_remote is None:
            is_remote = workplace_type.lower() == "remote"

        base_input = {
            "category": category.lower(),
            "seniority": seniority.lower(),
            "workplace_type": workplace_type.lower(),
            "city": city,
            "is_remote": is_remote,
            "primary_contract_type": primary_contract_type.lower(),
            "skills": [],
            "skills_count": 0,
            "title": title,
        }

        base_raw = self._raw_predict(base_input)
        base_salary = round(base_raw, -2)

        vocab_lower = {s.lower(): s for s in self._transformer.vocabulary_skills_}
        top_importances = self._bundle.get("top_feature_importances", {})

        total_skill_bonus = 0.0
        for sk in skills:
            single_input = {**base_input, "skills": [sk], "skills_count": 1}
            raw_lift = self._raw_predict(single_input) - base_raw
            if sk.lower() in vocab_lower:
                canon = vocab_lower[sk.lower()]
                imp = float(top_importances.get(f"skill_{canon}", 0.0))
                floor_bonus = max(200.0, base_raw * 0.012 + imp * base_raw * 10.0)
                cap_bonus = max(floor_bonus, base_raw * 0.08)
                skill_bonus = min(max(raw_lift, floor_bonus), cap_bonus)
            else:
                skill_bonus = max(100.0, base_raw * 0.008)

            delta = max(100.0, round(skill_bonus, -2))
            total_skill_bonus += delta

        pred_salary = float(base_salary + total_skill_bonus)

        # Proporcjonalna estymacja widełek rynkowych wg poziomu doświadczenia i umowy
        sen_key = seniority.lower()
        contract_key = "uop" if primary_contract_type.lower() == "uop" else "b2b"
        pct = BAND_PCT_BY_SENIORITY_CONTRACT.get(sen_key, {}).get(contract_key, 0.12)
        min_margin = 400.0 if sen_key == "intern" else 800.0
        band_margin = min(self._mae, max(min_margin, round(pred_salary * pct, -2)))
        range_low = max(3500.0, round(pred_salary - band_margin, -2))
        range_high = round(pred_salary + band_margin, -2)

        # Dopasowane rozpoznane umiejętności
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
