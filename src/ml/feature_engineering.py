"""
IT-Salary-Predictor: Feature Engineering & Preprocessing Module.

Odpowiada za transformację wyczyszczonych danych ofertowych do macierzy cech (X)
oraz wektora celu (y), a także za przygotowanie pojedynczych zapytań dla REST API.
"""

import ast
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

# Mapowanie poziomów seniority na wartości porządkowe
SENIORITY_ORDER: Dict[str, int] = {
    "intern": 0,
    "junior": 1,
    "mid": 2,
    "senior": 3,
    "manager": 4,
    "c_level": 5,
    "c-level": 5,
}

# Główne miasta IT w Polsce (pozostałe trafiają do kategorii 'inne')
CANONICAL_CITIES: List[str] = [
    "warszawa",
    "kraków",
    "krakow",
    "wrocław",
    "wroclaw",
    "gdańsk",
    "gdansk",
    "poznań",
    "poznan",
    "katowice",
    "łódź",
    "lodz",
]


def clean_city_name(city: Optional[str]) -> str:
    """Normalizuje nazwę miasta do ujednoliconej formy."""
    if not city or not isinstance(city, str):
        return "inne"
    c = city.strip().lower()
    if "warszaw" in c or "warsaw" in c:
        return "warszawa"
    if "krak" in c:
        return "kraków"
    if "wroc" in c:
        return "wrocław"
    if "gda" in c or "troj" in c or "gdyn" in c or "sopot" in c:
        return "trójmiasto"
    if "pozn" in c:
        return "poznań"
    if "katow" in c or "śląsk" in c or "silesia" in c:
        return "aglomeracja śląska"
    if "łód" in c or "lodz" in c:
        return "łódź"
    return "inne"


def parse_skills_list(skills_val: Any) -> List[str]:
    """Bezpiecznie parsuje pole skills z listy lub reprezentacji tekstowej."""
    if isinstance(skills_val, list):
        return [str(s).strip() for s in skills_val if str(s).strip()]
    if isinstance(skills_val, str):
        try:
            parsed = ast.literal_eval(skills_val)
            if isinstance(parsed, list):
                return [str(s).strip() for s in parsed if str(s).strip()]
        except Exception:
            return [s.strip() for s in skills_val.split(",") if s.strip()]
    return []


def extract_title_features(title: str) -> Dict[str, int]:
    """Ekstraktuje słowa kluczowe z tytułu oferty zwiększające/zmniejszające stawkę."""
    t = str(title).lower() if title else ""
    return {
        "title_has_lead_principal_architect": int(any(w in t for w in ["lead", "principal", "architect", "architekt", "head"])),
        "title_has_fullstack": int("fullstack" in t or "full-stack" in t or "full stack" in t),
        "title_has_devops_cloud": int(any(w in t for w in ["devops", "cloud", "sre", "platform"])),
        "title_has_qa_tester": int(any(w in t for w in ["qa", "tester", "test", "quality"])),
        "title_has_data_ai": int(any(w in t for w in ["data", "ml", "machine learning", "ai", "deep learning", "nlp"])),
    }


class SalaryFeatureTransformer:
    """
    Transformator cech dopasowywany (fit) na zbiorze treningowym
    i używany do transformacji nowych rekordów (transform).
    """

    def __init__(self, top_n_skills: int = 60) -> None:
        self.top_n_skills = top_n_skills
        self.vocabulary_skills_: List[str] = []
        self.categories_: List[str] = []
        self.workplace_types_: List[str] = []
        self.contract_types_: List[str] = []
        self.cities_: List[str] = []
        self.feature_names_: List[str] = []

    def fit(self, df: pd.DataFrame) -> "SalaryFeatureTransformer":
        """Dopasowuje słowniki kategorii i najczęstszych umiejętności."""
        # 1. Zbieranie najczęstszych technologii
        all_skills: List[str] = []
        for s in df["skills"]:
            all_skills.extend(parse_skills_list(s))

        skill_counts = pd.Series(all_skills).value_counts()
        self.vocabulary_skills_ = skill_counts.head(self.top_n_skills).index.tolist()

        # 2. Kategorie
        self.categories_ = sorted(df["category"].dropna().astype(str).unique().tolist())
        self.workplace_types_ = sorted(df["workplace_type"].dropna().astype(str).unique().tolist())
        self.contract_types_ = ["b2b", "uop"]
        self.cities_ = ["warszawa", "kraków", "wrocław", "trójmiasto", "poznań", "aglomeracja śląska", "łódź", "inne"]

        # 3. Zbudowanie listy wszystkich nazw kolumn cech
        names: List[str] = [
            "seniority_ordinal",
            "skills_count",
            "is_remote",
        ]
        # Title keywords
        names.extend([
            "title_has_lead_principal_architect",
            "title_has_fullstack",
            "title_has_devops_cloud",
            "title_has_qa_tester",
            "title_has_data_ai",
        ])
        # One-hot dla category
        for cat in self.categories_:
            names.append(f"cat_{cat}")
        # One-hot dla workplace_type
        for wt in self.workplace_types_:
            names.append(f"workplace_{wt}")
        # One-hot dla primary_contract_type
        for ct in self.contract_types_:
            names.append(f"contract_{ct}")
        # One-hot dla city
        for c in self.cities_:
            names.append(f"city_{c}")
        # Multi-hot dla skills
        for sk in self.vocabulary_skills_:
            names.append(f"skill_{sk}")

        self.feature_names_ = names
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transformuje DataFrame do macierzy cech o stałym schemacie kolumn."""
        records = []
        for _, row in df.iterrows():
            rec: Dict[str, Any] = {}

            # Seniority ordinal
            sen_raw = str(row.get("seniority", "mid")).strip().lower()
            rec["seniority_ordinal"] = SENIORITY_ORDER.get(sen_raw, 2)

            # Skills
            skills_list = parse_skills_list(row.get("skills", []))
            rec["skills_count"] = len(skills_list) if pd.isna(row.get("skills_count")) else float(row.get("skills_count", len(skills_list)))

            # Remote
            is_rem = row.get("is_remote")
            if pd.isna(is_rem) or is_rem is None:
                is_rem = str(row.get("workplace_type", "")).lower() == "remote"
            rec["is_remote"] = 1.0 if bool(is_rem) else 0.0

            # Title keywords
            title = str(row.get("title", ""))
            t_feats = extract_title_features(title)
            rec.update(t_feats)

            # One-hot: category
            row_cat = str(row.get("category", "")).strip()
            for cat in self.categories_:
                rec[f"cat_{cat}"] = 1.0 if row_cat == cat else 0.0

            # One-hot: workplace_type
            row_wt = str(row.get("workplace_type", "remote")).strip()
            for wt in self.workplace_types_:
                rec[f"workplace_{wt}"] = 1.0 if row_wt == wt else 0.0

            # One-hot: primary_contract_type
            row_ct = str(row.get("primary_contract_type", "b2b")).strip().lower()
            if row_ct not in self.contract_types_:
                row_ct = "b2b"
            for ct in self.contract_types_:
                rec[f"contract_{ct}"] = 1.0 if row_ct == ct else 0.0

            # One-hot: city
            row_city = clean_city_name(str(row.get("city", "")))
            for c in self.cities_:
                rec[f"city_{c}"] = 1.0 if row_city == c else 0.0

            # Multi-hot: skills
            skills_normalized_set = {s.lower() for s in skills_list}
            for sk in self.vocabulary_skills_:
                rec[f"skill_{sk}"] = 1.0 if sk.lower() in skills_normalized_set else 0.0

            records.append(rec)

        res_df = pd.DataFrame(records)
        # Gwarancja pełnej zgodności kolejności cech
        for col in self.feature_names_:
            if col not in res_df.columns:
                res_df[col] = 0.0

        return res_df[self.feature_names_]

    def transform_single(self, input_dict: Dict[str, Any]) -> pd.DataFrame:
        """Transformuje pojedynczy słownik z żądania API."""
        return self.transform(pd.DataFrame([input_dict]))
