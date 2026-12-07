"""
IT-Salary-Predictor: Database Interface Module.

Centralny moduł do zarządzania połączeniem z relacyjną bazą danych PostgreSQL.
Używany przez:
- Inżyniera Danych (ładowanie surowych ofert JSONB),
- Analityka Danych (odczyt surowych rekordów, zapis wyczyszczonej tabeli 'cleaned_offers'),
- Inżyniera ML (odczyt tabeli 'cleaned_offers' do treningu regresji),
- Backend FastAPI (odpytywanie statystyk rynkowych do dashboardu).
"""

import ast
from collections import Counter
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("Database")

# Parametry połączenia z PostgreSQL (zmienne środowiskowe lub wartości domyślne z Dockera)
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", 5432))
DB_NAME = os.getenv("DB_NAME", "salary_db")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "postgrespassword")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SQLITE_DB_PATH = PROJECT_ROOT / "data" / "salary_predictor.db"


def get_connection_url() -> str:
    """Zwraca sformatowany URL połączeniowy dla SQLAlchemy."""
    return f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"


def get_engine() -> Engine:
    """Tworzy i zwraca obiekt SQLAlchemy Engine."""
    return create_engine(get_connection_url(), pool_pre_ping=True)


def test_connection() -> bool:
    """Sprawdza, czy baza danych PostgreSQL jest osiągalna."""
    try:
        engine = get_engine()
        with engine.connect() as conn:
            result = conn.execute(text("SELECT 1;")).scalar()
            return result == 1
    except Exception as err:
        logger.warning("Brak połączenia z PostgreSQL (%s:%d): %s", DB_HOST, DB_PORT, err)
        return False


def fetch_raw_offers_df(limit: Optional[int] = None) -> pd.DataFrame:
    """
    Pobiera surowe oferty z tabeli 'raw_offers' jako Pandas DataFrame.
    Jeśli PostgreSQL nie jest uruchomiony, automatycznie wczytuje dane z pliku
    backupu 'data/raw/offers_latest.json'.
    """
    if test_connection():
        logger.info("Odczyt surowych ofert z bazy danych PostgreSQL...")
        query = "SELECT id, portal, external_id, scraped_at, payload FROM raw_offers"
        if limit:
            query += f" LIMIT {limit}"
        
        engine = get_engine()
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
            logger.info("Pobrano %d rekordów z tabeli 'raw_offers'.", len(df))
            return df
    else:
        from pathlib import Path as _Path
        proj_root = _Path(__file__).resolve().parents[2]
        fallback_path = proj_root / "data" / "raw" / "offers_latest.json"
        if not fallback_path.exists():
            fallback_path = _Path("data") / "raw" / "offers_latest.json"
        fallback_path = str(fallback_path)
        logger.info("PostgreSQL niedostępny. Wczytywanie z pliku lokalnego: %s...", fallback_path)
        if os.path.exists(fallback_path):
            with open(fallback_path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
            if limit:
                raw_data = raw_data[:limit]
            df = pd.DataFrame({
                "id": range(1, len(raw_data) + 1),
                "portal": "justjoin.it",
                "external_id": [o.get("slug") or o.get("guid") for o in raw_data],
                "scraped_at": pd.Timestamp.now(),
                "payload": raw_data
            })
            logger.info("Załadowano %d rekordów z pliku lokalnego.", len(df))
            return df
        else:
            raise FileNotFoundError(f"Nie znaleziono pliku {fallback_path} ani bazy danych!")


def save_cleaned_offers_df(df: pd.DataFrame, if_exists: str = "replace") -> int:
    """
    Zapisuje wyczyszczone i znormalizowane dane do tabeli 'cleaned_offers' w PostgreSQL.
    
    :param df: DataFrame przygotowany przez Analityka Danych.
    :param if_exists: Sposób zapisu ('replace' lub 'append').
    :return: Liczba zapisanych rekordów.
    """
    if not test_connection():
        raise ConnectionError("Nie można połączyć się z PostgreSQL. Uruchom kontener: docker compose up -d db")

    logger.info("Zapisywanie %d rekordów do tabeli 'cleaned_offers'...", len(df))
    engine = get_engine()
    
    # Zapis do PostgreSQL
    df.to_sql("cleaned_offers", con=engine, if_exists=if_exists, index=False, chunksize=1000)
    logger.info("Sukces! Tabela 'cleaned_offers' została pomyślnie zaktualizowana.")
    return len(df)


def get_active_engine() -> Tuple[Engine, str]:
    """
    Zwraca aktywny silnik relacyjnej bazy danych: PostgreSQL (jeśli uruchomiony)
    lub automatycznie inicjalizowaną lokalną bazę SQLite (data/salary_predictor.db).
    """
    if test_connection():
        return get_engine(), "PostgreSQL"

    SQLITE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    sqlite_engine = create_engine(f"sqlite:///{SQLITE_DB_PATH}")

    if not inspect(sqlite_engine).has_table("cleaned_offers"):
        csv_path = PROJECT_ROOT / "data" / "processed" / "cleaned_offers.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Brak tabeli 'cleaned_offers' oraz pliku {csv_path} do inicjalizacji SQLite."
            )
        logger.info("Inicjalizacja relacyjnej bazy SQLite (%s) z pliku %s...", SQLITE_DB_PATH, csv_path)
        df_csv = pd.read_csv(csv_path)
        df_csv.to_sql("cleaned_offers", con=sqlite_engine, if_exists="replace", index=False, chunksize=1000)

    return sqlite_engine, "SQLite"


def fetch_cleaned_offers_df() -> pd.DataFrame:
    """Pobiera wyczyszczone dane z tabeli 'cleaned_offers' (PostgreSQL lub SQLite)."""
    engine, db_name = get_active_engine()
    logger.info("Odczyt tabeli 'cleaned_offers' z bazy %s...", db_name)
    with engine.connect() as conn:
        df = pd.read_sql("SELECT * FROM cleaned_offers", conn)
        return df


def query_market_stats_from_db() -> Dict[str, Any]:
    """
    Wykonuje zapytania SQL na tabeli 'cleaned_offers' w aktywnej bazie relacyjnej
    i zwraca zagregowane statystyki rynku IT dla dashboardu.
    """
    engine, db_name = get_active_engine()
    with engine.connect() as conn:
        counts_row = conn.execute(
            text(
                """
                SELECT
                    COUNT(*) AS total_offers,
                    SUM(CASE WHEN target_salary_avg IS NOT NULL THEN 1 ELSE 0 END) AS offers_with_salary,
                    SUM(CASE WHEN target_salary_avg BETWEEN 3500 AND 80000 THEN 1 ELSE 0 END) AS offers_valid_range
                FROM cleaned_offers
                """
            )
        ).mappings().one()

        df_sal = pd.read_sql(
            text(
                """
                SELECT category, seniority, primary_contract_type, workplace_type, target_salary_avg
                FROM cleaned_offers
                WHERE target_salary_avg BETWEEN 3500 AND 80000
                """
            ),
            conn,
        )

        skills_rows = conn.execute(
            text("SELECT skills FROM cleaned_offers WHERE skills IS NOT NULL")
        ).scalars().all()

    total_offers = int(counts_row["total_offers"] or 0)
    offers_with_salary = int(counts_row["offers_with_salary"] or 0)
    offers_valid_range = int(counts_row["offers_valid_range"] or 0)
    hidden_pct = round(((total_offers - offers_with_salary) / total_offers) * 100, 1) if total_offers else 0.0

    def _agg(col: str, order: List[str]) -> Dict[str, Dict[str, Any]]:
        grouped = (
            df_sal.dropna(subset=[col])
            .groupby(col)["target_salary_avg"]
            .agg(["count", "median", "mean"])
        )
        out: Dict[str, Dict[str, Any]] = {}
        for key in order:
            if key in grouped.index:
                row = grouped.loc[key]
                out[key] = {
                    "count": int(row["count"]),
                    "median": round(float(row["median"]), 0),
                    "mean": round(float(row["mean"]), 0),
                }
        return out

    skill_counter: Counter = Counter()
    for val in skills_rows:
        parsed: List[str] = []
        if isinstance(val, list):
            parsed = [str(s).strip() for s in val if str(s).strip()]
        elif isinstance(val, str):
            try:
                res = ast.literal_eval(val)
                if isinstance(res, list):
                    parsed = [str(s).strip() for s in res if str(s).strip()]
            except Exception:
                parsed = [s.strip() for s in val.split(",") if s.strip()]
        skill_counter.update(parsed)

    top_skills = [
        {"skill": name, "count": int(cnt)}
        for name, cnt in skill_counter.most_common(12)
    ]

    cat_grouped = (
        df_sal.dropna(subset=["category"])
        .groupby("category")["target_salary_avg"]
        .agg(["count", "median"])
    )
    cat_grouped = cat_grouped[cat_grouped["count"] >= 30].sort_values("median", ascending=False).head(10)
    by_category = [
        {
            "category": str(cat),
            "count": int(row["count"]),
            "median": round(float(row["median"]), 0),
        }
        for cat, row in cat_grouped.iterrows()
    ]

    return {
        "db_engine": db_name,
        "total_offers": total_offers,
        "offers_with_salary": offers_with_salary,
        "offers_valid_range": offers_valid_range,
        "hidden_salary_pct": hidden_pct,
        "by_seniority": _agg("seniority", ["intern", "junior", "mid", "senior", "manager", "c_level"]),
        "by_contract": _agg("primary_contract_type", ["b2b", "uop"]),
        "by_workplace": _agg("workplace_type", ["remote", "hybrid", "office"]),
        "top_skills": top_skills,
        "by_category": by_category,
    }


if __name__ == "__main__":
    print("[*] Test modułu bazy danych:")
    connected = test_connection()
    print(f"    Status połączenia z PostgreSQL: {'POŁĄCZONO' if connected else 'BRAK POŁĄCZENIA'}")
