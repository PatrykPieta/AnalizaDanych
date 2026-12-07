"""
IT-Salary-Predictor: Model Training & Evaluation Pipeline (Osoba 3: Inżynier ML).

Uczenie modeli regresji (Ridge, Random Forest, XGBoost) do predykcji stawek rynkowych.
Oblicza metryki (R^2, RMSE, MAE, MAPE), wyznacza ważność cech i zapisuje optymalny
model do pliku 'models/salary_model.joblib' wraz z metrykami w 'models/metrics.json'.
"""

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    median_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from xgboost import XGBRegressor

# Dołączenie ścieżki projektu
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.ml.feature_engineering import SalaryFeatureTransformer
from src.pipeline.db import fetch_cleaned_offers_df

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ML_Training")


def load_and_filter_data(
    csv_path: Path,
    min_salary: float = 3500.0,
    max_salary: float = 80000.0,
) -> pd.DataFrame:
    """Ładuje dane z relacyjnej bazy danych (lub fallback CSV) i filtruje anomalie."""
    try:
        df = fetch_cleaned_offers_df()
        logger.info("Załadowano zbiór danych z relacyjnej bazy danych (%d wierszy)", len(df))
    except Exception as err:
        logger.warning("Odczyt z bazy nieudany (%s) — ładowanie z CSV: %s", err, csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Nie znaleziono pliku danych: {csv_path}")
        df = pd.read_csv(csv_path)

    initial_len = len(df)

    # Filtrowanie ofert z zarobkami
    df_valid = df[df["target_salary_avg"].notna()].copy()
    logger.info("Liczba ofert z zarobkami: %d / %d", len(df_valid), initial_len)

    # Usunięcie stawek godzinowych (< 3500) i rocznych/skrajnych (> 80000)
    df_clean = df_valid[
        (df_valid["target_salary_avg"] >= min_salary)
        & (df_valid["target_salary_avg"] <= max_salary)
    ].copy()

    logger.info(
        "Po odcięciu anomalii [%.0f - %.0f PLN]: %d rekordów (odrzucono %d)",
        min_salary,
        max_salary,
        len(df_clean),
        len(df_valid) - len(df_clean),
    )
    return df_clean


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Oblicza zestaw metryk ewaluacyjnych regresji."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    medae = float(median_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(mean_absolute_percentage_error(y_true, y_pred)) * 100.0

    return {
        "r2_score": round(r2, 4),
        "rmse_pln": round(rmse, 2),
        "mae_pln": round(mae, 2),
        "median_ae_pln": round(medae, 2),
        "mape_pct": round(mape, 2),
    }


def train_and_compare_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> Tuple[Dict[str, Any], str]:
    """Trenuje Ridge, Random Forest oraz XGBoost i porównuje ich wyniki."""
    models: Dict[str, Any] = {
        "Ridge": Ridge(alpha=1.0, random_state=42),
        "RandomForest": RandomForestRegressor(
            n_estimators=180,
            max_depth=16,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=220,
            learning_rate=0.06,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
        ),
    }

    results: Dict[str, Any] = {}
    best_model_name = ""
    best_r2 = -1.0

    print("\n" + "=" * 70)
    print("   PORÓWNANIE MODELI REGRESJI NA ZBIORZE TESTOWYM (20%)")
    print("=" * 70)
    print(f"{'Model':<15} | {'R^2':<8} | {'MAE (PLN)':<11} | {'RMSE (PLN)':<11} | {'MAPE (%)':<9}")
    print("-" * 70)

    for name, model in models.items():
        # Uczenie na log1p targetu zapobiega ujemnym predykcjom i stabilizuje wariancję
        y_train_log = np.log1p(y_train)
        model.fit(X_train, y_train_log)

        # Predykcja i powrót ze skali logarytmicznej
        y_pred_log = model.predict(X_test)
        y_pred = np.expm1(y_pred_log)

        metrics = evaluate_predictions(y_test, y_pred)
        results[name] = {
            "model_obj": model,
            "metrics": metrics,
        }

        print(
            f"{name:<15} | {metrics['r2_score']:<8.4f} | "
            f"{metrics['mae_pln']:<11.2f} | {metrics['rmse_pln']:<11.2f} | "
            f"{metrics['mape_pct']:<9.2f}%"
        )

        if metrics["r2_score"] > best_r2:
            best_r2 = metrics["r2_score"]
            best_model_name = name

    print("=" * 70)
    print(f"-> Najlepszy model: {best_model_name} (R^2 = {best_r2:.4f})\n")
    return results, best_model_name


def extract_feature_importances(
    model: Any,
    feature_names: list,
    top_n: int = 20,
) -> Dict[str, float]:
    """Zwraca słownik najważniejszych cech modelu."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
    else:
        return {}

    feat_series = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    top = feat_series.head(top_n)
    return {k: round(float(v), 5) for k, v in top.items()}


def run_training_pipeline(
    data_path: str = "data/processed/cleaned_offers.csv",
    output_model_path: str = "models/salary_model.joblib",
    output_metrics_path: str = "models/metrics.json",
    top_n_skills: int = 60,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Główna funkcja orkiestrująca potok treningowy ML."""
    csv_file = PROJECT_ROOT / data_path
    df_clean = load_and_filter_data(csv_file)

    # 1. Feature Engineering (dopasowanie na całym zróżnicowanym korpusie umiejętności)
    transformer = SalaryFeatureTransformer(top_n_skills=top_n_skills)
    transformer.fit(df_clean)

    # 2. Przygotowanie X i y
    X = transformer.transform(df_clean)
    y = df_clean["target_salary_avg"].values

    # 3. Podział Train / Test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info(
        "Zbiór treningowy: %d próbek, Zbiór testowy: %d próbek, Liczba cech: %d",
        X_train.shape[0],
        X_test.shape[0],
        X_train.shape[1],
    )

    # 4. Trening i porównanie modeli
    results, best_model_name = train_and_compare_models(X_train, y_train, X_test, y_test)
    best_entry = results[best_model_name]
    best_model = best_entry["model_obj"]
    best_metrics = best_entry["metrics"]

    # 5. 5-Fold Cross Validation dla najlepszego modelu
    logger.info("Wykonywanie 5-krotnej walidacji krzyżowej (CV) dla %s...", best_model_name)
    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    # Walidacja w skali log
    cv_scores = cross_val_score(
        best_model, X, np.log1p(y), cv=kf, scoring="r2", n_jobs=-1
    )
    cv_mean = float(np.mean(cv_scores))
    cv_std = float(np.std(cv_scores))
    logger.info("5-Fold CV R^2: %.4f (+/- %.4f)", cv_mean, cv_std)

    # 6. Ważność cech
    top_importances = extract_feature_importances(best_model, transformer.feature_names_, top_n=20)
    print("\n--- TOP 10 NAJWAŻNIEJSZYCH CECH DLA MODELU ---")
    for feat, imp in list(top_importances.items())[:10]:
        print(f"  {feat:<35}: {imp:.4f}")
    print("----------------------------------------------\n")

    # 7. Paczkowanie modelu do artefaktu joblib
    model_bundle = {
        "model": best_model,
        "model_name": best_model_name,
        "transformer": transformer,
        "feature_names": transformer.feature_names_,
        "use_log_target": True,
        "metrics": best_metrics,
        "cv_r2_mean": round(cv_mean, 4),
        "cv_r2_std": round(cv_std, 4),
        "top_feature_importances": top_importances,
        "metadata": {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": len(transformer.feature_names_),
            "all_compared_models": {k: v["metrics"] for k, v in results.items()},
        },
    }

    model_dir = PROJECT_ROOT / Path(output_model_path).parent
    model_dir.mkdir(parents=True, exist_ok=True)

    out_file = PROJECT_ROOT / output_model_path
    joblib.dump(model_bundle, out_file, compress=3)
    logger.info("Zapisano artefakt modelu do: %s", out_file)

    # 8. Zapis metryk do JSON (dla frontendu / CI / dokumentacji)
    metrics_export = {
        "best_model": best_model_name,
        "test_metrics": best_metrics,
        "cv_r2_5fold": {"mean": round(cv_mean, 4), "std": round(cv_std, 4)},
        "top_features": top_importances,
        "models_benchmarked": {k: v["metrics"] for k, v in results.items()},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    metrics_file = PROJECT_ROOT / output_metrics_path
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics_export, f, indent=2, ensure_ascii=False)
    logger.info("Zapisano metryki do: %s", metrics_file)

    return metrics_export


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trenowanie modelu predykcji zarobków IT.")
    parser.add_argument(
        "--data",
        type=str,
        default="data/processed/cleaned_offers.csv",
        help="Ścieżka do wyczyszczonego pliku CSV",
    )
    parser.add_argument(
        "--output-model",
        type=str,
        default="models/salary_model.joblib",
        help="Ścieżka zapisu wytrenowanego modelu",
    )
    args = parser.parse_args()

    run_training_pipeline(data_path=args.data, output_model_path=args.output_model)
