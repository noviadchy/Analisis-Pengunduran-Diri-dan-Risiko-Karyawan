from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "model" / "attrition_model.joblib"
DEFAULT_META_PATH = BASE_DIR / "model" / "model_metadata.json"

DEFAULT_DROPPED_COLS = ["EmployeeId", "EmployeeCount", "StandardHours", "Over18", "Attrition"]
DEFAULT_OPT_THRESHOLD = 0.20
DEFAULT_STD_THRESHOLD = 0.50


def load_artifacts(
    model_path: Path = DEFAULT_MODEL_PATH,
    meta_path: Path = DEFAULT_META_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Memuat pipeline model joblib beserta metadata JSON jika tersedia."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan di '{model_path}'. "
            "Jalankan seluruh sel pada 'notebook.ipynb' terlebih dahulu untuk membuat model."
        )

    model = joblib.load(model_path)
    metadata: dict[str, Any] = {}
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    return model, metadata


def assign_risk_tier(prob: float) -> str:
    """Mengelompokkan probabilitas attrition sesuai ambang di notebook.ipynb."""
    if prob >= 0.40:
        return "High Risk"
    if prob >= 0.20:
        return "Medium Risk"
    return "Low Risk"


def predict_attrition(
    df_input: pd.DataFrame,
    model_path: Path = DEFAULT_MODEL_PATH,
    meta_path: Path = DEFAULT_META_PATH,
) -> pd.DataFrame:
    """Menghasilkan probabilitas, prediksi default & early-warning, serta Risk_Tier."""
    model, metadata = load_artifacts(model_path=model_path, meta_path=meta_path)

    opt_threshold = float(metadata.get("optimal_threshold", DEFAULT_OPT_THRESHOLD))
    std_threshold = float(metadata.get("default_threshold", DEFAULT_STD_THRESHOLD))

    feature_cols = metadata.get("feature_columns")
    if feature_cols is None and hasattr(model, "feature_names_in_"):
        feature_cols = list(model.feature_names_in_)

    df_features = df_input.copy()
    if feature_cols is not None:
        missing = [c for c in feature_cols if c not in df_features.columns]
        if missing:
            raise ValueError(f"Kolom fitur wajib tidak ditemukan pada input: {missing}")
        df_features = df_features[feature_cols]
    else:
        drop_cols = [c for c in DEFAULT_DROPPED_COLS if c in df_features.columns]
        df_features = df_features.drop(columns=drop_cols)

    probs = model.predict_proba(df_features)[:, 1]

    result = df_input.copy()
    result["Predicted_Attrition_Prob"] = np.round(probs, 4)
    result["Predicted_Attrition_Default_050"] = (probs >= std_threshold).astype(int)
    result["Predicted_Attrition_EarlyWarn"] = (probs >= opt_threshold).astype(int)
    result["Risk_Tier"] = [assign_risk_tier(float(p)) for p in probs]
    return result


def get_sample_employees() -> pd.DataFrame:
    """Dua contoh profil karyawan fiktif (risiko tinggi vs risiko rendah) untuk uji cepat."""
    return pd.DataFrame(
        [
            {
                "EmployeeId": 9001,
                "Age": 24,
                "BusinessTravel": "Travel_Frequently",
                "DailyRate": 380,
                "Department": "Sales",
                "DistanceFromHome": 18,
                "Education": 2,
                "EducationField": "Marketing",
                "EnvironmentSatisfaction": 1,
                "Gender": "Male",
                "HourlyRate": 45,
                "JobInvolvement": 2,
                "JobLevel": 1,
                "JobRole": "Sales Representative",
                "JobSatisfaction": 1,
                "MaritalStatus": "Single",
                "MonthlyIncome": 2400,
                "MonthlyRate": 12000,
                "NumCompaniesWorked": 3,
                "OverTime": "Yes",
                "PercentSalaryHike": 11,
                "PerformanceRating": 3,
                "RelationshipSatisfaction": 2,
                "StockOptionLevel": 0,
                "TotalWorkingYears": 3,
                "TrainingTimesLastYear": 2,
                "WorkLifeBalance": 1,
                "YearsAtCompany": 1,
                "YearsInCurrentRole": 0,
                "YearsSinceLastPromotion": 0,
                "YearsWithCurrManager": 0,
            },
            {
                "EmployeeId": 9002,
                "Age": 41,
                "BusinessTravel": "Travel_Rarely",
                "DailyRate": 1050,
                "Department": "Research & Development",
                "DistanceFromHome": 4,
                "Education": 4,
                "EducationField": "Life Sciences",
                "EnvironmentSatisfaction": 4,
                "Gender": "Female",
                "HourlyRate": 82,
                "JobInvolvement": 4,
                "JobLevel": 3,
                "JobRole": "Research Scientist",
                "JobSatisfaction": 4,
                "MaritalStatus": "Married",
                "MonthlyIncome": 10200,
                "MonthlyRate": 18500,
                "NumCompaniesWorked": 1,
                "OverTime": "No",
                "PercentSalaryHike": 16,
                "PerformanceRating": 3,
                "RelationshipSatisfaction": 4,
                "StockOptionLevel": 2,
                "TotalWorkingYears": 15,
                "TrainingTimesLastYear": 3,
                "WorkLifeBalance": 3,
                "YearsAtCompany": 9,
                "YearsInCurrentRole": 5,
                "YearsSinceLastPromotion": 1,
                "YearsWithCurrManager": 5,
            },
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prediksi risiko Employee Attrition (Jaya Jaya Maju)."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path file model joblib (default: model/attrition_model.joblib).",
    )
    parser.add_argument(
        "--meta",
        type=Path,
        default=DEFAULT_META_PATH,
        help="Path file metadata JSON (default: model/model_metadata.json).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Opsional: path CSV data karyawan untuk prediksi batch.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Opsional: path CSV untuk menyimpan hasil prediksi.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.input is not None:
        if not args.input.exists():
            raise FileNotFoundError(f"File input CSV tidak ditemukan: '{args.input}'")
        df_input = pd.read_csv(args.input)
        print(f"Memuat {len(df_input)} baris dari '{args.input}'...")
    else:
        df_input = get_sample_employees()
        print("Tidak ada --input CSV; menjalankan simulasi pada 2 profil karyawan contoh...")

    df_result = predict_attrition(df_input, model_path=args.model, meta_path=args.meta)

    show_cols = [
        c for c in [
            "EmployeeId", "Department", "JobRole", "OverTime", "MonthlyIncome",
            "Predicted_Attrition_Prob", "Predicted_Attrition_Default_050",
            "Predicted_Attrition_EarlyWarn", "Risk_Tier",
        ]
        if c in df_result.columns
    ]
    print("\n=== HASIL PREDIKSI ATTRITION ===")
    print(df_result[show_cols].to_string(index=False))

    if args.output is not None:
        df_result.to_csv(args.output, index=False)
        print(f"\nHasil prediksi lengkap disimpan ke '{args.output}'.")


if __name__ == "__main__":
    main()
