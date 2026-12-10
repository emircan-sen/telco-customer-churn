"""Data loading, audit, cleaning, stratified split, and leak-free feature engineering."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import DATA_PATH, RANDOM_STATE, TEST_SIZE


def load_raw_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw IBM Telco Customer Churn CSV."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Veri seti bulunamadı: {path}. "
            "Lütfen WA_Fn-UseC_-Telco-Customer-Churn.csv dosyasını data/ klasörüne yerleştirin."
        )
    return pd.read_csv(path)


def audit_raw_data(df: pd.DataFrame) -> Dict[str, object]:
    """Produce a comprehensive audit report of the raw dataset."""
    total_rows, total_cols = df.shape
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df["customerID"].duplicated().sum()) if "customerID" in df.columns else 0

    # Detect explicit NaNs and hidden whitespace-only strings
    blank_total_charges_mask = df["TotalCharges"].astype(str).str.strip() == ""
    blank_total_charges_count = int(blank_total_charges_mask.sum())
    blank_tenures = df.loc[blank_total_charges_mask, "tenure"].value_counts().to_dict()

    # Column types summary
    dtype_records = []
    for col in df.columns:
        raw_dtype = str(df[col].dtype)
        # Normalize pandas 3 'str' display to object/string for clarity
        display_dtype = "object (metin)" if raw_dtype in ("object", "str", "string") else raw_dtype
        null_cnt = int(df[col].isna().sum())
        blank_cnt = int((df[col].astype(str).str.strip() == "").sum()) if raw_dtype in ("object", "str", "string") else 0
        nunique = int(df[col].nunique(dropna=True))
        dtype_records.append({
            "Sutun": col,
            "Veri_Turu": display_dtype,
            "Eksik_NaN": null_cnt,
            "Gizli_Bosluk": blank_cnt,
            "Benzersiz_Deger": nunique,
        })

    churn_counts = df["Churn"].value_counts().to_dict()
    churn_ratios = (df["Churn"].value_counts(normalize=True) * 100).round(2).to_dict()

    num_cols_raw = df.select_dtypes(include=["int64", "float64", "number"]).columns.tolist()
    cat_cols_raw = [c for c in df.columns if c not in num_cols_raw]

    return {
        "total_rows": total_rows,
        "total_cols": total_cols,
        "duplicate_rows": duplicate_rows,
        "duplicate_ids": duplicate_ids,
        "raw_numeric_cols": num_cols_raw,
        "raw_categorical_cols": cat_cols_raw,
        "blank_total_charges_count": blank_total_charges_count,
        "blank_total_charges_tenures": {int(k): int(v) for k, v in blank_tenures.items()},
        "churn_counts": {str(k): int(v) for k, v in churn_counts.items()},
        "churn_ratios_pct": {str(k): float(v) for k, v in churn_ratios.items()},
        "column_summary": dtype_records,
    }


def clean_data(df: pd.DataFrame, keep_customer_id: bool = False) -> pd.DataFrame:
    """Clean the raw Telco Churn dataframe cleanly and deterministically.

    - Converts TotalCharges from string to float64.
    - Imputes the 11 hidden blank TotalCharges values (all have tenure == 0) with 0.0,
      which is mathematically exact (0 months subscribed => $0 total billed) and preserves
      all 7,043 customer records.
    - Encodes Churn: Yes -> 1, No -> 0.
    - Drops customerID unless keep_customer_id=True.
    """
    cleaned = df.copy()
    cleaned["TotalCharges"] = pd.to_numeric(
        cleaned["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    # Domain-exact fix: tenure == 0 rows have 0.0 total charges
    zero_tenure_mask = cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)
    cleaned.loc[zero_tenure_mask, "TotalCharges"] = 0.0

    # Safety fallback if any other NaN ever appears in external data
    if cleaned["TotalCharges"].isna().any():
        cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(
            cleaned["MonthlyCharges"] * cleaned["tenure"]
        )

    cleaned["TotalCharges"] = cleaned["TotalCharges"].astype("float64")
    cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype("int64")
    cleaned["tenure"] = cleaned["tenure"].astype("int64")
    cleaned["MonthlyCharges"] = cleaned["MonthlyCharges"].astype("float64")

    if "Churn" in cleaned.columns:
        if cleaned["Churn"].dtype == object or str(cleaned["Churn"].dtype) in ("str", "string"):
            cleaned["Churn"] = cleaned["Churn"].map({"No": 0, "Yes": 1}).astype("int64")

    if not keep_customer_id and "customerID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["customerID"])

    return cleaned


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Leak-free scikit-learn transformer for domain feature engineering and selection."""

    SERVICE_COLS = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]

    WEAK_COLS = ["gender", "PhoneService"]

    def __init__(self, add_features: bool = True, drop_weak: bool = False):
        self.add_features = add_features
        self.drop_weak = drop_weak

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "TelcoFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if self.add_features:
            # 1. Total active services count
            service_count = np.zeros(len(df), dtype=float)
            for col in self.SERVICE_COLS:
                if col in df.columns:
                    service_count += (df[col] == "Yes").astype(float)
            if "InternetService" in df.columns:
                service_count += (df["InternetService"] != "No").astype(float)
            df["TotalServices"] = service_count

            # 2. Average monthly charge per service
            df["ChargePerService"] = df["MonthlyCharges"] / (df["TotalServices"] + 1.0)

            # 3. Charge-to-tenure ratio (high early bill pressure)
            df["ChargeToTenureRatio"] = df["MonthlyCharges"] / (df["tenure"] + 1.0)

            # 4. Expected vs actual total spend (billing trajectory)
            df["TotalChargeDiff"] = df["TotalCharges"] - (df["MonthlyCharges"] * df["tenure"])

            # 5. Tenure cohort
            df["TenureGroup"] = pd.cut(
                df["tenure"],
                bins=[-1, 12, 24, 48, 72, 1000],
                labels=["0-12_Ay", "13-24_Ay", "25-48_Ay", "49-72_Ay", "72+_Ay"],
            ).astype(str)

            # 6. High-risk combo: Month-to-month + Electronic check
            df["MonthToMonth_ECheck"] = (
                (df["Contract"] == "Month-to-month")
                & (df["PaymentMethod"] == "Electronic check")
            ).astype(int)

            # 7. High-risk combo: Fiber optic without TechSupport/OnlineSecurity
            df["Fiber_NoProtection"] = (
                (df["InternetService"] == "Fiber optic")
                & (df["OnlineSecurity"] != "Yes")
                & (df["TechSupport"] != "Yes")
            ).astype(int)

            # 8. Has any protective add-on
            df["HasSecurityOrSupport"] = (
                (df["OnlineSecurity"] == "Yes") | (df["TechSupport"] == "Yes")
            ).astype(int)

            # 9. Automatic payment flag
            df["IsAutoPayment"] = (
                df["PaymentMethod"].astype(str).str.contains("automatic", case=False, na=False)
            ).astype(int)

            # 10. Contract length in months (ordinal signal)
            contract_map = {"Month-to-month": 1, "One year": 12, "Two year": 24}
            df["ContractMonths"] = df["Contract"].map(contract_map).fillna(1).astype(int)

        if self.drop_weak:
            cols_to_drop = [c for c in self.WEAK_COLS if c in df.columns]
            df = df.drop(columns=cols_to_drop)

        return df


def build_preprocessor(
    X_sample: pd.DataFrame,
    scale_numeric: bool = True,
    drop_first: bool = False,
) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer for numeric & categorical columns."""
    num_cols = X_sample.select_dtypes(include=["number", "bool"]).columns.tolist()
    cat_cols = [c for c in X_sample.columns if c not in num_cols]

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "ohe",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first" if drop_first else None,
                sparse_output=False,
            ),
        ),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_train_test_data(
    path: Path = DATA_PATH,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Load, clean, and create stratified 80/20 Train+Val and Holdout Test split.

    Returns:
        X_train, X_test, y_train, y_test, ids_train, ids_test
    """
    raw = load_raw_data(path)
    df = clean_data(raw, keep_customer_id=True)
    ids = df["customerID"].copy()
    y = df["Churn"].copy()
    X = df.drop(columns=["customerID", "Churn"])

    X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
        X,
        y,
        ids,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
        ids_train.reset_index(drop=True),
        ids_test.reset_index(drop=True),
    )
