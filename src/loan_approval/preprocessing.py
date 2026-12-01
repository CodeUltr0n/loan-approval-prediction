"""Data loading, schema validation, and leak-free preprocessing pipelines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .config import (
    EDUCATION_ORDER,
    ID_COLUMN,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_EDUCATION_COLUMN,
    RANDOM_STATE,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    TARGET_MAPPING,
    TEST_SIZE,
)


def load_loan_data(csv_path: str | Path) -> pd.DataFrame:
    """Load loan applicant dataset and validate required schema."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Loan dataset not found: {path}")

    df = pd.read_csv(path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    if df.empty:
        raise ValueError("Loan dataset is empty.")
    return df


def prepare_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Drop unlabeled target rows and return clean applicant features and target."""
    work = df.dropna(subset=[TARGET_COLUMN]).drop(columns=[ID_COLUMN]).copy()
    y = work[TARGET_COLUMN].map(TARGET_MAPPING)
    if y.isna().any():
        raise ValueError("Unexpected target labels outside {'No', 'Yes'}.")
    return work.drop(columns=[TARGET_COLUMN]).copy(), y.astype(int)


def apply_engineered_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Apply nonlinear feature transforms using training-set medians only."""
    train_out = X_train.copy()
    test_out = X_test.copy()
    for col in ("DTI_Ratio", "Credit_Score", "Applicant_Income"):
        median_val = train_out[col].median()
        train_out[col] = train_out[col].fillna(median_val)
        test_out[col] = test_out[col].fillna(median_val)

    for frame in (train_out, test_out):
        frame["DTI_Ratio_sq"] = frame["DTI_Ratio"] ** 2
        frame["Credit_Score_sq"] = frame["Credit_Score"] ** 2
        frame["Applicant_Income_LOG"] = np.log1p(
            frame["Applicant_Income"].clip(lower=0)
        )

    drop_cols = ["Credit_Score", "DTI_Ratio", "Applicant_Income"]
    train_out = train_out.drop(columns=drop_cols)
    test_out = test_out.drop(columns=drop_cols)
    num_cols = [c for c in NUMERIC_FEATURES if c not in drop_cols] + [
        "DTI_Ratio_sq",
        "Credit_Score_sq",
        "Applicant_Income_LOG",
    ]
    return train_out, test_out, num_cols


def build_preprocessor(numeric_cols: list[str]) -> ColumnTransformer:
    """Build ColumnTransformer with train-only imputation, encoding, and scaling."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )
    ordinal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[list(EDUCATION_ORDER)],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    nominal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("edu", ordinal_pipe, [ORDINAL_EDUCATION_COLUMN]),
            ("nom", nominal_pipe, list(NOMINAL_FEATURES)),
        ]
    )


def split_loan_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create stratified train/test split for balanced evaluation."""
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
