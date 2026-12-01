"""Model training, benchmarking, and evaluation for loan approval prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .config import RANDOM_STATE
from .preprocessing import build_preprocessor


@dataclass(frozen=True)
class ModelEvaluation:
    """Evaluation metrics and predictions for one model/feature-set pair."""

    feature_set: str
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    confusion: np.ndarray
    y_prob: np.ndarray
    pipeline: Pipeline


def _build_classifiers(random_state: int = RANDOM_STATE) -> dict[str, object]:
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, random_state=random_state
        ),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "GaussianNB": GaussianNB(),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=random_state
        ),
    }


def benchmark_feature_set(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numeric_cols: list[str],
    feature_set_name: str,
    random_state: int = RANDOM_STATE,
) -> list[ModelEvaluation]:
    """Train and evaluate all classifiers on one feature engineering configuration."""
    results: list[ModelEvaluation] = []
    for name, clf in _build_classifiers(random_state=random_state).items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_cols)),
                ("classifier", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        results.append(
            ModelEvaluation(
                feature_set=feature_set_name,
                model_name=name,
                accuracy=float(accuracy_score(y_test, y_pred)),
                precision=float(precision_score(y_test, y_pred)),
                recall=float(recall_score(y_test, y_pred)),
                f1=float(f1_score(y_test, y_pred)),
                roc_auc=float(roc_auc_score(y_test, y_prob)),
                confusion=confusion_matrix(y_test, y_pred),
                y_prob=y_prob,
                pipeline=pipe,
            )
        )
    return results
