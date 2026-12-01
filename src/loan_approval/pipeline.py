"""End-to-end loan approval pipeline, visualization export, and reporting."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

from .config import NUMERIC_FEATURES, RANDOM_STATE, TARGET_COLUMN
from .modeling import ModelEvaluation, benchmark_feature_set
from .preprocessing import (
    apply_engineered_features,
    load_loan_data,
    prepare_features_and_target,
    split_loan_dataset,
)


@dataclass(frozen=True)
class LoanPipelineResult:
    """Complete benchmark output for baseline vs engineered feature pipelines."""

    dataset_rows: int
    labeled_rows: int
    approval_rate_pct: float
    evaluations: list[ModelEvaluation]
    best_model: ModelEvaluation
    summary_table: pd.DataFrame


def _plot_model_comparison(summary_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    sns.barplot(
        data=summary_df,
        x="model_name",
        y="accuracy",
        hue="feature_set",
        palette="Set2",
        ax=axes[0],
    )
    axes[0].set_title("Test Accuracy: Baseline vs. Engineered Features")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0.5, 1.0)
    axes[0].tick_params(axis="x", rotation=20)

    sns.barplot(
        data=summary_df,
        x="model_name",
        y="f1",
        hue="feature_set",
        palette="Set2",
        ax=axes[1],
    )
    axes[1].set_title("Test F1 Score (Approved Class)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("F1 Score")
    axes[1].set_ylim(0.4, 1.0)
    axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_confusion_and_roc(
    engineered_evals: list[ModelEvaluation],
    y_test: pd.Series,
    best_model: ModelEvaluation,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    sns.heatmap(
        best_model.confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Rejected (0)", "Approved (1)"],
        yticklabels=["Rejected (0)", "Approved (1)"],
        ax=axes[0],
    )
    axes[0].set_title(
        f"Best Model Confusion Matrix\n({best_model.model_name} - {best_model.feature_set})"
    )
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    for ev in engineered_evals:
        fpr, tpr, _ = roc_curve(y_test, ev.y_prob)
        axes[1].plot(
            fpr, tpr, linewidth=2, label=f"{ev.model_name} (AUC={ev.roc_auc:.3f})"
        )
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.6)
    axes[1].set_title("ROC Curves (Engineered Feature Set)")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _plot_eda_drivers(raw_df: pd.DataFrame, output_path: Path) -> None:
    clean = raw_df.dropna(subset=[TARGET_COLUMN]).copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(
        data=clean,
        x="Credit_Score",
        hue=TARGET_COLUMN,
        bins=20,
        multiple="dodge",
        palette={"No": "#e07a5f", "Yes": "#3d405b"},
        ax=axes[0],
    )
    axes[0].set_title("Credit Score Distribution by Loan Approval")

    sns.boxplot(
        data=clean,
        x=TARGET_COLUMN,
        y="DTI_Ratio",
        hue=TARGET_COLUMN,
        palette={"No": "#e07a5f", "Yes": "#3d405b"},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Debt-to-Income (DTI) Ratio by Loan Approval")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def run_loan_pipeline(
    data_path: str | Path,
    output_dir: str | Path | None = None,
    save_outputs: bool = True,
) -> LoanPipelineResult:
    """Run baseline + engineered feature loan approval experiments."""
    raw_df = load_loan_data(data_path)
    X, y = prepare_features_and_target(raw_df)
    X_train, X_test, y_train, y_test = split_loan_dataset(
        X, y, random_state=RANDOM_STATE
    )

    baseline_evals = benchmark_feature_set(
        X_train,
        X_test,
        y_train,
        y_test,
        list(NUMERIC_FEATURES),
        "baseline",
        random_state=RANDOM_STATE,
    )
    X_train_eng, X_test_eng, eng_num_cols = apply_engineered_features(
        X_train, X_test
    )
    engineered_evals = benchmark_feature_set(
        X_train_eng,
        X_test_eng,
        y_train,
        y_test,
        eng_num_cols,
        "engineered",
        random_state=RANDOM_STATE,
    )
    all_evals = baseline_evals + engineered_evals

    summary_rows = [
        {
            "feature_set": ev.feature_set,
            "model_name": ev.model_name,
            "accuracy": round(ev.accuracy, 4),
            "precision": round(ev.precision, 4),
            "recall": round(ev.recall, 4),
            "f1": round(ev.f1, 4),
            "roc_auc": round(ev.roc_auc, 4),
        }
        for ev in all_evals
    ]
    summary_df = pd.DataFrame(summary_rows).sort_values(
        by=["f1", "roc_auc"], ascending=False
    )
    best_model = max(all_evals, key=lambda ev: (ev.f1, ev.roc_auc))
    approval_rate = float(y.mean() * 100.0)

    result = LoanPipelineResult(
        dataset_rows=len(raw_df),
        labeled_rows=len(y),
        approval_rate_pct=round(approval_rate, 2),
        evaluations=all_evals,
        best_model=best_model,
        summary_table=summary_df,
    )

    if save_outputs and output_dir is not None:
        out_path = Path(output_dir)
        fig_dir = out_path / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        _plot_eda_drivers(raw_df, fig_dir / "credit_score_and_dti_drivers.png")
        _plot_model_comparison(summary_df, fig_dir / "model_comparison.png")
        _plot_confusion_and_roc(
            engineered_evals,
            y_test,
            best_model,
            fig_dir / "best_model_confusion_and_roc.png",
        )
        summary_df.to_csv(out_path / "model_benchmark.csv", index=False)
        payload = {
            "dataset_rows": result.dataset_rows,
            "labeled_rows": result.labeled_rows,
            "approval_rate_pct": result.approval_rate_pct,
            "best_model": {
                "feature_set": best_model.feature_set,
                "model_name": best_model.model_name,
                "accuracy": round(best_model.accuracy, 4),
                "precision": round(best_model.precision, 4),
                "recall": round(best_model.recall, 4),
                "f1": round(best_model.f1, 4),
                "roc_auc": round(best_model.roc_auc, 4),
            },
            "benchmarks": summary_rows,
        }
        (out_path / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    return result
