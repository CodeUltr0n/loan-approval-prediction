"""Tests for Loan Approval Prediction pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from loan_approval.pipeline import run_loan_pipeline  # noqa: E402
from loan_approval.preprocessing import (  # noqa: E402
    apply_engineered_features,
    load_loan_data,
    prepare_features_and_target,
    split_loan_dataset,
)

DATA_PATH = REPO_ROOT / "data" / "loan_approval_data.csv"


class TestLoanApprovalPipeline(unittest.TestCase):
    def test_schema_and_feature_engineering(self) -> None:
        df = load_loan_data(DATA_PATH)
        self.assertEqual(len(df), 1000)
        X, y = prepare_features_and_target(df)
        self.assertEqual(len(X), 950)
        self.assertEqual(set(y.unique()), {0, 1})
        X_train, X_test, _, _ = split_loan_dataset(X, y)
        X_train_eng, X_test_eng, _ = apply_engineered_features(X_train, X_test)
        self.assertIn("DTI_Ratio_sq", X_train_eng.columns)
        self.assertIn("Applicant_Income_LOG", X_test_eng.columns)

    def test_end_to_end_benchmark_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            res = run_loan_pipeline(DATA_PATH, output_dir=out_dir, save_outputs=True)
            self.assertEqual(len(res.evaluations), 8)
            self.assertGreater(res.best_model.accuracy, 0.85)
            self.assertGreater(res.best_model.roc_auc, 0.90)
            for name in (
                "model_benchmark.csv",
                "metrics.json",
                "figures/credit_score_and_dti_drivers.png",
                "figures/model_comparison.png",
                "figures/best_model_confusion_and_roc.png",
            ):
                self.assertTrue((out_dir / name).is_file(), f"Missing {name}")


if __name__ == "__main__":
    unittest.main()
