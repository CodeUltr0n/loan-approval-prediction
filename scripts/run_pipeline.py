"""CLI entrypoint for Loan Approval Prediction experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from loan_approval.pipeline import run_loan_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Loan Approval Prediction models and save artifacts."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data" / "loan_approval_data.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "outputs",
    )
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    res = run_loan_pipeline(
        data_path=args.data,
        output_dir=args.output_dir,
        save_outputs=not args.no_save,
    )
    print(
        f"Raw rows: {res.dataset_rows} | Labeled rows: {res.labeled_rows} "
        f"| Approval rate: {res.approval_rate_pct}%"
    )
    print(res.summary_table.to_string(index=False))


if __name__ == "__main__":
    main()
