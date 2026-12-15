"""Assign customers to segments using a locally trained, trusted artifact."""

import argparse
import logging
from pathlib import Path

import joblib
import pandas as pd

from src.data import build_rfm, read_transactions


def score(input_path: Path, model_path: Path, as_of: str) -> pd.DataFrame:
    """Apply the original scaler and centers without fitting on new data."""
    bundle = joblib.load(model_path)
    rfm, _ = build_rfm(read_transactions(input_path), as_of)
    labels = bundle["pipeline"].predict(rfm)
    names = bundle["metadata"]["segments_by_cluster"]
    return rfm.assign(cluster=labels, segment=[names[int(label)] for label in labels])


def main() -> None:
    """Export customer-level assignments to an explicitly named local CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("artifacts/rfm_pipeline.joblib"))
    parser.add_argument("--as-of", required=True, help="Timezone-naive snapshot, e.g. 2011-12-11T12:50:00")
    parser.add_argument("--output", type=Path, default=Path("artifacts/customer_segments.csv"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    result = score(args.input, args.model, args.as_of)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output)
    logging.info("Scored %s customers. Saved %s", len(result), args.output)


if __name__ == "__main__":
    main()
