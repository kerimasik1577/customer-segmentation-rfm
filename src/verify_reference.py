"""Compare a fresh training run with saved historical model parameters."""

import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np

from src.data import DEFAULT_AS_OF, build_rfm, read_transactions
from src.reference import (
    HISTORICAL_COUNTS,
    HISTORICAL_SILHOUETTE,
    REFERENCE_CENTERS,
    REFERENCE_MEAN,
    REFERENCE_NAMES,
    REFERENCE_SCALE,
    RETAIL_ROWS,
    RETAIL_SALE_LINES,
)


def historical_labels(features: np.ndarray) -> np.ndarray:
    """Apply the old model without loading executable pickle files."""
    scaled = (np.log1p(features) - REFERENCE_MEAN) / REFERENCE_SCALE
    return ((scaled[:, None, :] - REFERENCE_CENTERS) ** 2).sum(axis=-1).argmin(axis=1)


def verify(input_path: Path, model_path: Path) -> dict:
    """Compare customer assignments irrespective of numerical cluster label."""
    raw = read_transactions(input_path)
    rfm, lines = build_rfm(raw)
    if (len(raw), lines) != (RETAIL_ROWS, RETAIL_SALE_LINES):
        raise ValueError(f"Unexpected historical row counts: {len(raw):,} raw, {lines:,} eligible.")
    bundle = joblib.load(model_path)
    meta = bundle["metadata"]
    with input_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if meta["input_sha256"] != digest:
        raise ValueError("The trained artifact must come from this input file.")
    if meta["as_of"] != DEFAULT_AS_OF:
        raise ValueError("Train with the canonical snapshot before checking historical parity.")
    expected = historical_labels(rfm.to_numpy())
    counts = np.bincount(expected, minlength=4).tolist()
    if counts != HISTORICAL_COUNTS:
        raise ValueError(f"Historical segment counts differ: {counts}")
    actual = bundle["pipeline"].predict(rfm)
    names = meta["segments_by_cluster"]
    same = sum(REFERENCE_NAMES[a] == names[b] for a, b in zip(expected, actual, strict=True))
    score = next(row["silhouette"] for row in meta["training_diagnostics"] if row["k"] == 4)
    if same != len(rfm) or abs(score - HISTORICAL_SILHOUETTE) > 0.00005:
        raise ValueError(f"Parity check failed: {same:,}/{len(rfm):,} segments matched, silhouette {score:.6f}.")
    return {"matching_assignments": same, "customers": len(rfm), "silhouette": score, "counts": counts}


def main() -> None:
    """Run parity against the full official input and your own trained model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/online_retail_II.xlsx"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/rfm_pipeline.joblib"))
    args = parser.parse_args()
    print(verify(args.input, args.model))


if __name__ == "__main__":
    main()
