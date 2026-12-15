"""Fit one reusable log/scaler/K-Means pipeline and export its audit report."""

import argparse
import hashlib
from itertools import permutations
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version, config_context
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from src.data import DEFAULT_AS_OF, FEATURES, build_rfm, read_transactions
from src.reference import REFERENCE_CENTERS, REFERENCE_MEAN, REFERENCE_NAMES, REFERENCE_SCALE

SEED = 42
K = 4
N_INIT = 10


def make_pipeline(k: int = K) -> Pipeline:
    """Preserve the notebook's transform order and K-Means parameters."""
    return Pipeline([
        ("log1p", FunctionTransformer(np.log1p, validate=False, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
        ("kmeans", KMeans(n_clusters=k, random_state=SEED, n_init=N_INIT)),
    ])


def train(input_path: Path, output_dir: Path, as_of: str = DEFAULT_AS_OF) -> dict:
    """Train and export the pipeline, metrics and aggregate cluster profiles."""
    raw = read_transactions(input_path)
    rfm, eligible_lines = build_rfm(raw, as_of)
    unique_profiles = len(rfm.drop_duplicates())
    if unique_profiles < K:
        raise ValueError(f"Training requires at least {K} distinct customer RFM profiles.")
    pipeline = make_pipeline()
    with threadpool_limits(limits=1), config_context(working_memory=64):
        labels = pipeline.fit_predict(rfm)
        transformed = pipeline[:-1].transform(rfm)
        sweep = []
        for k in range(2, min(10, len(rfm) - 1, unique_profiles) + 1):
            model = pipeline.named_steps["kmeans"] if k == K else KMeans(
                n_clusters=k, random_state=SEED, n_init=N_INIT
            ).fit(transformed)
            actual = len(np.unique(model.labels_))
            score = silhouette_score(transformed, model.labels_) if 1 < actual < len(rfm) else None
            sweep.append({"k": k, "inertia": float(model.inertia_), "silhouette": score})
    names = segment_names(pipeline)
    profile = rfm.assign(cluster=labels).groupby("cluster").agg(
        customers=("recency", "size"),
        recency_days_mean=("recency", "mean"),
        recency_days_median=("recency", "median"),
        frequency_mean=("frequency", "mean"),
        frequency_median=("frequency", "median"),
        monetary_gbp_mean=("monetary", "mean"),
        monetary_gbp_median=("monetary", "median"),
        monetary_gbp_sum=("monetary", "sum"),
    )
    profile.insert(0, "segment", profile.index.map(names))
    with input_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {
        "input_sha256": digest,
        "as_of": pd.Timestamp(as_of).isoformat(),
        "window": "all eligible history up to and including as_of",
        "raw_rows": len(raw),
        "eligible_sale_lines": eligible_lines,
        "customers": len(rfm),
        "features": FEATURES,
        "scikit_learn": sklearn_version,
        "selected_k": K,
        "random_seed": SEED,
        "n_init": N_INIT,
        "selected_model_cluster_counts": {str(k): int(v) for k, v in profile["customers"].items()},
        "segments_by_cluster": names,
        "training_diagnostics": sweep,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "metadata": report}, output_dir / "rfm_pipeline.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    profile.to_csv(output_dir / "cluster_profiles.csv", float_format="%.6f")
    return report


def segment_names(pipeline: Pipeline) -> dict[int, str]:
    """Map centers to historical personas one-to-one; don't rely on label IDs."""
    # Refit centers are in a different standardized space on a different dataset.
    scaler = pipeline.named_steps["scale"]
    centers = scaler.inverse_transform(pipeline.named_steps["kmeans"].cluster_centers_)
    comparable = (centers - REFERENCE_MEAN) / REFERENCE_SCALE
    distances = ((comparable[:, None, :] - REFERENCE_CENTERS) ** 2).sum(axis=-1)
    mapping = min(permutations(range(K)), key=lambda ids: sum(distances[i, j] for i, j in enumerate(ids)))
    return {i: REFERENCE_NAMES[j] for i, j in enumerate(mapping)}


def main() -> None:
    """Provide a non-interactive training command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/raw/online_retail_II.xlsx"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--as-of", default=DEFAULT_AS_OF)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    report = train(args.input, args.output, args.as_of)
    logging.info("Trained on %s customers. Artifacts: %s", report["customers"], args.output)


if __name__ == "__main__":
    main()
