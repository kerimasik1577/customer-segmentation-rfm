"""Offline checks for RFM, model persistence and historical predictions."""

from io import BytesIO
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd

from src.data import DEFAULT_AS_OF, FEATURES, build_rfm, read_transactions
from src.download import WORKBOOK, download
from src.score import score
from src.train import train
from src.verify_reference import historical_labels

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_transactions.csv"


class RFMTests(unittest.TestCase):
    def test_sales_rules_and_cutoff(self):
        raw = read_transactions(SAMPLE)
        rfm, count = build_rfm(raw)
        self.assertEqual(count, 12)
        self.assertEqual(list(rfm.columns), FEATURES)
        self.assertEqual(len(rfm), 6)
        self.assertEqual(rfm.loc[10001].tolist(), [2, 2, 50])
        self.assertEqual(rfm.loc[10002, "frequency"], 1)
        self.assertEqual(rfm.loc[10005, "monetary"], 44)
        later, _ = build_rfm(raw, "2011-12-13T12:50:00")
        self.assertEqual(later.loc[10001].tolist(), [1, 3, 3050])

    def test_schema_aliases_and_both_excel_sheets(self):
        raw = read_transactions(SAMPLE).rename(
            columns={"invoice": "InvoiceNo", "price": "UnitPrice", "customer id": "CustomerID"}
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.xlsx"
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                raw.iloc[:8].to_excel(writer, sheet_name="One", index=False)
                raw.iloc[8:].to_excel(writer, sheet_name="Two", index=False)
            features, _ = build_rfm(read_transactions(path))
        pd.testing.assert_frame_equal(features, build_rfm(read_transactions(SAMPLE))[0])

    def test_invalid_inputs_fail(self):
        raw = read_transactions(SAMPLE)
        with self.assertRaisesRegex(ValueError, "Missing transaction columns"):
            build_rfm(raw.drop(columns=["invoice"]))
        with self.assertRaisesRegex(ValueError, "No eligible"):
            build_rfm(raw, "2000-01-01")
        with self.assertRaisesRegex(ValueError, "timezone-naive"):
            build_rfm(raw, "2011-12-11T12:50:00Z")
        with self.assertRaisesRegex(ValueError, "finite"):
            build_rfm(raw.assign(price=float("inf")))

    def test_historical_boundary_cases(self):
        samples = np.array([[76, 3, 863], [77, 3, 863], [30, 10, 863], [30, 11, 863]])
        np.testing.assert_array_equal(historical_labels(samples), [3, 2, 3, 1])

    def test_download_extracts_only_named_workbook(self):
        archive = BytesIO()
        payload = b"fixture workbook data"
        with ZipFile(archive, "w") as bundle:
            bundle.writestr(WORKBOOK, payload)
            bundle.writestr("../must-not-extract", b"fixture")
        archive.seek(0)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("src.download.urlopen", return_value=archive),
            patch("src.download.WORKBOOK_SHA256", hashlib.sha256(payload).hexdigest()),
        ):
            path = Path(folder) / "data" / WORKBOOK
            digest = download(path)
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(digest, hashlib.sha256(payload).hexdigest())
            self.assertFalse((path.parent / ".." / "must-not-extract").exists())

    def test_download_rejects_checksum_and_preserves_existing_file(self):
        archive = BytesIO()
        with ZipFile(archive, "w") as bundle:
            bundle.writestr(WORKBOOK, b"unexpected payload")
        archive.seek(0)
        with tempfile.TemporaryDirectory() as folder, patch("src.download.urlopen", return_value=archive):
            path = Path(folder) / WORKBOOK
            path.write_bytes(b"existing file")
            with self.assertRaisesRegex(ValueError, "checksum changed"):
                download(path)
            self.assertEqual(path.read_bytes(), b"existing file")

    def test_train_artifact_and_batch_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            report = train(SAMPLE, out)
            self.assertEqual(report["customers"], 6)
            self.assertEqual(report["selected_k"], 4)
            self.assertEqual(report["as_of"], DEFAULT_AS_OF)
            artifact = out / "rfm_pipeline.joblib"
            model = joblib.load(artifact)["pipeline"]
            self.assertEqual(list(model.named_steps), ["log1p", "scale", "kmeans"])
            result = score(SAMPLE, artifact, DEFAULT_AS_OF)
            np.testing.assert_array_equal(result["cluster"], model.predict(result[FEATURES]))
            self.assertEqual(result["segment"].nunique(), 4)
            self.assertEqual(json.loads((out / "metrics.json").read_text())["customers"], 6)
            self.assertTrue((out / "cluster_profiles.csv").is_file())


if __name__ == "__main__":
    unittest.main()
