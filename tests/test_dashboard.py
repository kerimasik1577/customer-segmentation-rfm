"""Regression checks for the demo's local analytics and CSV output."""

from datetime import date
from io import BytesIO
from pathlib import Path
import unittest

import pandas as pd

from src.dashboard import DEMO_DATES, UNSEEN, compare, date_bounds, export_csv, read_csv_upload, snapshot

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "demo_transactions.csv"


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.raw = read_csv_upload(SAMPLE.read_bytes())

    def test_demo_totals_and_transition_matrix(self):
        result = compare(self.raw, *DEMO_DATES)
        self.assertEqual((len(result.before), len(result.after)), (15, 18))
        self.assertEqual(result.transitions["status"].value_counts().to_dict(), {"Unchanged": 10, "Changed": 5, "New": 3})
        self.assertEqual(result.matrix.to_numpy().sum(), 18)
        self.assertEqual(result.matrix.at["Potential / Regulars", "VIP / Champions"], 2)
        self.assertEqual(result.matrix.loc[UNSEEN].sum(), 3)
        self.assertAlmostEqual(result.shares["gross_sales_gbp"].sum(), 15887)
        self.assertAlmostEqual(result.shares["customer_share"].sum(), 1)
        self.assertAlmostEqual(result.shares["gross_sales_share"].sum(), 1)

    def test_cutoff_and_gross_sales(self):
        result = snapshot(self.raw, DEMO_DATES[1])
        # A future purchase, cancellation, return, and anonymous line are not included.
        self.assertEqual(result.at[10004, "monetary"], 34)
        self.assertEqual(result.at[10005, "monetary"], 358)
        self.assertEqual(result.at[10005, "frequency"], 3)
        self.assertEqual(result.at[10003, "monetary"], 4042)

    def test_day_includes_midnight_and_late_invoices(self):
        rows = pd.DataFrame([
            ("A1", 1, 25, "2011-12-11 23:59:59.999999", 1),
            ("A2", 1, 30, "2011-12-12", 1),
        ], columns=["Invoice", "Quantity", "Price", "InvoiceDate", "Customer ID"])
        result = snapshot(rows, DEMO_DATES[1])
        self.assertEqual(result.at[1, "monetary"], 25)
        self.assertEqual(result.at[1, "recency"], 0)

    def test_empty_earlier_snapshot_marks_new(self):
        result = compare(self.raw, date(2009, 1, 1), DEMO_DATES[1])
        self.assertTrue(result.before.empty)
        self.assertTrue(result.transitions["status"].eq("New").all())
        self.assertEqual(result.matrix.loc[UNSEEN].sum(), 18)

    def test_input_errors_and_bounds(self):
        self.assertEqual(date_bounds(self.raw), (date(2010, 3, 30), date(2011, 12, 20)))
        with self.assertRaisesRegex(ValueError, "earlier date"):
            compare(self.raw, DEMO_DATES[1], DEMO_DATES[0])
        with self.assertRaisesRegex(ValueError, "No eligible"):
            compare(self.raw, date(2009, 1, 1), date(2009, 1, 2))
        with self.assertRaisesRegex(ValueError, "InvoiceDate"):
            date_bounds(pd.DataFrame({"not_date": [1]}))
        with self.assertRaisesRegex(ValueError, "10 MB"):
            read_csv_upload(b"")

    def test_movement_csv_round_trip_preserves_dates_and_segment(self):
        r = compare(self.raw, *DEMO_DATES)
        payload = export_csv(r.transitions)
        self.assertTrue(payload.startswith(b"\xef\xbb\xbf"))
        row = pd.read_csv(BytesIO(payload)).set_index("customer_id").loc[10007]
        self.assertEqual(row["segment_before"], "Potential / Regulars")
        self.assertEqual(row["segment_after"], "VIP / Champions")
        self.assertEqual(row["snapshot_before"], "2011-11-20")
        self.assertEqual(row["snapshot_after"], "2011-12-11")


if __name__ == "__main__":
    unittest.main()
