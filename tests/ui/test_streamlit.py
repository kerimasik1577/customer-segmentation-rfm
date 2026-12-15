"""Exercise the Streamlit entry point and widgets with AppTest."""

from datetime import date
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


class StreamlitTests(unittest.TestCase):
    def open_demo(self):
        page = AppTest.from_file(ROOT / "app" / "streamlit_app.py", default_timeout=20).run()
        self.assertFalse(page.exception)
        return page

    def test_demo_metrics_and_csv_controls(self):
        page = self.open_demo()
        self.assertEqual([m.value for m in page.metric], ["18", "£15,887.00", "5", "3"])
        self.assertEqual([tab.label for tab in page.tabs], ["Segment shares", "Customer movement"])
        buttons = {element.proto.label: element.proto.url for element in page.get("download_button")}
        self.assertTrue(buttons["Download later segments CSV"].endswith(".csv"))
        self.assertTrue(buttons["Download filtered movement CSV"].endswith(".csv"))

    def test_filters_and_empty_result(self):
        page = self.open_demo()
        page.selectbox(key="filter_status").set_value("Changed").run()
        self.assertEqual(len(page.dataframe[-1].value), 5)
        page.selectbox(key="filter_to").set_value("Loyal Customers").run()
        self.assertFalse(page.exception)
        self.assertTrue(any("No customers match" in x.value for x in page.info))

    def test_dates_and_uploaded_csv(self):
        page = self.open_demo()
        page.date_input(key="before-demo").set_value(date(2011, 12, 12)).run()
        self.assertTrue(any("earlier date" in x.value for x in page.error))
        bad = b"InvoiceDate,unrelated\n2011-12-11,1\n"
        page.get("file_uploader")[0].upload("bad.csv", bad, "text/csv").run()
        self.assertTrue(any("Missing transaction columns" in x.value for x in page.error))
        sample = (ROOT / "data" / "demo_transactions.csv").read_bytes()
        page.get("file_uploader")[0].upload("sample.csv", sample, "text/csv").run()
        self.assertFalse(page.exception)
        self.assertFalse(page.error)
        self.assertEqual(page.metric[0].value, "18")


if __name__ == "__main__":
    unittest.main()
