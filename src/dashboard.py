"""Point-in-time analytics for the Streamlit showcase (no data persistence)."""

from dataclasses import dataclass
from datetime import date
from io import BytesIO

import numpy as np
import pandas as pd

from src.data import FEATURES, NoEligibleSales, build_rfm
from src.reference import REFERENCE_NAMES
from src.verify_reference import historical_labels

SEGMENTS = ("VIP / Champions", "Potential / Regulars", "Loyal Customers", "Lost / Hibernating")
UNSEEN = "Not yet observed"
MAX_CSV_BYTES = 10 * 1024 * 1024
DEMO_DATES = (date(2011, 11, 20), date(2011, 12, 11))


@dataclass(frozen=True)
class Comparison:
    """Tables built from one shared transaction history and frozen model."""

    before: pd.DataFrame
    after: pd.DataFrame
    shares: pd.DataFrame
    transitions: pd.DataFrame
    matrix: pd.DataFrame


def read_csv_upload(payload: bytes) -> pd.DataFrame:
    """Read an in-memory CSV within the same limit imposed by Streamlit."""
    if not payload or len(payload) > MAX_CSV_BYTES:
        raise ValueError("Choose a non-empty CSV of 10 MB or less.")
    try:
        return pd.read_csv(BytesIO(payload), encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(BytesIO(payload), encoding="latin-1")


def date_bounds(raw: pd.DataFrame) -> tuple[date, date]:
    """Find the source date range for default controls, before model validation."""
    cols = [c for c in raw.columns if str(c).strip().lower() == "invoicedate"]
    if len(cols) != 1:
        raise ValueError("The CSV needs one InvoiceDate column.")
    try:
        dates = pd.to_datetime(raw[cols[0]], errors="coerce", format="mixed")
        if not pd.api.types.is_datetime64_any_dtype(dates) or dates.dt.tz is not None:
            raise ValueError("InvoiceDate must use timezone-naive dates and times.")
    except (OverflowError, TypeError) as exc:
        raise ValueError("InvoiceDate must use compatible local dates and times.") from exc
    if not dates.notna().any():
        raise ValueError("No readable invoice dates. Use ISO dates such as 2011-12-11.")
    return dates.min().date(), dates.max().date()


def snapshot(raw: pd.DataFrame, day: date) -> pd.DataFrame:
    """Score all eligible sales through the end of the selected calendar day."""
    try:
        end_of_day = pd.Timestamp(day) + pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    except (OverflowError, pd.errors.OutOfBoundsDatetime) as exc:
        raise ValueError("Choose a snapshot date within the supported range.") from exc
    try:
        rfm, _ = build_rfm(raw, end_of_day.isoformat())
    except NoEligibleSales:
        return pd.DataFrame(columns=[*FEATURES, "segment"], index=pd.Index([], name="customer id"))
    labels = historical_labels(rfm[FEATURES].to_numpy(dtype=float))
    return rfm.assign(segment=np.take(REFERENCE_NAMES, labels))


def segment_shares(scored: pd.DataFrame) -> pd.DataFrame:
    """Return all four segments, including zero-count segments."""
    base = scored.groupby("segment").agg(customers=("segment", "size"), gross_sales_gbp=("monetary", "sum"))
    result = base.reindex(SEGMENTS, fill_value=0).rename_axis("segment")
    n = len(scored)
    gross = float(result["gross_sales_gbp"].sum())
    result["customer_share"] = result["customers"] / n if n else 0.0
    result["gross_sales_share"] = result["gross_sales_gbp"] / gross if gross else 0.0
    return result.reset_index()


def compare(raw: pd.DataFrame, before_day: date, after_day: date) -> Comparison:
    """Compare customer membership without fitting a different model per date."""
    if before_day >= after_day:
        raise ValueError("The earlier date must be before the later date.")
    before, after = snapshot(raw, before_day), snapshot(raw, after_day)
    if after.empty:
        raise ValueError("No eligible purchases up to the later snapshot. Choose a later date or another CSV.")
    a, b = before.add_suffix("_before"), after.add_suffix("_after")
    transitions = b.join(a, how="left", validate="one_to_one")
    transitions["status"] = np.select(
        [transitions["segment_before"].isna(), transitions["segment_before"].ne(transitions["segment_after"])],
        ["New", "Changed"], default="Unchanged",
    )
    transitions["segment_before"] = transitions["segment_before"].fillna(UNSEEN)
    transitions = transitions.reset_index().rename(columns={"customer id": "customer_id"})
    transitions.insert(1, "snapshot_before", before_day.isoformat())
    transitions.insert(2, "snapshot_after", after_day.isoformat())
    matrix = pd.crosstab(transitions["segment_before"], transitions["segment_after"]).reindex(
        index=[*SEGMENTS, UNSEEN], columns=SEGMENTS, fill_value=0
    )
    return Comparison(before, after, segment_shares(after), transitions, matrix)


def export_csv(frame: pd.DataFrame) -> bytes:
    """Serialize a customer-level or aggregate table as Excel-friendly UTF-8."""
    return frame.to_csv(index=False, float_format="%.6f").encode("utf-8-sig")
