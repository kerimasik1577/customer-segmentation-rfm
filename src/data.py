"""Read transaction exports and calculate point-in-time RFM features."""

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_AS_OF = "2011-12-11T12:50:00"
FEATURES = ["recency", "frequency", "monetary"]
ALIASES = {"invoiceno": "invoice", "unitprice": "price", "customerid": "customer id"}
REQUIRED = {"invoice", "quantity", "price", "invoicedate", "customer id"}


class NoEligibleSales(ValueError):
    """There are no qualifying purchases at the requested snapshot."""


def read_transactions(path: Path) -> pd.DataFrame:
    """Read both sheets of the official workbook or a compatible CSV export."""
    if path.suffix.lower() == ".xlsx":
        return pd.concat(pd.read_excel(path, sheet_name=None).values(), ignore_index=True)
    if path.suffix.lower() == ".csv":
        try:
            return pd.read_csv(path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="latin-1")
    raise ValueError("Expected an .xlsx workbook or .csv export.")


def build_rfm(raw: pd.DataFrame, as_of: str = DEFAULT_AS_OF) -> tuple[pd.DataFrame, int]:
    """Return the customer features and count of eligible sales lines."""
    cutoff = pd.Timestamp(as_of)
    if pd.isna(cutoff) or cutoff.tz is not None:
        raise ValueError("Supply a valid timezone-naive snapshot timestamp.")
    df = raw.copy()
    df.columns = [ALIASES.get(col, col) for col in df.columns.str.strip().str.lower()]
    if not df.columns.is_unique:
        raise ValueError("Duplicate columns after header normalization.")
    if missing := REQUIRED.difference(df.columns):
        raise ValueError(f"Missing transaction columns: {', '.join(sorted(missing))}")

    df = df.dropna(subset=["customer id"]).copy()
    invoice = df["invoice"].astype("string").str.strip()
    valid_sale = ~invoice.str.upper().str.startswith("C", na=False)
    df = df.loc[valid_sale].copy()
    df["invoice"] = invoice.loc[valid_sale]
    df["quantity"] = pd.to_numeric(df["quantity"], errors="raise")
    df["price"] = pd.to_numeric(df["price"], errors="raise")
    if not np.isfinite(df[["quantity", "price"]].to_numpy(dtype=float)).all():
        raise ValueError("Quantity and price must be finite on identified, non-cancelled lines.")
    df = df.loc[(df["quantity"] > 0) & (df["price"] > 0)].copy()

    if df["invoice"].isna().any() or df["invoice"].eq("").any():
        raise ValueError("Eligible sales lines require an invoice identifier.")
    df["customer id"] = pd.to_numeric(df["customer id"], errors="raise")
    ids = df["customer id"].to_numpy(dtype=float)
    if not (np.isfinite(ids) & (ids > 0) & (ids == np.floor(ids))).all():
        raise ValueError("Customer IDs must be finite positive integers.")
    df["customer id"] = df["customer id"].astype("int64")
    df["invoicedate"] = pd.to_datetime(df["invoicedate"], errors="raise", format="mixed")
    if df["invoicedate"].isna().any() or df["invoicedate"].dt.tz is not None:
        raise ValueError("Eligible sales lines require valid timezone-naive dates.")
    df = df.loc[df["invoicedate"] <= cutoff].copy()
    if df.empty:
        raise NoEligibleSales("No eligible sales lines at or before the snapshot.")

    df["total_price"] = df["quantity"] * df["price"]
    rfm = df.groupby("customer id", sort=True).agg(
        last_order=("invoicedate", "max"),
        frequency=("invoice", "nunique"),
        monetary=("total_price", "sum"),
    )
    rfm["recency"] = (cutoff - rfm["last_order"]).dt.days
    rfm = rfm[FEATURES]
    if not np.isfinite(rfm.to_numpy(dtype=float)).all():
        raise ValueError("Calculated RFM values must be finite.")
    return rfm, len(df)
