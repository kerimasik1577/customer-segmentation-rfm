"""Interactive RFM portfolio demo. Run: python -m streamlit run app/streamlit_app.py."""

from datetime import timedelta
from io import BytesIO
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.dashboard import DEMO_DATES, SEGMENTS, UNSEEN, compare, date_bounds, export_csv, read_csv_upload

DEMO_CSV = Path(__file__).resolve().parents[1] / "data" / "demo_transactions.csv"
SEGMENT_COLORS = ["#136d63", "#3c65b4", "#7951a8", "#ab502b"]
SHORT_NAMES = {
    "VIP / Champions": "VIP",
    "Potential / Regulars": "Potential",
    "Loyal Customers": "Loyal",
    "Lost / Hibernating": "Hibernating",
    UNSEEN: "New",
}


def share_chart(shares: pd.DataFrame, field: str, label: str) -> alt.Chart:
    """Use a common 0–100% scale so both charts are directly comparable."""
    return (
        alt.Chart(shares)
        .mark_bar(cornerRadiusEnd=5, size=23)
        .encode(
            x=alt.X(f"{field}:Q", title=label, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
            y=alt.Y("segment:N", title=None, sort=list(SEGMENTS), axis=alt.Axis(labelLimit=185)),
            color=alt.Color("segment:N", legend=None, scale=alt.Scale(domain=list(SEGMENTS), range=SEGMENT_COLORS)),
            tooltip=[
                alt.Tooltip("segment:N", title="Segment"),
                alt.Tooltip("customers:Q", title="Customers", format=",d"),
                alt.Tooltip("gross_sales_gbp:Q", title="Gross sales (£)", format=",.2f"),
                alt.Tooltip(f"{field}:Q", title=label, format=".1%"),
            ],
        )
        .properties(height=174)
    )


def matrix_chart(matrix: pd.DataFrame) -> alt.LayerChart:
    """Show directional changes with visible cell counts and a zero state."""
    cells = matrix.rename(index=SHORT_NAMES, columns=SHORT_NAMES).stack(future_stack=True).rename("count").reset_index()
    ordered = [SHORT_NAMES[s] for s in SEGMENTS]
    base = alt.Chart(cells).encode(
        x=alt.X("segment_after:N", title="Later segment", sort=ordered, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("segment_before:N", title="Earlier segment", sort=[*ordered, "New"]),
        tooltip=[
            alt.Tooltip("segment_before:N", title="Earlier"),
            alt.Tooltip("segment_after:N", title="Later"),
            alt.Tooltip("count:Q", title="Customers", format=",d"),
        ],
    )
    blocks = base.mark_rect(cornerRadius=6, stroke="white", strokeWidth=3).encode(
        color=alt.Color(
            "count:Q", title="Customers",
            scale=alt.Scale(domainMin=0, range=["#edf3f6", "#135e56"]),
        )
    )
    labels = base.mark_text(fontSize=14, fontWeight="bold").encode(
        text=alt.Text("count:Q", format=",d"),
        color=alt.condition(
            alt.datum.count > 0.55 * cells["count"].max(), alt.value("white"), alt.value("#203249")
        ),
    )
    return (blocks + labels).properties(height=250)


def main() -> None:
    """Render the app and offer CSVs without writing uploaded data to disk."""
    st.set_page_config(page_title="Customer Segments | RFM", page_icon="📊", layout="wide")
    st.caption("RETAIL ANALYTICS  /  RFM EXPLORER")
    st.title("Customer Segments")
    st.markdown("See who buys, where gross sales are concentrated, and how customer segments change over time.")

    sample = DEMO_CSV.read_bytes()
    with st.sidebar:
        st.header("Transaction history")
        upload = st.file_uploader("Upload a transaction CSV", type="csv", key="transactions")
        st.download_button("Download sample CSV", sample, "demo_transactions.csv", "text/csv", on_click="ignore")
        with st.expander("CSV columns & privacy"):
            st.markdown(
                "`Invoice`, `Quantity`, `Price`, `InvoiceDate`, `Customer ID`. "
                "Use ISO dates, positive sale lines, and GBP unit prices. Use synthetic or anonymized data. "
                "An uploaded file is processed by the running Streamlit server, not saved by this demo."
            )

    try:
        if upload is None:
            raw = pd.read_csv(BytesIO(sample))
            default_before, default_after = DEMO_DATES
        else:
            raw = read_csv_upload(upload.getvalue())
            lower, upper = date_bounds(raw)
            default_after = upper
            default_before = max(lower, upper - timedelta(days=30)) if lower < upper else upper - timedelta(days=1)
    except (ValueError, OverflowError) as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        return

    st.caption("Source: synthetic retail demo" if upload is None else "Source: uploaded transaction history")
    st.subheader("Choose two snapshots")
    left, right = st.columns(2)
    key = "demo" if upload is None else f"file-{upload.file_id}"
    before = left.date_input("Earlier date", value=default_before, key=f"before-{key}", format="YYYY-MM-DD")
    after = right.date_input("Later date", value=default_after, key=f"after-{key}", format="YYYY-MM-DD")
    st.caption("Each snapshot includes eligible purchases through the end of that day. The same model is used for both dates.")

    try:
        result = compare(raw, before, after)
    except (ValueError, AttributeError, TypeError) as exc:
        st.error(f"Could not build snapshots: {exc}")
        return

    status = result.transitions["status"].value_counts()
    gross = result.shares["gross_sales_gbp"].sum()
    for column, label, value in zip(
        st.columns(4),
        ("Customers · later", "Gross sales · later", "Changed segment", "Newly observed"),
        (f"{len(result.after):,}", f"£{gross:,.2f}", f'{status.get("Changed", 0):,}', f'{status.get("New", 0):,}'),
    ):
        column.metric(label, value)

    overview, movement = st.tabs(["Segment shares", "Customer movement"])
    with overview:
        st.subheader(f"Segment mix as of {after:%d %b %Y}")
        customer_panel, sales_panel = st.columns(2)
        customer_panel.altair_chart(share_chart(result.shares, "customer_share", "Share of customers"))
        sales_panel.altair_chart(share_chart(result.shares, "gross_sales_share", "Share of gross sales"))
        formatted = result.shares.copy()
        formatted["customer_share"] = formatted["customer_share"].map("{:.1%}".format)
        formatted["gross_sales_share"] = formatted["gross_sales_share"].map("{:.1%}".format)
        st.dataframe(
            formatted.rename(columns={
                "segment": "Segment", "customers": "Customers", "gross_sales_gbp": "Gross sales (£)",
                "customer_share": "Customer share", "gross_sales_share": "Gross sales share",
            }),
            hide_index=True,
            column_config={"Gross sales (£)": st.column_config.NumberColumn(format="%.2f")},
        )
        st.caption("Gross sales are positive line totals from the supplied history, not revenue net of returns.")
        current = result.after.reset_index().rename(columns={"customer id": "customer_id"})
        current.insert(1, "snapshot_date", after.isoformat())
        st.download_button(
            "Download later segments CSV", export_csv(current), f"rfm-segments-{after}.csv", "text/csv",
            on_click="ignore",
        )

    with movement:
        st.subheader("From one segment to another")
        st.caption(
            "Read rows as earlier segments and columns as later segments. The diagonal is unchanged. "
            "New means the customer had no qualifying purchase in the earlier snapshot."
        )
        st.altair_chart(matrix_chart(result.matrix))
        filter_a, filter_b, filter_status = st.columns(3)
        source = filter_a.selectbox("From segment", ["All", *SEGMENTS, UNSEEN], key="filter_from")
        destination = filter_b.selectbox("To segment", ["All", *SEGMENTS], key="filter_to")
        status_pick = filter_status.selectbox("Movement", ["All", "Changed", "New", "Unchanged"], key="filter_status")
        visible = result.transitions
        for column, value in (("segment_before", source), ("segment_after", destination), ("status", status_pick)):
            if value != "All":
                visible = visible.loc[visible[column].eq(value)]
        st.caption(f"{len(visible):,} of {len(result.transitions):,} customers match the filters.")
        display_columns = ["customer_id", "segment_before", "segment_after", "status", "monetary_before", "monetary_after"]
        if visible.empty:
            st.info("No customers match these filters.")
        else:
            st.dataframe(
                visible[display_columns].rename(columns={
                    "customer_id": "Customer ID", "segment_before": "Earlier segment", "segment_after": "Later segment",
                    "status": "Movement", "monetary_before": "Earlier gross sales (£)", "monetary_after": "Later gross sales (£)",
                }),
                hide_index=True,
            )
        st.download_button(
            "Download filtered movement CSV", export_csv(visible), f"rfm-movements-{before}-to-{after}.csv",
            "text/csv", disabled=visible.empty, on_click="ignore",
        )

    st.caption("Model: the frozen historical RFM scaler and K-Means centers. No fitting on uploaded data. Segment changes can reflect aging as well as purchases.")


if __name__ == "__main__":
    main()
