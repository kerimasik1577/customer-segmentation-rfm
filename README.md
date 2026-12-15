# Customer Segmentation with RFM and K-Means

Turn retail invoice lines into customer profiles: how recently a customer bought, how often they ordered and how much they spent. The project includes a reproducible Python workflow and preserves the [original exploratory notebook](02_customer_segmentation_rfm.ipynb).

**Use case:** help a retail analyst prioritize which customers to investigate for retention, loyalty or reactivation. The segments are descriptive. No campaign uplift or future purchase prediction has been measured.

## Interactive demo

Run from the repository root with Python 3.12 (inside your virtual environment):

```bash
python -m pip install -r requirements-demo.txt
python -m streamlit run app/streamlit_app.py
```

The demo opens with [synthetic transactions](data/demo_transactions.csv). It shows customer and gross-sales shares, a two-date transition matrix, and customer-level CSV downloads. In the default example, **5 of 18 customers change segment**, and **3 are newly observed**. Upload a compatible CSV to use your own history.

Both snapshots use the same frozen historical model and include eligible purchases through the end of the selected day. No fitting on uploads. “New” means no earlier eligible purchase in the supplied file, and gross sales exclude cancellations and returns. Keep real customer data out of public deployments.

## Historical benchmark

A fresh run from the official workbook matched **all 5,878 historical customer assignments**. See the [measured run](reports/reference_metrics.json). The notebook records **1,067,371** input lines, **805,549** eligible sales lines and **5,878** customer profiles at the December 11, 2011 snapshot. Among the tested values of *k* from 2 to 10, **k=2** gave the highest training silhouette (**0.4377**). The project retains **k=4** (**0.3678**) to separate four business profiles. These are in-sample diagnostics, not accuracy or independent validation.

| Segment | Customers | Mean recency (days) | Mean orders | Mean gross spend | Example action to test |
| --- | ---: | ---: | ---: | ---: | --- |
| Lost / Hibernating | 1,954 | 399.6 | 1.4 | £323.4 | Win-back offer |
| VIP / Champions | 1,202 | 28.8 | 19.2 | £10,925.3 | Early access |
| Loyal Customers | 1,445 | 232.0 | 5.1 | £1,991.2 | Re-engagement or cross-sell |
| Potential / Regulars | 1,277 | 30.2 | 3.0 | £863.0 | Next-order incentive |

“Loyal Customers” is a historical label, not a claim of recent activity; the mean recency is 232 days. The profile export includes medians to make skew visible.

[Original PCA visualization](images/pca_clusters.png) · [Segment distribution](images/segment_distribution.png) · [RFM distributions](images/rfm_distributions.png)

## Quick start

From the repository root with **Python 3.12** (on Windows, activate with `.venv\Scripts\activate`):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Try the entire flow offline after installing dependencies. This CSV is intentionally synthetic; its clusters are not evaluation results.

```bash
python -m src.train --input data/sample_transactions.csv --output artifacts/smoke
python -m src.score --input data/sample_transactions.csv --model artifacts/smoke/rfm_pipeline.joblib --as-of 2011-12-11T12:50:00 --output artifacts/smoke/customer_segments.csv
```

Reproduce the reference model on the official UCI workbook (a roughly 44 MB download). No manual CSV conversion is needed; the loader combines both workbook sheets. Defaults keep the snapshot fixed, rather than recalculating it from the newest transaction in every file.

```bash
python -m src.download
python -m src.train
python -m src.verify_reference
```

The downloader verifies the workbook SHA-256 before replacing a local copy. You can also point `--input` at a workbook or compatible CSV. The notebook is preserved as a historical record, including its original root-level CSV assumption; its separate dependencies are listed in `requirements-notebook.txt`. Use the commands above for reproducible training.

## Data and model contract

- **Source:** Daqing Chen, [Online Retail II, UCI Machine Learning Repository](https://doi.org/10.24432/C5CG6D), CC BY 4.0. The source covers a UK-based retailer from December 2009 to December 2011, not a current retail population.
- **Input:** `Invoice`, `Quantity`, `Price`, `InvoiceDate`, and `Customer ID`; the UCI aliases `InvoiceNo`, `UnitPrice` and `CustomerID` are accepted. Use a timezone-naive snapshot and timestamps in the same time convention.
- **Snapshot:** Keep transactions up to and including `--as-of`. Exclude unidentified customers, cancellation invoices (prefix C, case-insensitive), and nonpositive quantities/prices. Keep multiple lines from the same invoice. Monetary is **gross positive-line spend**, not net of returns.
- **Features:** Recency is whole days since the last eligible order; Frequency is distinct invoices; Monetary is the sum of quantity × unit price in GBP. A customer with no eligible order in the supplied history is not scored. Use comparable history when scoring; a single day's extract is not equivalent to a customer's full order history.
- **Model:** `log1p → StandardScaler → KMeans(k=4, random_state=42, n_init=10)`. The scorer reuses the fitted transformations. PCA is for visualization only. Cluster IDs can move after refitting; the business names are matched one-to-one to the original centroids and should be reviewed when fitting on a new population.
- **Verification:** Compare fresh assignments with the original numeric model parameters, not raw cluster IDs. The verifier checks source hash, snapshot, historical segment sizes, silhouette and every customer assignment. It does not execute the legacy pickles. Only load your own trusted `.joblib` artifacts.

## Outputs and layout

| Path | Purpose |
| --- | --- |
| `src/download.py`, `src/data.py` | Official data retrieval and point-in-time RFM |
| `src/train.py`, `src/score.py` | Training and batch assignment |
| `src/reference.py`, `src/verify_reference.py` | Historical reference and reproducibility check |
| `data/sample_transactions.csv`, `tests/` | Synthetic input and offline regression tests |
| `artifacts/rfm_pipeline.joblib` | Fitted pipeline and run metadata |
| `artifacts/metrics.json` | Input hash, snapshot, counts, parameters and k sweep |
| `artifacts/cluster_profiles.csv` | Aggregate counts, means, medians and gross spend |
| `artifacts/customer_segments.csv` | Local batch output with one row per eligible customer |
| `reports/reference_metrics.json` | Recorded full-workbook parity result (aggregate only) |
| `02_customer_segmentation_rfm.ipynb`, `images/` | Original analysis and visuals |

The full workbook and generated outputs are ignored by Git. Keep customer-level exports local and review any labels or recommendations before using them in a real campaign.
