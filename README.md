# 🛒 E-Commerce Customer Segmentation via RFM & K-Means Clustering

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![Algorithm: K-Means](https://img.shields.io/badge/Algorithm-K--Means_Clustering-green.svg)](https://scikit-learn.org/stable/modules/clustering.html#k-means)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end **Unsupervised Machine Learning** project performing **RFM (Recency, Frequency, Monetary)** features engineering and **K-Means Clustering** to segment over 5,800 e-commerce customers into actionable business profiles.

---

## 📌 Executive Summary & Business Value
- **Dataset Scale:** Analyzed over **1,000,000+ transactional records** from a UK-based online retail store.
- **RFM Feature Engineering:** Derived domain-specific behavioral metrics (*Recency*, *Frequency*, *Monetary*) to transform raw invoice logs into customer-centric profiles.
- **Statistical Transformation:** Reduced extreme right-skewness using **Logarithmic Transformation** (`np.log1p`) followed by **Z-score Standardization** (`StandardScaler`).
- **Optimal Clustering:** Evaluated $K \in [2, 10]$ using **Elbow Method (WCSS)** and **Silhouette Diagnostics**, identifying $K=4$ as the optimal number of segments.
- **Dimensionality Reduction:** Applied **Principal Component Analysis (PCA)** to visualize 3D RFM metrics in 2D space while preserving maximum dataset variance.

---

## 📊 Segment Performance Breakdown

| Cluster ID | Segment Name | Recency (Avg Days) | Frequency (Avg Orders) | Monetary (Avg Spent £) | Share (%) | Strategic Action |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Cluster 1** | **VIP / Champions** 👑 | **28.8** | **19.2** | **£10,925** | **20.4%** | Exclusive VIP loyalty rewards, early product access. |
| **Cluster 2** | **Loyal Customers** 💙 | **232.0** | **5.1** | **£1,991** | **24.6%** | Cross-selling & up-selling campaigns, free shipping incentives. |
| **Cluster 3** | **Potential / Regulars** 🌱 | **30.2** | **3.0** | **£863** | **21.7%** | Targeted "Welcome/Next Order" discount codes. |
| **Cluster 0** | **Lost / Hibernating** 💤 | **399.6** | **1.4** | **£323** | **33.2%** | Automated re-activation win-back emails during sale events. |

---

## 📈 Key Visualizations

### 1. PCA 2D Cluster Separation
Projection of 3D scaled RFM features onto a 2D space via Principal Component Analysis (PCA), demonstrating clear boundary separation between customer cohorts.
![PCA Cluster Separation](images/pca_clusters.png)

### 2. Segment Distribution
Proportional representation of each customer segment across the total client base.
![Segment Distribution](images/segment_distribution.png)

---

## 🛠️ Project Structure & How to Run

### Repository Structure
```text
customer-segmentation-rfm/
├── data/
│   └── online_retail_II.csv
├── notebooks/
│   └── 02_customer_segmentation_rfm.ipynb
├── images/
│   ├── pca_clusters.png
│   └── segment_distribution.png
├── models/
│   ├── kmeans_rfm_model.pkl
│   └── scaler_rfm.pkl
├── requirements.txt
└── README.md
