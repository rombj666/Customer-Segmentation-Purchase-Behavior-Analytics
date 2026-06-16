"""
Customer segmentation with RFM analysis and K-Means clustering.

This script:
1. Builds Recency, Frequency, and Monetary features for each customer.
2. Handles skew with log1p transformation.
3. Scales the features with StandardScaler.
4. Uses the elbow method to compare K-Means models.
5. Trains a final K-Means model and profiles each customer segment.
6. Saves customer segments, segment summaries, and charts.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "online_retail_cleaned.csv"
SEGMENTS_PATH = PROJECT_ROOT / "data" / "processed" / "customer_segments.csv"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
SEGMENT_SUMMARY_PATH = REPORTS_DIR / "customer_segment_summary.csv"

RFM_COLUMNS = ["Recency", "Frequency", "Monetary"]
RANDOM_STATE = 42


def load_cleaned_data() -> pd.DataFrame:
    """Load the cleaned transaction data."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned data not found: {DATA_PATH}\n"
            "Run python src/clean_data.py first."
        )

    df = pd.read_csv(DATA_PATH)
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["CustomerID"] = df["CustomerID"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])

    return df


def build_rfm_table(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Build one RFM row per customer."""
    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("CustomerID")
        .agg(
            LastPurchaseDate=("InvoiceDate", "max"),
            Recency=("InvoiceDate", lambda dates: (reference_date - dates.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalPrice", "sum"),
        )
        .reset_index()
    )

    return rfm, reference_date


def print_rfm_statistics(rfm: pd.DataFrame) -> None:
    """Print descriptive statistics and skewness for RFM features."""
    stats = rfm[RFM_COLUMNS].agg(["min", "max", "mean", "median"]).T
    skewness = rfm[RFM_COLUMNS].skew().rename("skewness")
    stats = stats.join(skewness)

    print("\n" + "=" * 60)
    print("RFM STATISTICS")
    print("=" * 60)
    print(stats)


def transform_and_scale_rfm(rfm: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame, StandardScaler]:
    """Apply log1p transformation and StandardScaler to RFM features."""
    transformed = rfm[RFM_COLUMNS].copy()

    # RFM values are usually right-skewed, especially Frequency and Monetary.
    # log1p keeps zero-safe behavior and reduces the effect of very large customers.
    for column in RFM_COLUMNS:
        transformed[f"{column}_Log"] = np.log1p(transformed[column])

    log_columns = [f"{column}_Log" for column in RFM_COLUMNS]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(transformed[log_columns])

    return scaled_features, transformed, scaler


def save_elbow_chart(scaled_features: np.ndarray, k_values: range) -> list[float]:
    """Fit K-Means for several K values and save the elbow chart."""
    inertias = []

    for k in k_values:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        model.fit(scaled_features)
        inertias.append(model.inertia_)

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 6))
    plt.plot(list(k_values), inertias, marker="o", color="#2F855A")
    plt.title("K-Means Elbow Method")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia")
    plt.xticks(list(k_values))
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "kmeans_elbow.png", dpi=150)
    plt.close()

    return inertias


def choose_cluster_count(inertias: list[float], k_values: range) -> int:
    """Choose a reasonable K using distance from the line between first and last points."""
    k_list = list(k_values)
    points = np.column_stack((k_list, inertias))
    first_point = points[0]
    last_point = points[-1]

    line = last_point - first_point
    line_length = np.linalg.norm(line)
    distances = []

    for point in points:
        # Distance from a point to the line through the first and last elbow points.
        numerator = np.abs(
            line[0] * (first_point[1] - point[1])
            - line[1] * (first_point[0] - point[0])
        )
        distance = numerator / line_length
        distances.append(distance)

    best_k = int(k_list[int(np.argmax(distances))])

    # Keep the model business-friendly if the elbow is weak.
    if best_k < 3 or best_k > 5:
        return 4

    return best_k


def train_kmeans(scaled_features: np.ndarray, k: int) -> KMeans:
    """Train the final K-Means clustering model."""
    model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    model.fit(scaled_features)
    return model


def assign_business_labels(cluster_summary: pd.DataFrame) -> pd.DataFrame:
    """Assign business-friendly names based on each cluster's RFM profile."""
    summary = cluster_summary.copy()

    # Lower recency is better. Higher frequency and monetary are better.
    summary["R_Score"] = summary["AvgRecency"].rank(ascending=False)
    summary["F_Score"] = summary["AvgFrequency"].rank(ascending=True)
    summary["M_Score"] = summary["AvgMonetary"].rank(ascending=True)
    summary["ValueScore"] = summary["R_Score"] + summary["F_Score"] + summary["M_Score"]

    labels = {}

    high_value_cluster = summary["ValueScore"].idxmax()
    labels[high_value_cluster] = "High-Value Loyal Customers"

    remaining = summary.drop(index=high_value_cluster)

    if not remaining.empty:
        regular_cluster = remaining["ValueScore"].idxmax()
        labels[regular_cluster] = "Regular Customers"
        remaining = remaining.drop(index=regular_cluster)

    if not remaining.empty:
        dormant_cluster = remaining["AvgRecency"].idxmax()
        labels[dormant_cluster] = "Dormant Low-Value Customers"
        remaining = remaining.drop(index=dormant_cluster)

    if not remaining.empty:
        at_risk_cluster = remaining["AvgMonetary"].idxmax()
        labels[at_risk_cluster] = "At-Risk Customers"
        remaining = remaining.drop(index=at_risk_cluster)

    if not remaining.empty:
        low_value_cluster = remaining["AvgMonetary"].idxmin()
        labels[low_value_cluster] = "Low-Value / One-Time Customers"
        remaining = remaining.drop(index=low_value_cluster)

    for position, cluster_id in enumerate(remaining.index, start=1):
        labels[cluster_id] = f"Emerging Customer Segment {position}"

    summary["Segment"] = summary.index.map(labels)
    return summary.drop(columns=["R_Score", "F_Score", "M_Score", "ValueScore"])


def profile_clusters(rfm: pd.DataFrame) -> pd.DataFrame:
    """Calculate customer counts, RFM averages, and contribution percentages."""
    total_customers = rfm["CustomerID"].nunique()
    total_revenue = rfm["Monetary"].sum()

    cluster_summary = (
        rfm.groupby("Cluster")
        .agg(
            CustomerCount=("CustomerID", "count"),
            AvgRecency=("Recency", "mean"),
            AvgFrequency=("Frequency", "mean"),
            AvgMonetary=("Monetary", "mean"),
            TotalRevenue=("Monetary", "sum"),
        )
        .sort_index()
    )

    cluster_summary["CustomerPercentage"] = (
        cluster_summary["CustomerCount"] / total_customers * 100
    )
    cluster_summary["RevenuePercentage"] = cluster_summary["TotalRevenue"] / total_revenue * 100

    cluster_summary = assign_business_labels(cluster_summary)

    ordered_columns = [
        "Segment",
        "CustomerCount",
        "AvgRecency",
        "AvgFrequency",
        "AvgMonetary",
        "TotalRevenue",
        "CustomerPercentage",
        "RevenuePercentage",
    ]
    return cluster_summary[ordered_columns].reset_index()


def add_segment_labels(rfm: pd.DataFrame, cluster_summary: pd.DataFrame) -> pd.DataFrame:
    """Add business segment labels to the customer-level RFM table."""
    label_map = dict(zip(cluster_summary["Cluster"], cluster_summary["Segment"]))
    output = rfm.copy()
    output["Segment"] = output["Cluster"].map(label_map)

    ordered_columns = [
        "CustomerID",
        "LastPurchaseDate",
        "Recency",
        "Frequency",
        "Monetary",
        "Cluster",
        "Segment",
    ]
    return output[ordered_columns]


def save_segment_charts(cluster_summary: pd.DataFrame) -> None:
    """Create and save customer segmentation charts."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    chart_data = cluster_summary.set_index("Segment")

    plt.figure(figsize=(10, 6))
    chart_data["CustomerCount"].plot(kind="bar", color="#4C78A8")
    plt.title("Customer Count by Segment")
    plt.xlabel("Segment")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "customer_segments_count.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 6))
    chart_data["RevenuePercentage"].plot(kind="bar", color="#F58518")
    plt.title("Revenue Contribution by Segment")
    plt.xlabel("Segment")
    plt.ylabel("Revenue Contribution (%)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "segment_revenue_contribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(11, 6))
    rfm_average_data = chart_data[["AvgRecency", "AvgFrequency", "AvgMonetary"]].copy()

    # Normalize for chart readability because Monetary is much larger than the other metrics.
    normalized = rfm_average_data / rfm_average_data.max()
    normalized.plot(kind="bar", ax=plt.gca())
    plt.title("Average RFM Profile by Segment")
    plt.xlabel("Segment")
    plt.ylabel("Normalized Average Value")
    plt.xticks(rotation=30, ha="right")
    plt.legend(["Recency", "Frequency", "Monetary"])
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "average_rfm_by_segment.png", dpi=150)
    plt.close()


def save_outputs(customer_segments: pd.DataFrame, cluster_summary: pd.DataFrame) -> None:
    """Save customer-level and segment-level outputs."""
    SEGMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    customer_segments.to_csv(SEGMENTS_PATH, index=False)
    cluster_summary.to_csv(SEGMENT_SUMMARY_PATH, index=False)


def print_elbow_results(k_values: range, inertias: list[float], chosen_k: int) -> None:
    """Print elbow method results."""
    print("\n" + "=" * 60)
    print("ELBOW METHOD")
    print("=" * 60)

    for k, inertia in zip(k_values, inertias):
        print(f"K={k}: inertia={inertia:,.2f}")

    print(f"\nChosen K: {chosen_k}")


def print_segment_summary(cluster_summary: pd.DataFrame) -> None:
    """Print the segment profile table."""
    display_columns = [
        "Segment",
        "CustomerCount",
        "AvgRecency",
        "AvgFrequency",
        "AvgMonetary",
        "TotalRevenue",
        "CustomerPercentage",
        "RevenuePercentage",
    ]

    print("\n" + "=" * 60)
    print("CUSTOMER SEGMENT SUMMARY")
    print("=" * 60)
    print(cluster_summary[display_columns].round(2).to_string(index=False))


def print_recommendations(cluster_summary: pd.DataFrame) -> None:
    """Print business insights and recommendations for each segment."""
    print("\n" + "=" * 60)
    print("SEGMENT INSIGHTS AND RECOMMENDATIONS")
    print("=" * 60)

    for row in cluster_summary.sort_values("RevenuePercentage", ascending=False).itertuples():
        print(f"\n{row.Segment}")
        print(
            f"- Contains {row.CustomerCount:,} customers "
            f"({row.CustomerPercentage:.1f}% of customers)."
        )
        print(
            f"- Average recency is {row.AvgRecency:.1f} days, "
            f"average frequency is {row.AvgFrequency:.1f} orders, "
            f"and average spend is {row.AvgMonetary:,.2f}."
        )
        print(f"- Revenue contribution is {row.RevenuePercentage:.1f}%.")

        if row.Segment == "High-Value Loyal Customers":
            print("- Recommendation: protect this group with VIP offers, early access, and loyalty rewards.")
        elif row.Segment == "Regular Customers":
            print("- Recommendation: encourage larger baskets with bundles, cross-sells, and targeted coupons.")
        elif row.Segment == "At-Risk Customers":
            print("- Recommendation: run win-back campaigns and remind them of products they bought before.")
        elif row.Segment == "Dormant Low-Value Customers":
            print("- Recommendation: use low-cost reactivation campaigns, but avoid heavy discounts.")
        elif row.Segment == "Low-Value / One-Time Customers":
            print("- Recommendation: use simple second-purchase offers and onboarding emails to build a habit.")
        else:
            print("- Recommendation: test targeted campaigns based on this group's product preferences.")


def main() -> None:
    """Run the complete RFM and K-Means customer segmentation workflow."""
    df = load_cleaned_data()
    rfm, reference_date = build_rfm_table(df)

    print(f"Reference date used for Recency: {reference_date.date()}")
    print_rfm_statistics(rfm)

    scaled_features, transformed_rfm, _ = transform_and_scale_rfm(rfm)

    print("\nLog-transformed RFM preview:")
    print(transformed_rfm[[*RFM_COLUMNS, "Recency_Log", "Frequency_Log", "Monetary_Log"]].head())

    k_values = range(2, 11)
    inertias = save_elbow_chart(scaled_features, k_values)
    chosen_k = choose_cluster_count(inertias, k_values)
    print_elbow_results(k_values, inertias, chosen_k)

    model = train_kmeans(scaled_features, chosen_k)
    rfm["Cluster"] = model.labels_

    cluster_summary = profile_clusters(rfm)
    customer_segments = add_segment_labels(rfm, cluster_summary)

    save_outputs(customer_segments, cluster_summary)
    save_segment_charts(cluster_summary)

    print_segment_summary(cluster_summary)
    print(f"\nCustomer segments saved to: {SEGMENTS_PATH}")
    print(f"Segment summary saved to: {SEGMENT_SUMMARY_PATH}")
    print(f"Charts saved to: {CHARTS_DIR}")

    print_recommendations(cluster_summary)


if __name__ == "__main__":
    main()
