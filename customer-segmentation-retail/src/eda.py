"""
Exploratory data analysis for the cleaned Online Retail dataset.

This script reads data/processed/online_retail_cleaned.csv, creates business
summary metrics, saves matplotlib charts, writes an EDA summary CSV, and prints
simple business insights.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "online_retail_cleaned.csv"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.csv"


DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def load_cleaned_data() -> pd.DataFrame:
    """Load the cleaned dataset and prepare date columns for analysis."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned data not found: {DATA_PATH}\n"
            "Run python src/clean_data.py first."
        )

    df = pd.read_csv(DATA_PATH)

    # Treat IDs as labels, not numbers.
    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["CustomerID"] = df["CustomerID"].astype(str)

    # Convert dates back after reading from CSV.
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["InvoiceDateOnly"] = pd.to_datetime(df["InvoiceDateOnly"], errors="coerce")

    # Recreate month/hour/day fields in case the CSV columns were read oddly.
    df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["InvoiceHour"] = df["InvoiceDate"].dt.hour
    df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()

    return df


def save_bar_chart(
    data: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    filename: str,
    horizontal: bool = False,
    color: str = "#4C78A8",
) -> None:
    """Save a simple bar chart using matplotlib."""
    plt.figure(figsize=(10, 6))

    if horizontal:
        data.sort_values().plot(kind="barh", color=color)
    else:
        data.plot(kind="bar", color=color)
        plt.xticks(rotation=45, ha="right")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / filename, dpi=150)
    plt.close()


def save_line_chart(
    data: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    filename: str,
    color: str = "#2F855A",
) -> None:
    """Save a simple line chart using matplotlib."""
    plt.figure(figsize=(10, 6))
    plt.plot(data.index.astype(str), data.values, marker="o", color=color)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / filename, dpi=150)
    plt.close()


def save_histogram(data: pd.Series, title: str, xlabel: str, ylabel: str, filename: str) -> None:
    """Save a histogram using matplotlib."""
    plt.figure(figsize=(10, 6))
    plt.hist(data, bins=50, color="#6B46C1", edgecolor="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / filename, dpi=150)
    plt.close()


def calculate_analysis_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame | pd.Series]:
    """Create all summary tables needed for EDA."""
    invoice_totals = (
        df.groupby("InvoiceNo", as_index=False)
        .agg(
            Revenue=("TotalPrice", "sum"),
            Quantity=("Quantity", "sum"),
            CustomerID=("CustomerID", "first"),
            InvoiceMonth=("InvoiceMonth", "first"),
        )
    )

    customer_summary = (
        df.groupby("CustomerID", as_index=False)
        .agg(
            TotalSpend=("TotalPrice", "sum"),
            OrderFrequency=("InvoiceNo", "nunique"),
            TotalQuantity=("Quantity", "sum"),
        )
    )

    monthly_revenue = df.groupby("InvoiceMonth")["TotalPrice"].sum().sort_index()
    orders_by_month = invoice_totals.groupby("InvoiceMonth")["InvoiceNo"].count().sort_index()
    revenue_by_day = df.groupby("DayOfWeek")["TotalPrice"].sum().reindex(DAY_ORDER).fillna(0)
    revenue_by_hour = df.groupby("InvoiceHour")["TotalPrice"].sum().sort_index()

    top_products_quantity = (
        df.groupby("Description")["Quantity"].sum().sort_values(ascending=False).head(10)
    )
    top_products_revenue = (
        df.groupby("Description")["TotalPrice"].sum().sort_values(ascending=False).head(10)
    )
    least_selling_products = (
        df.groupby("Description")["Quantity"].sum().sort_values(ascending=True).head(10)
    )

    top_countries_revenue = (
        df.groupby("Country")["TotalPrice"].sum().sort_values(ascending=False).head(10)
    )
    top_countries_customers = (
        df.groupby("Country")["CustomerID"].nunique().sort_values(ascending=False).head(10)
    )

    return {
        "invoice_totals": invoice_totals,
        "customer_summary": customer_summary,
        "monthly_revenue": monthly_revenue,
        "orders_by_month": orders_by_month,
        "revenue_by_day": revenue_by_day,
        "revenue_by_hour": revenue_by_hour,
        "top_products_quantity": top_products_quantity,
        "top_products_revenue": top_products_revenue,
        "least_selling_products": least_selling_products,
        "top_countries_revenue": top_countries_revenue,
        "top_countries_customers": top_countries_customers,
    }


def save_charts(tables: dict[str, pd.DataFrame | pd.Series]) -> None:
    """Create and save all requested charts."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    save_line_chart(
        tables["monthly_revenue"],
        "Monthly Revenue",
        "Month",
        "Revenue",
        "monthly_revenue.png",
    )
    save_bar_chart(
        tables["orders_by_month"],
        "Orders by Month",
        "Month",
        "Number of Orders",
        "orders_by_month.png",
        color="#F58518",
    )
    save_bar_chart(
        tables["revenue_by_hour"],
        "Revenue by Hour",
        "Hour of Day",
        "Revenue",
        "revenue_by_hour.png",
        color="#54A24B",
    )
    save_bar_chart(
        tables["top_products_quantity"],
        "Top 10 Products by Quantity Sold",
        "Quantity Sold",
        "Product",
        "top_products_quantity.png",
        horizontal=True,
        color="#E45756",
    )
    save_bar_chart(
        tables["top_products_revenue"],
        "Top 10 Products by Revenue",
        "Revenue",
        "Product",
        "top_products_revenue.png",
        horizontal=True,
        color="#72B7B2",
    )
    save_bar_chart(
        tables["top_countries_revenue"],
        "Top 10 Countries by Revenue",
        "Country",
        "Revenue",
        "top_countries_revenue.png",
        color="#B279A2",
    )
    save_histogram(
        tables["customer_summary"]["TotalSpend"],
        "Customer Spend Distribution",
        "Total Spend per Customer",
        "Number of Customers",
        "customer_spend_distribution.png",
    )


def save_eda_summary(df: pd.DataFrame, tables: dict[str, pd.DataFrame | pd.Series]) -> pd.DataFrame:
    """Save a compact business summary table as a CSV file."""
    invoice_totals = tables["invoice_totals"]
    customer_summary = tables["customer_summary"]

    total_revenue = df["TotalPrice"].sum()
    total_orders = df["InvoiceNo"].nunique()
    total_products_sold = df["Quantity"].sum()
    unique_customers = df["CustomerID"].nunique()
    unique_countries = df["Country"].nunique()
    average_order_value = invoice_totals["Revenue"].mean()
    average_spend_per_customer = customer_summary["TotalSpend"].mean()
    average_order_frequency = customer_summary["OrderFrequency"].mean()
    one_time_customers = (customer_summary["OrderFrequency"] == 1).sum()
    repeat_customers = (customer_summary["OrderFrequency"] > 1).sum()

    summary = pd.DataFrame(
        [
            ("total_revenue", total_revenue),
            ("total_orders", total_orders),
            ("total_products_sold", total_products_sold),
            ("unique_customers", unique_customers),
            ("unique_countries", unique_countries),
            ("average_order_value", average_order_value),
            ("average_spend_per_customer", average_spend_per_customer),
            ("average_order_frequency_per_customer", average_order_frequency),
            ("one_time_customers", one_time_customers),
            ("repeat_customers", repeat_customers),
        ],
        columns=["metric", "value"],
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(EDA_SUMMARY_PATH, index=False)

    return summary


def print_business_summary(summary: pd.DataFrame) -> None:
    """Print the main business metrics."""
    metrics = dict(zip(summary["metric"], summary["value"]))

    print("\n" + "=" * 60)
    print("OVERALL BUSINESS SUMMARY")
    print("=" * 60)
    print(f"Total revenue: {metrics['total_revenue']:,.2f}")
    print(f"Total orders: {metrics['total_orders']:,.0f}")
    print(f"Total products sold: {metrics['total_products_sold']:,.0f}")
    print(f"Unique customers: {metrics['unique_customers']:,.0f}")
    print(f"Unique countries: {metrics['unique_countries']:,.0f}")
    print(f"Average order value: {metrics['average_order_value']:,.2f}")
    print(f"Average spend per customer: {metrics['average_spend_per_customer']:,.2f}")
    print(
        "Average order frequency per customer: "
        f"{metrics['average_order_frequency_per_customer']:,.2f}"
    )
    print(f"One-time customers: {metrics['one_time_customers']:,.0f}")
    print(f"Repeat customers: {metrics['repeat_customers']:,.0f}")


def print_table(title: str, data: pd.Series) -> None:
    """Print a named Series as a simple table."""
    print("\n" + title)
    print("-" * len(title))
    print(data)


def print_insights(summary: pd.DataFrame, tables: dict[str, pd.DataFrame | pd.Series]) -> None:
    """Print simple business insights based on the EDA results."""
    metrics = dict(zip(summary["metric"], summary["value"]))
    customer_summary = tables["customer_summary"]

    best_month = tables["monthly_revenue"].idxmax()
    best_month_revenue = tables["monthly_revenue"].max()
    busiest_month = tables["orders_by_month"].idxmax()
    peak_hour = tables["revenue_by_hour"].idxmax()
    top_product = tables["top_products_revenue"].idxmax()
    top_product_revenue = tables["top_products_revenue"].max()
    top_country = tables["top_countries_revenue"].idxmax()
    top_country_revenue = tables["top_countries_revenue"].max()
    repeat_customers = metrics["repeat_customers"]
    one_time_customers = metrics["one_time_customers"]
    repeat_rate = repeat_customers / (repeat_customers + one_time_customers) * 100
    median_spend = customer_summary["TotalSpend"].median()

    print("\n" + "=" * 60)
    print("BUSINESS INSIGHTS")
    print("=" * 60)
    print(f"1. Total revenue is {metrics['total_revenue']:,.2f} from {metrics['total_orders']:,.0f} orders.")
    print(f"2. The best revenue month is {best_month}, with {best_month_revenue:,.2f} in sales.")
    print(f"3. The highest order count occurs in {busiest_month}.")
    print(f"4. Revenue is strongest around hour {peak_hour}, which may be a good time for promotions.")
    print(f"5. The top revenue product is '{top_product}', generating {top_product_revenue:,.2f}.")
    print(f"6. {top_country} is the strongest country by revenue, contributing {top_country_revenue:,.2f}.")
    print(f"7. Repeat customers make up {repeat_rate:.1f}% of customers, so retention is important.")
    print(f"8. Median customer spend is {median_spend:,.2f}, which is lower than the average when big spenders are present.")


def main() -> None:
    """Run the complete exploratory data analysis workflow."""
    df = load_cleaned_data()
    tables = calculate_analysis_tables(df)
    summary = save_eda_summary(df, tables)
    save_charts(tables)

    print_business_summary(summary)
    print_table("Revenue by Month", tables["monthly_revenue"])
    print_table("Order Count by Month", tables["orders_by_month"])
    print_table("Revenue by Day of Week", tables["revenue_by_day"])
    print_table("Revenue by Hour", tables["revenue_by_hour"])
    print_table("Top 10 Products by Quantity Sold", tables["top_products_quantity"])
    print_table("Top 10 Products by Revenue", tables["top_products_revenue"])
    print_table("Least-Selling Products by Quantity", tables["least_selling_products"])
    print_table("Top 10 Countries by Revenue", tables["top_countries_revenue"])
    print_table("Top 10 Countries by Number of Customers", tables["top_countries_customers"])

    print(f"\nCharts saved to: {CHARTS_DIR}")
    print(f"EDA summary saved to: {EDA_SUMMARY_PATH}")

    print_insights(summary, tables)


if __name__ == "__main__":
    main()
