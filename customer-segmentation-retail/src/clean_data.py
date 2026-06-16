"""
Clean the Online Retail dataset for customer segmentation.

This script:
1. Loads the raw Excel file with pandas read_excel().
2. Inspects the dataset.
3. Cleans invalid, cancelled, duplicated, and incomplete transaction rows.
4. Creates useful purchase behavior date features.
5. Saves the cleaned data as a CSV file.
"""

from pathlib import Path

import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Online Retail.xlsx"
CLEANED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "online_retail_cleaned.csv"


def inspect_data(df: pd.DataFrame) -> None:
    """Print basic information about the raw dataset."""
    print("\n" + "=" * 60)
    print("RAW DATA INSPECTION")
    print("=" * 60)

    print(f"\nDataset shape: {df.shape[0]:,} rows and {df.shape[1]:,} columns")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nMissing values by column:")
    print(df.isna().sum())

    print("\nData types:")
    print(df.dtypes)

    duplicate_count = df.duplicated().sum()
    print(f"\nDuplicate rows: {duplicate_count:,}")

    print("\nFirst 5 rows:")
    print(df.head())


def clean_online_retail_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the Online Retail transaction data."""
    cleaned_df = df.copy()

    # Remove rows without a customer ID because RFM analysis needs customers.
    cleaned_df = cleaned_df.dropna(subset=["CustomerID"])

    # Convert InvoiceNo to string so startswith("C") works safely.
    cleaned_df["InvoiceNo"] = cleaned_df["InvoiceNo"].astype(str)

    # Remove cancelled invoices. In this dataset, cancelled invoices start with "C".
    cleaned_df = cleaned_df[~cleaned_df["InvoiceNo"].str.startswith("C", na=False)]

    # Keep only rows with positive purchased quantity and positive unit price.
    cleaned_df = cleaned_df[cleaned_df["Quantity"] > 0]
    cleaned_df = cleaned_df[cleaned_df["UnitPrice"] > 0]

    # Remove exact duplicate transaction rows.
    cleaned_df = cleaned_df.drop_duplicates()

    # Convert CustomerID safely:
    # - numeric conversion handles Excel values such as 17850.0
    # - invalid IDs become missing and are removed
    # - final string format is better for customer labels than math operations
    cleaned_df["CustomerID"] = pd.to_numeric(cleaned_df["CustomerID"], errors="coerce")
    cleaned_df = cleaned_df.dropna(subset=["CustomerID"])
    cleaned_df["CustomerID"] = cleaned_df["CustomerID"].astype("int64").astype(str)

    # Convert invoice timestamps to datetime and remove rows with invalid dates.
    # The Online Retail dataset commonly stores dates as day/month/year.
    cleaned_df["InvoiceDate"] = pd.to_datetime(
        cleaned_df["InvoiceDate"],
        errors="coerce",
        dayfirst=True,
    )
    cleaned_df = cleaned_df.dropna(subset=["InvoiceDate"])

    # Total revenue for each transaction line.
    cleaned_df["TotalPrice"] = cleaned_df["Quantity"] * cleaned_df["UnitPrice"]

    # Date features for later purchase behavior analysis.
    cleaned_df["InvoiceDateOnly"] = cleaned_df["InvoiceDate"].dt.date
    cleaned_df["InvoiceMonth"] = cleaned_df["InvoiceDate"].dt.to_period("M").astype(str)
    cleaned_df["InvoiceDay"] = cleaned_df["InvoiceDate"].dt.day
    cleaned_df["InvoiceHour"] = cleaned_df["InvoiceDate"].dt.hour
    cleaned_df["DayOfWeek"] = cleaned_df["InvoiceDate"].dt.day_name()

    return cleaned_df


def print_cleaning_summary(original_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> None:
    """Print a clear summary of what changed during cleaning."""
    original_row_count = len(original_df)
    cleaned_row_count = len(cleaned_df)
    rows_removed = original_row_count - cleaned_row_count

    print("\n" + "=" * 60)
    print("CLEANING SUMMARY")
    print("=" * 60)

    print(f"Original row count: {original_row_count:,}")
    print(f"Cleaned row count: {cleaned_row_count:,}")
    print(f"Rows removed: {rows_removed:,}")
    print(f"Remaining unique customers: {cleaned_df['CustomerID'].nunique():,}")
    print(f"Remaining unique invoices: {cleaned_df['InvoiceNo'].nunique():,}")
    print(
        "Date range: "
        f"{cleaned_df['InvoiceDate'].min().date()} to "
        f"{cleaned_df['InvoiceDate'].max().date()}"
    )
    print(f"Total revenue: {cleaned_df['TotalPrice'].sum():,.2f}")
    print(f"Total quantity sold: {cleaned_df['Quantity'].sum():,}")


def main() -> None:
    """Run the full data cleaning workflow."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw data file not found: {RAW_DATA_PATH}\n"
            "Place the Excel file at data/raw/Online Retail.xlsx and run again."
        )

    print(f"Loading Excel file from: {RAW_DATA_PATH}")
    raw_df = pd.read_excel(RAW_DATA_PATH, engine="openpyxl")

    inspect_data(raw_df)

    cleaned_df = clean_online_retail_data(raw_df)

    CLEANED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(CLEANED_DATA_PATH, index=False)

    print_cleaning_summary(raw_df, cleaned_df)
    print(f"\nCleaned dataset saved to: {CLEANED_DATA_PATH}")


if __name__ == "__main__":
    main()
