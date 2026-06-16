# Customer Segmentation & Purchase Behavior Analytics

## Project Overview

This project analyzes online retail transaction data to understand customer purchasing behavior and create data-driven customer segments. The workflow covers data cleaning, exploratory data analysis, RFM feature engineering, and K-Means clustering.

The final output is a customer-level segmentation table that can support marketing campaigns, retention strategy, customer value analysis, and targeted promotions.

## Business Problem

Retail businesses often serve many customers with different purchase patterns. Treating all customers the same can lead to missed revenue opportunities, inefficient promotions, and weak retention.

This project answers key business questions:

- Which customers generate the most revenue?
- Which customers purchase frequently and recently?
- Which customers are at risk of becoming inactive?
- Which customer groups should receive loyalty, reactivation, or second-purchase campaigns?

## Dataset Description

The project uses the Online Retail dataset, which contains transaction-level sales records from an online retailer.

Main fields include:

- `InvoiceNo`: transaction or invoice number
- `StockCode`: product code
- `Description`: product description
- `Quantity`: number of units purchased
- `InvoiceDate`: transaction date and time
- `UnitPrice`: product unit price
- `CustomerID`: customer identifier
- `Country`: customer country

The raw dataset is loaded from Excel using `pandas.read_excel()`:

```text
data/raw/Online Retail.xlsx
```

## Data Cleaning Steps

The cleaning pipeline is implemented in `src/clean_data.py`.

Steps performed:

1. Loaded the raw Excel file with `pandas.read_excel()`.
2. Inspected dataset shape, columns, missing values, data types, and duplicate rows.
3. Removed rows with missing `CustomerID`.
4. Removed cancelled invoices where `InvoiceNo` starts with `C`.
5. Removed rows where `Quantity <= 0`.
6. Removed rows where `UnitPrice <= 0`.
7. Removed duplicate transaction rows.
8. Converted `CustomerID` safely into a clean customer label.
9. Converted `InvoiceDate` to datetime.
10. Created `TotalPrice = Quantity * UnitPrice`.
11. Created date features:
    - `InvoiceDateOnly`
    - `InvoiceMonth`
    - `InvoiceDay`
    - `InvoiceHour`
    - `DayOfWeek`
12. Saved the cleaned dataset to:

```text
data/processed/online_retail_cleaned.csv
```

Cleaning result:

- Original rows: 541,909
- Cleaned rows: 392,692
- Rows removed: 149,217
- Remaining customers: 4,338
- Remaining invoices: 18,532
- Date range: 2010-12-01 to 2011-12-09
- Total revenue: 8,887,208.89

## EDA Summary

Exploratory analysis is implemented in `src/eda.py`.

Overall business metrics:

- Total revenue: 8,887,208.89
- Total orders: 18,532
- Total products sold: 5,152,002
- Unique customers: 4,338
- Unique countries: 37
- Average order value: 479.56
- Average spend per customer: 2,048.69
- Average order frequency per customer: 4.27 orders

EDA covered:

- Monthly revenue trends
- Monthly order volume
- Revenue by day of week
- Revenue by hour of day
- Top products by quantity sold
- Top products by revenue
- Top countries by revenue
- Top countries by customer count
- Customer spending distribution
- Repeat vs one-time customer behavior

## RFM Analysis Explanation

RFM analysis is a customer segmentation method based on three behavioral metrics:

- Recency: how many days have passed since the customer's most recent purchase
- Frequency: how many unique invoices or orders the customer placed
- Monetary: how much revenue the customer generated

The project uses the latest `InvoiceDate` in the cleaned dataset plus 1 day as the reference date for Recency calculation.

RFM statistics showed strong skew, especially in Frequency and Monetary values:

- Recency skewness: 1.25
- Frequency skewness: 12.07
- Monetary skewness: 19.34

Because customer purchase behavior is highly skewed, `log1p` transformation was applied to Recency, Frequency, and Monetary before scaling.

## K-Means Clustering Approach

The clustering pipeline is implemented in `src/segment_customers.py`.

Approach:

1. Built one RFM row per `CustomerID`.
2. Applied `log1p` transformation to reduce skew.
3. Scaled RFM features using `StandardScaler`.
4. Tested K values from 2 to 10 using the elbow method.
5. Selected K=5 based on the elbow method.
6. Trained a K-Means model with 5 clusters.
7. Added cluster labels back to the customer-level RFM table.
8. Profiled each segment by customer count, average RFM values, revenue contribution, customer percentage, and revenue percentage.
9. Assigned business-friendly segment names.

## Key Findings

Customer segment summary:

| Segment | Customers | Avg Recency | Avg Frequency | Avg Monetary | Revenue Share |
|---|---:|---:|---:|---:|---:|
| High-Value Loyal Customers | 339 | 12.2 days | 20.7 orders | 13,877.16 | 52.9% |
| Regular Customers | 938 | 18.5 days | 5.8 orders | 2,179.40 | 23.0% |
| At-Risk Customers | 1,018 | 103.7 days | 3.1 orders | 1,452.36 | 16.6% |
| Dormant Low-Value Customers | 1,209 | 208.4 days | 1.2 orders | 277.22 | 3.8% |
| Low-Value / One-Time Customers | 834 | 27.0 days | 1.6 orders | 389.58 | 3.7% |

Main findings:

- A small group of 339 high-value loyal customers contributes 52.9% of total revenue.
- Regular customers make up 21.6% of customers and contribute 23.0% of revenue.
- At-risk customers still represent meaningful revenue potential, contributing 16.6% of revenue despite longer inactivity.
- Dormant low-value customers are the largest segment by customer count but contribute only 3.8% of revenue.
- Customer value is highly concentrated, making targeted retention more important than broad discounting.

## Business Recommendations

- High-Value Loyal Customers: prioritize VIP treatment, loyalty rewards, early product access, and personalized service.
- Regular Customers: increase basket size with product bundles, cross-selling, and targeted coupons.
- At-Risk Customers: run win-back campaigns using previous purchase history and time-limited offers.
- Dormant Low-Value Customers: use low-cost reactivation campaigns and avoid expensive discounts.
- Low-Value / One-Time Customers: encourage a second purchase through onboarding emails and simple follow-up offers.

## Technologies Used

- Python
- pandas
- numpy
- matplotlib
- scikit-learn
- openpyxl

## How to Run the Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run data cleaning:

```bash
python src/clean_data.py
```

Run exploratory data analysis:

```bash
python src/eda.py
```

Run customer segmentation:

```bash
python src/segment_customers.py
```

## Output Files and Charts

Processed data:

```text
data/processed/online_retail_cleaned.csv
data/processed/customer_segments.csv
```

Reports:

```text
outputs/reports/eda_summary.csv
outputs/reports/customer_segment_summary.csv
```

Charts:

```text
outputs/charts/monthly_revenue.png
outputs/charts/orders_by_month.png
outputs/charts/revenue_by_hour.png
outputs/charts/top_products_quantity.png
outputs/charts/top_products_revenue.png
outputs/charts/top_countries_revenue.png
outputs/charts/customer_spend_distribution.png
outputs/charts/kmeans_elbow.png
outputs/charts/customer_segments_count.png
outputs/charts/segment_revenue_contribution.png
outputs/charts/average_rfm_by_segment.png
```

## Resume Bullets

- Cleaned and prepared 541K+ online retail transactions using pandas, removing invalid purchases, cancelled invoices, duplicates, and missing customer records to produce a 392K-row analysis-ready dataset.
- Analyzed 18,532 orders across 4,338 customers using EDA and matplotlib, identifying monthly sales trends, top products, country-level revenue drivers, and customer spending patterns.
- Built RFM features and applied K-Means clustering with scaled log-transformed variables, segmenting 4,338 customers into 5 actionable groups for retention and marketing strategy.
- Identified a high-value loyal segment representing 7.8% of customers but 52.9% of revenue, enabling targeted VIP retention recommendations and more efficient campaign planning.
