# Real-World Data Project – Retail Sales Analysis

**Thiranex Internship – Task 4**

## Project Overview
This project demonstrates an end-to-end retail data analysis and sales prediction workflow. It covers data preparation, exploratory summaries, visualizations, and a machine-learning model for predicting sales.

### Important note about the dataset
The Thiranex Task 4 page asks the intern to choose a domain-specific dataset but does not provide a raw dataset in the task card. Therefore, this repository uses a **synthetic retail sales dataset created for learning and demonstration**. It is not presented as real Thiranex company data.

## Objectives
- Clean and validate retail sales data.
- Analyze sales and profit by category and region.
- Study monthly sales trends.
- Build a Random Forest regression model to predict sales.
- Evaluate model performance with MAE, RMSE, and R².
- Present findings through visualizations.

## Project Structure
```text
thiranex-task4-retail-data-project/
├── data/
│   └── retail_sales_raw.csv
├── outputs/
│   ├── category_summary.csv
│   ├── region_summary.csv
│   ├── monthly_sales_profit.csv
│   ├── model_metrics.csv
│   ├── sales_by_category.png
│   ├── monthly_sales_trend.png
│   ├── profit_by_region.png
│   └── actual_vs_predicted.png
├── retail_analysis.py
├── requirements.txt
└── README.md
```

## Tools & Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Workflow
1. Load the retail dataset.
2. Remove duplicates and handle missing numeric values using median imputation.
3. Create date-based features.
4. Generate category, region, and monthly summaries.
5. Create business-focused visualizations.
6. Split the data into training and test sets.
7. Train a Random Forest regression model.
8. Evaluate predictions using MAE, RMSE, and R².
9. Save results and charts in the `outputs` folder.

## Key Business Questions
- Which product categories generate the most sales?
- Which regions contribute the most profit?
- How do sales change across the year?
- How accurately can sales be predicted from product, channel, pricing, discount, marketing, and time-related features?

## Conclusions
The analysis is designed to identify high-performing categories and regions, observe sales seasonality, and demonstrate how operational variables can be used for sales prediction. The generated charts and evaluation metrics provide a compact business-oriented view of the results.

## How to Run
```bash
pip install -r requirements.txt
python retail_analysis.py
```

The script reads the CSV from `data/` and writes analysis tables, charts, and model metrics to `outputs/`.
