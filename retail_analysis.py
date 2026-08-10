import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "retail_sales_raw.csv")
OUT = os.path.join(BASE, "outputs")
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(DATA)
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Cleaning
numeric_cols = ["unit_price", "discount_pct", "marketing_spend", "units_sold", "sales", "profit"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.drop_duplicates()
for col in ["unit_price", "discount_pct", "marketing_spend"]:
    df[col] = df[col].fillna(df[col].median())

df = df.dropna(subset=["date", "category", "region", "channel", "units_sold", "sales", "profit"])

# Derived features
df["month"] = df["date"].dt.month
df["day_of_week"] = df["date"].dt.dayofweek

# Summary tables
category_summary = (
    df.groupby("category", as_index=False)
      .agg(total_sales=("sales", "sum"),
           total_profit=("profit", "sum"),
           units_sold=("units_sold", "sum"))
      .sort_values("total_sales", ascending=False)
)
category_summary.to_csv(os.path.join(OUT, "category_summary.csv"), index=False)

region_summary = (
    df.groupby("region", as_index=False)
      .agg(total_sales=("sales", "sum"),
           total_profit=("profit", "sum"))
      .sort_values("total_sales", ascending=False)
)
region_summary.to_csv(os.path.join(OUT, "region_summary.csv"), index=False)

monthly = (
    df.set_index("date")
      .resample("ME")[["sales", "profit"]]
      .sum()
      .reset_index()
)
monthly.to_csv(os.path.join(OUT, "monthly_sales_profit.csv"), index=False)

# Visualization 1: sales by category
plt.figure(figsize=(9, 5))
plt.bar(category_summary["category"], category_summary["total_sales"])
plt.title("Total Sales by Product Category")
plt.xlabel("Category")
plt.ylabel("Sales")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "sales_by_category.png"), dpi=160)
plt.close()

# Visualization 2: monthly sales
plt.figure(figsize=(9, 5))
plt.plot(monthly["date"], monthly["sales"], marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "monthly_sales_trend.png"), dpi=160)
plt.close()

# Visualization 3: profit by region
region_profit = df.groupby("region")["profit"].sum().sort_values(ascending=False)
plt.figure(figsize=(8, 5))
plt.bar(region_profit.index, region_profit.values)
plt.title("Total Profit by Region")
plt.xlabel("Region")
plt.ylabel("Profit")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "profit_by_region.png"), dpi=160)
plt.close()

# Prediction model: predict sales
features = ["category", "region", "channel", "units_sold", "unit_price",
            "discount_pct", "marketing_spend", "month", "day_of_week"]
target = "sales"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

categorical = ["category", "region", "channel"]
numeric = [c for c in features if c not in categorical]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", "passthrough", numeric)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=250, random_state=42, max_depth=10, min_samples_leaf=2
    ))
])

model.fit(X_train, y_train)
pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

metrics = pd.DataFrame({
    "metric": ["MAE", "RMSE", "R2"],
    "value": [mae, rmse, r2]
})
metrics.to_csv(os.path.join(OUT, "model_metrics.csv"), index=False)

# Prediction vs actual
plt.figure(figsize=(7, 6))
plt.scatter(y_test, pred, alpha=0.65)
low = min(y_test.min(), pred.min())
high = max(y_test.max(), pred.max())
plt.plot([low, high], [low, high], linestyle="--")
plt.title("Actual vs Predicted Sales")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "actual_vs_predicted.png"), dpi=160)
plt.close()

print("Project analysis completed.")
print(f"Rows after cleaning: {len(df)}")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2: {r2:.3f}")
