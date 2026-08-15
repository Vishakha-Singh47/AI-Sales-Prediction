import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==================================================
# 1. LOAD DATA
# ==================================================

df = pd.read_csv("data/train.csv")

print("\nOriginal Data:")
print(df.head())

print("\nTotal Records:", len(df))


# ==================================================
# 2. CHECK REQUIRED COLUMNS
# ==================================================

required_columns = [
    "Order Date",
    "Sales"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Required column '{column}' not found in dataset."
        )


# ==================================================
# 3. CONVERT DATE
# ==================================================

df["Order Date"] = pd.to_datetime(
    df["Order Date"],
    errors="coerce"
)

df = df.dropna(
    subset=["Order Date"]
)


# ==================================================
# 4. MONTHLY SALES AGGREGATION
# ==================================================

monthly_sales = (

    df.groupby(
        df["Order Date"].dt.to_period("M")
    )["Sales"]

    .sum()

    .reset_index()
)


# Sort by date

monthly_sales = monthly_sales.sort_values(
    "Order Date"
).reset_index(drop=True)


print("\nMonthly Sales:")
print(monthly_sales)


# ==================================================
# 5. CREATE TIME FEATURES
# ==================================================

monthly_sales["Month_Number"] = range(
    1,
    len(monthly_sales) + 1
)


monthly_sales["Month"] = (
    monthly_sales["Order Date"].dt.month
)


# ==================================================
# 6. CREATE LAG FEATURES
# ==================================================

monthly_sales["Previous_Month_Sales"] = (
    monthly_sales["Sales"].shift(1)
)


monthly_sales["Sales_2_Months_Ago"] = (
    monthly_sales["Sales"].shift(2)
)


monthly_sales["Sales_3_Months_Ago"] = (
    monthly_sales["Sales"].shift(3)
)


# ==================================================
# 7. 3-MONTH MOVING AVERAGE
# ==================================================

monthly_sales["Moving_Average_3"] = (

    monthly_sales["Sales"]
    .shift(1)
    .rolling(3)
    .mean()
)


# ==================================================
# 8. REMOVE NaN ROWS
# ==================================================

monthly_sales = monthly_sales.dropna().reset_index(
    drop=True
)


print("\nFeature Engineered Data:")
print(monthly_sales)


# ==================================================
# 9. SELECT FEATURES
# ==================================================

features = [

    "Month_Number",

    "Month",

    "Previous_Month_Sales",

    "Sales_2_Months_Ago",

    "Sales_3_Months_Ago",

    "Moving_Average_3"
]


X = monthly_sales[features]

y = monthly_sales["Sales"]


print("\nFeatures Used:")
print(features)


# ==================================================
# 10. TIME-BASED TRAIN / TEST SPLIT
# ==================================================

split_index = int(
    len(monthly_sales) * 0.8
)


X_train = X.iloc[:split_index]

X_test = X.iloc[split_index:]


y_train = y.iloc[:split_index]

y_test = y.iloc[split_index:]


print("\n====================================")
print("TRAIN / TEST SPLIT")
print("====================================")

print(
    "Training Records:",
    len(X_train)
)

print(
    "Testing Records:",
    len(X_test)
)


# ==================================================
# 11. RANDOM FOREST MODEL
# ==================================================

model = RandomForestRegressor(

    n_estimators=300,

    max_depth=10,

    min_samples_split=2,

    min_samples_leaf=1,

    random_state=42,

    n_jobs=-1
)


# ==================================================
# 12. TRAIN MODEL
# ==================================================

print("\nTraining Random Forest...")

model.fit(
    X_train,
    y_train
)

print("Training completed!")


# ==================================================
# 13. TEST PREDICTION
# ==================================================

predictions = model.predict(
    X_test
)


# ==================================================
# 14. MODEL EVALUATION
# ==================================================

mae = mean_absolute_error(
    y_test,
    predictions
)


rmse = mean_squared_error(
    y_test,
    predictions
) ** 0.5


r2 = r2_score(
    y_test,
    predictions
)


print("\n====================================")
print("RANDOM FOREST MODEL EVALUATION")
print("====================================")


print(
    "MAE      :",
    round(mae, 2)
)


print(
    "RMSE     :",
    round(rmse, 2)
)


print(
    "R2 Score :",
    round(r2, 4)
)


print("====================================")


# ==================================================
# 15. ACTUAL VS PREDICTED
# ==================================================

comparison = pd.DataFrame({

    "Actual Sales":
        y_test.values,

    "Predicted Sales":
        predictions.round(2)

})


print("\nActual vs Predicted:")

print(comparison)


# ==================================================
# 16. PLOT ACTUAL VS PREDICTED
# ==================================================

plt.figure(
    figsize=(12, 6)
)


plt.plot(

    range(len(y_test)),

    y_test.values,

    marker="o",

    label="Actual Sales"
)


plt.plot(

    range(len(predictions)),

    predictions,

    marker="o",

    label="Predicted Sales"
)


plt.title(
    "Random Forest - Actual vs Predicted Sales"
)


plt.xlabel(
    "Test Month"
)


plt.ylabel(
    "Sales"
)


plt.legend()


plt.tight_layout()


plt.show()


# ==================================================
# 17. TRAIN FINAL MODEL ON FULL DATA
# ==================================================

print("\nTraining final model on full dataset...")


final_model = RandomForestRegressor(

    n_estimators=300,

    max_depth=10,

    min_samples_split=2,

    min_samples_leaf=1,

    random_state=42,

    n_jobs=-1
)


final_model.fit(
    X,
    y
)


print(
    "Final model training completed!"
)


# ==================================================
# 18. SAVE MODEL
# ==================================================

os.makedirs(
    "model",
    exist_ok=True
)


model_path = (
    "model/sales_model.pkl"
)


joblib.dump(
    final_model,
    model_path
)


# ==================================================
# 19. FINAL MESSAGE
# ==================================================

print("\n====================================")
print("FINAL MODEL SAVED SUCCESSFULLY!")
print("====================================")

print(
    "Location:",
    model_path
)

print(
    "Features:",
    features
)

print(
    "Model: Random Forest Regressor"
)

print("====================================")