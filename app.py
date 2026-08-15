from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import os
from google import genai


# ==================================================
# FLASK APP
# ==================================================

app = Flask(__name__)


# ==================================================
# LOAD FINAL ML MODEL
# ==================================================

MODEL_PATH = "model/sales_model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Please run train_model.py first."
    )

model = joblib.load(MODEL_PATH)


# ==================================================
# GEMINI CLIENT
# ==================================================

api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    client = genai.Client(api_key=api_key)
else:
    client = None


# ==================================================
# HOME PAGE
# ==================================================

@app.route("/")
def home():

    return render_template(
        "index.html",

        predicted_sales=0,

        total_sales=0,

        rows=0,

        avg_monthly_sales=0,

        latest_month_sales=0,

        previous_month_sales=0,

        growth_percentage=0,

        monthly_labels=[],

        monthly_values=[]
    )


# ==================================================
# UPLOAD CSV
# ==================================================

@app.route("/upload", methods=["POST"])
def upload_file():

    file = request.files.get("file")

    if not file:
        return "No file uploaded."


    try:

        # ==================================================
        # READ CSV
        # ==================================================

        df = pd.read_csv(file)


        # ==================================================
        # CHECK REQUIRED COLUMNS
        # ==================================================

        required_columns = [
            "Order Date",
            "Sales"
        ]

        for column in required_columns:

            if column not in df.columns:

                return (
                    f"Error: '{column}' column "
                    "is missing from CSV."
                )


        # ==================================================
        # TOTAL SALES
        # ==================================================

        total_sales = df["Sales"].sum()

        rows = len(df)


        # ==================================================
        # CONVERT DATE
        # ==================================================

        df["Order Date"] = pd.to_datetime(
            df["Order Date"],
            errors="coerce"
        )


        # Remove invalid dates

        df = df.dropna(
            subset=["Order Date"]
        )


        # ==================================================
        # MONTHLY SALES AGGREGATION
        # ==================================================

        monthly_sales = (

            df.groupby(
                df["Order Date"].dt.to_period("M")
            )["Sales"]

            .sum()

            .reset_index()
        )


        # Make sure data is sorted

        monthly_sales = monthly_sales.sort_values(
            "Order Date"
        ).reset_index(drop=True)


        # ==================================================
        # MONTHLY CHART DATA
        # ==================================================

        monthly_labels = (
            monthly_sales["Order Date"]
            .astype(str)
            .tolist()
        )

        monthly_values = (
            monthly_sales["Sales"]
            .round(2)
            .tolist()
        )


        # ==================================================
        # AVERAGE MONTHLY SALES
        # ==================================================

        avg_monthly_sales = (
            monthly_sales["Sales"].mean()
        )


        # ==================================================
        # LATEST MONTH SALES
        # ==================================================

        latest_month_sales = (
            monthly_sales.iloc[-1]["Sales"]
        )


        # ==================================================
        # PREVIOUS MONTH SALES
        # ==================================================

        if len(monthly_sales) >= 2:

            previous_month_sales = (
                monthly_sales.iloc[-2]["Sales"]
            )

        else:

            previous_month_sales = 0


        # ==================================================
        # MONTH-OVER-MONTH GROWTH
        # ==================================================

        if previous_month_sales != 0:

            growth_percentage = (

                (
                    latest_month_sales
                    - previous_month_sales
                )
                / previous_month_sales

            ) * 100

        else:

            growth_percentage = 0


        # ==================================================
        # CREATE ML FEATURES
        # ==================================================

        ml_data = monthly_sales.copy()


        # Month number

        ml_data["Month_Number"] = range(
            1,
            len(ml_data) + 1
        )


        # Calendar month

        ml_data["Month"] = (
            ml_data["Order Date"].dt.month
        )


        # Previous month

        ml_data["Previous_Month_Sales"] = (
            ml_data["Sales"].shift(1)
        )


        # 2 months ago

        ml_data["Sales_2_Months_Ago"] = (
            ml_data["Sales"].shift(2)
        )


        # 3 months ago

        ml_data["Sales_3_Months_Ago"] = (
            ml_data["Sales"].shift(3)
        )


        # 3 month moving average

        ml_data["Moving_Average_3"] = (

            ml_data["Sales"]
            .shift(1)
            .rolling(3)
            .mean()
        )


        # ==================================================
        # CHECK ENOUGH DATA
        # ==================================================

        if len(ml_data) < 4:

            return (
                "Not enough monthly data for prediction."
            )


        # ==================================================
        # NEXT MONTH FEATURES
        # ==================================================

        next_month_number = (
            len(ml_data) + 1
        )


        next_month = (
            ml_data["Month"].iloc[-1] % 12
        ) + 1


        next_month_features = pd.DataFrame(
            {
                "Month_Number": [
                    next_month_number
                ],

                "Month": [
                    next_month
                ],

                "Previous_Month_Sales": [
                    ml_data["Sales"].iloc[-1]
                ],

                "Sales_2_Months_Ago": [
                    ml_data["Sales"].iloc[-2]
                ],

                "Sales_3_Months_Ago": [
                    ml_data["Sales"].iloc[-3]
                ],

                "Moving_Average_3": [
                    ml_data["Sales"]
                    .iloc[-3:]
                    .mean()
                ]
            }
        )


        # ==================================================
        # PREDICT NEXT MONTH SALES
        # ==================================================

        prediction = model.predict(
            next_month_features
        )


        predicted_sales = round(
            float(prediction[0]),
            2
        )


        # ==================================================
        # RETURN DATA TO HTML
        # ==================================================

        return render_template(

            "index.html",

            predicted_sales=predicted_sales,

            total_sales=round(
                float(total_sales),
                2
            ),

            rows=rows,

            avg_monthly_sales=round(
                float(avg_monthly_sales),
                2
            ),

            latest_month_sales=round(
                float(latest_month_sales),
                2
            ),

            previous_month_sales=round(
                float(previous_month_sales),
                2
            ),

            growth_percentage=round(
                float(growth_percentage),
                2
            ),

            monthly_labels=monthly_labels,

            monthly_values=monthly_values
        )


    except Exception as e:

        return (
            f"Error while processing CSV: {str(e)}"
        )


# ==================================================
# AI BUSINESS INSIGHT
# ==================================================

@app.route(
    "/ai-insight",
    methods=["POST"]
)
def ai_insight():

    # ==================================================
    # CHECK GEMINI
    # ==================================================

    if client is None:

        return jsonify(
            {
                "error":
                "Gemini API key is not configured."
            }
        ), 500


    try:

        # ==================================================
        # GET DATA FROM FRONTEND
        # ==================================================

        data = request.get_json()


        total_sales = data.get(
            "sales",
            0
        )


        predicted_sales = data.get(
            "predicted_sales",
            0
        )


        avg_monthly_sales = data.get(
            "avg_monthly_sales",
            0
        )


        latest_month_sales = data.get(
            "latest_month_sales",
            0
        )


        previous_month_sales = data.get(
            "previous_month_sales",
            0
        )


        growth_percentage = data.get(
            "growth_percentage",
            0
        )


        # ==================================================
        # GEMINI PROMPT
        # ==================================================

        prompt = f"""

You are an AI Business Analyst
for a retail sales forecasting system.

Analyze the following sales information.

Total Dataset Sales:
${total_sales:,.2f}

Average Monthly Sales:
${avg_monthly_sales:,.2f}

Latest Month Sales:
${latest_month_sales:,.2f}

Previous Month Sales:
${previous_month_sales:,.2f}

Month-over-Month Growth:
{growth_percentage:.2f}%

Predicted Next Month Sales:
${predicted_sales:,.2f}


IMPORTANT RULES:

1. Never compare total dataset sales directly
with one month's predicted sales.

2. Compare the prediction mainly with:
   - Average monthly sales
   - Latest month sales
   - Previous month sales

3. If growth is negative, explain that sales
declined compared with the previous month.

4. If growth is positive, explain that sales
increased compared with the previous month.

5. Do not invent data.

6. Give practical business recommendations.

7. If the forecast is unusually different from
recent sales, mention that the forecast should
be validated before major business decisions.

Return exactly these 3 sections:

1. Sales Interpretation

Explain current sales performance.

2. Forecast Assessment

Compare predicted next month sales with
average monthly sales and recent sales.

3. Business Recommendation

Give 2-3 practical actions.

Keep the response concise and easy to understand.
"""


        # ==================================================
        # GEMINI API CALL
        # ==================================================

        response = client.models.generate_content(

            model="gemini-2.5-flash",

            contents=prompt
        )


        # ==================================================
        # RETURN AI RESPONSE
        # ==================================================

        return jsonify(
            {
                "insight": response.text
            }
        )


    except Exception as e:

        return jsonify(
            {
                "error": str(e)
            }
        ), 500


# ==================================================
# RUN FLASK
# ==================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )