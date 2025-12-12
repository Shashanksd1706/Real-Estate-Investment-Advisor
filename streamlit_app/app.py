# streamlit_app/app.py
import sys, os
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

import streamlit as st
import pandas as pd
import joblib

from streamlit_app.components import input_form
from src.utils import load_data

MODEL_CLASS = "models/classification_model.pkl"
MODEL_REG = "models/regression_model.pkl"
EDA_DIR = "eda_outputs"

st.set_page_config(page_title="Real Estate Investment Advisor", layout="wide")
st.title("🏡 Real Estate Investment Advisor")

# Load dataset (optional)
try:
    df = load_data()
except Exception:
    df = None

sample = input_form()

col1, col2 = st.columns([2,1])

with col1:
    st.header("Prediction")
    if st.button("Predict"):
        row = pd.DataFrame([sample])

        # engineered
        row["Price_per_SqFt"] = (row["Price_in_Lakhs"] * 100000) / row["Size_in_SqFt"]
        row["Age_of_Property"] = 2025 - row["Year_Built"]
        row["amenities_count"] = row["Amenities"].apply(lambda x: 0 if x in (None, "None", "") else len(str(x).split(",")))

        # select only the clean features (order doesn't matter - pipeline will handle)
        predict_cols = [
            "Size_in_SqFt","Price_in_Lakhs","Price_per_SqFt","Age_of_Property",
            "Floor_No","Total_Floors","amenities_count","BHK",
            "City","State","Locality","Property_Type","Availability_Status"
        ]
        # ensure all expected cols exist in row, if not add with default
        for c in predict_cols:
            if c not in row.columns:
                row[c] = 0 if c in ["Size_in_SqFt","Price_in_Lakhs","Price_per_SqFt","Age_of_Property","Floor_No","Total_Floors","amenities_count","BHK"] else "Unknown"

        # load models
        if not (os.path.exists(MODEL_CLASS) and os.path.exists(MODEL_REG)):
            st.error("Models not found. Run `python -m src.train` to train models (unified).")
        else:
            clf = joblib.load(MODEL_CLASS)
            reg = joblib.load(MODEL_REG)

            # Predict
            try:
                invest = clf.predict(row[predict_cols])[0]
                prob = None
                if hasattr(clf, "predict_proba"):
                    prob = clf.predict_proba(row[predict_cols])[0].max()
                future_price = reg.predict(row[predict_cols])[0]

                st.metric("Good Investment?", "YES" if int(invest) == 1 else "NO")
                if prob is not None:
                    st.write(f"Confidence: {prob:.2f}")
                st.metric("Estimated Price After 5 Years (Lakhs)", round(float(future_price), 2))
            except Exception as e:
                st.error(f"Prediction error: {e}")
                st.exception(e)

with col2:
    st.header("Quick Actions")
    if st.button("Show Sample Data"):
        if df is not None:
            st.dataframe(df.head(10))
        else:
            st.write("No dataset found.")
