import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="PM2.5 Forecast", layout="centered")

# Load saved pipeline
pipeline = joblib.load("lr_pipeline.pkl")
model = pipeline["model"]
scaler = pipeline["scaler"]
feature_cols = pipeline["feature_cols"]

st.title("Air Quality Forecasting 🌍")
st.write("Predict next-hour PM2.5 using Linear Regression")

# Weather inputs
st.subheader("Current Weather Conditions")

DEWP = st.number_input("Dew Point (°C)", value=0.0)
TEMP = st.number_input("Temperature (°C)", value=20.0)
PRES = st.number_input("Pressure (hPa)", value=1015.0)
Iws  = st.number_input("Wind Speed (m/s)", value=1.5)
Is   = st.number_input("Snow (Is)", value=0.0)
Ir   = st.number_input("Rain (Ir)", value=0.0)

hour  = st.slider("Hour", 0, 23, 12)
dow   = st.slider("Day of Week (0=Mon)", 0, 6, 3)
month = st.slider("Month", 1, 12, 6)

# Lag values
st.subheader("Previous PM2.5 Values")

pm_lag1  = st.number_input("PM2.5 1 hour ago", value=50.0)
pm_lag3  = st.number_input("PM2.5 3 hours ago", value=50.0)
pm_lag6  = st.number_input("PM2.5 6 hours ago", value=50.0)
pm_lag12 = st.number_input("PM2.5 12 hours ago", value=50.0)
pm_lag24 = st.number_input("PM2.5 24 hours ago", value=50.0)

pm_ma3  = st.number_input("3-hour Moving Average", value=50.0)
pm_ma24 = st.number_input("24-hour Moving Average", value=50.0)

# Wind direction
wd = st.selectbox("Wind Direction", ["NE", "NW", "SE", "cv"])

wd_NE = 1 if wd == "NE" else 0
wd_NW = 1 if wd == "NW" else 0
wd_SE = 1 if wd == "SE" else 0
wd_cv = 1 if wd == "cv" else 0

if st.button("Predict PM2.5"):

    input_df = pd.DataFrame([[
        DEWP, TEMP, PRES, Iws, Is, Ir,
        wd_NE, wd_NW, wd_SE, wd_cv,
        pm_lag1, pm_lag3, pm_lag6, pm_lag12, pm_lag24,
        pm_ma3, pm_ma24,
        hour, dow, month
    ]], columns=feature_cols)

    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]

    st.success(f"Predicted Next-Hour PM2.5: {prediction:.2f} µg/m³")

