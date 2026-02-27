import streamlit as st
import joblib
import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt

st.set_page_config(page_title="Smart City Traffic Dashboard", layout="wide")

model = joblib.load("traffic_model.pkl")

# Sidebar
with st.sidebar:
    st.title("🚦 Smart City ML")
    st.markdown("Traffic Forecasting Dashboard")
    st.markdown("---")
    st.info("Model: Random Forest Regressor")
    st.caption("Built for ML Internship Project")

# Header
st.title("🚦 Smart City Traffic Dashboard")
st.markdown("Real-time traffic volume estimation based on time-series modeling")

st.divider()

# INPUT SECTION
col1, col2 = st.columns(2)

with col1:
    st.subheader("📍 Location & Time")
    junction = st.selectbox("Junction", [1,2,3,4])
    hour = st.slider("Hour", 0, 23)
    day = st.slider("Day", 1, 31)
    month = st.slider("Month", 1, 12)
    weekday = st.slider("Weekday (0=Mon)", 0, 6)

with col2:
    st.subheader("⏳ Traffic History")
    lag_1 = st.number_input("Previous Hour Traffic", min_value=0)
    lag_2 = st.number_input("Two Hours Ago Traffic", min_value=0)
    lag_24 = st.number_input("Same Hour Yesterday", min_value=0)

st.divider()

# One-hot encoding
junction_2 = 1 if junction == 2 else 0
junction_3 = 1 if junction == 3 else 0
junction_4 = 1 if junction == 4 else 0

input_df = pd.DataFrame([{
    "Hour": hour,
    "Day": day,
    "Month": month,
    "Weekday": weekday,
    "Lag_1": lag_1,
    "Lag_2": lag_2,
    "Lag_24": lag_24,
    "Junction_2": junction_2,
    "Junction_3": junction_3,
    "Junction_4": junction_4
}])

if st.button("🚀 Run Traffic Forecast"):

    with st.spinner("Running ML Model..."):
        time.sleep(1)

    prediction = model.predict(input_df)[0]

    st.subheader("📊 Prediction Summary")

    kpi1, kpi2, kpi3 = st.columns(3)

    kpi1.metric("🚗 Predicted Vehicles", int(prediction))
    kpi2.metric("📍 Junction", junction)
    kpi3.metric("⏰ Hour", hour)

    # Traffic Status
    if prediction > 100:
        st.error("🔴 Heavy Traffic Expected")
    elif prediction < 30:
        st.success("🟢 Light Traffic Expected")
    else:
        st.warning("🟡 Moderate Traffic Expected")

    st.divider()

    # Trend Simulation Graph
    st.subheader("📈 Simulated Traffic Trend (Next 6 Hours)")

    simulated_trend = [prediction + np.random.randint(-10,10) for _ in range(6)]

    fig, ax = plt.subplots()
    ax.plot(range(1,7), simulated_trend, marker='o')
    ax.set_xlabel("Next Hours")
    ax.set_ylabel("Estimated Vehicles")
    st.pyplot(fig)

st.divider()

st.markdown("""
---
### 🚀 Dashboard Features
- Time-Series ML Model
- Lag Feature Engineering
- Real-Time Prediction
- Traffic Status Indicator
- Trend Simulation

Developed by Channaveer | ML Internship Project
""")