import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

st.title("☀️ Solar Power Prediction App")

# Load model
model = joblib.load("solar_rf_model.pkl")

df = pd.read_csv("Plant_1_Generation_data.csv")

df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'], dayfirst=True)
df = df.sort_values(["SOURCE_KEY", "DATE_TIME"])

df['DAILY_YIELD_LAG1'] = df.groupby("SOURCE_KEY")['DAILY_YIELD'].shift(1)
df.dropna(inplace=True)

X = df[['DC_POWER', 'AC_POWER', 'DAILY_YIELD_LAG1']]
y_actual = df['DAILY_YIELD']

y_pred = model.predict(X)

# Show table
st.subheader("📊 Actual vs Predicted (first 20)")
result_df = pd.DataFrame({"Actual": y_actual.values, "Predicted": y_pred})
st.dataframe(result_df.head(20))

# Plot
st.subheader("📈 Actual vs Predicted Graph")
fig, ax = plt.subplots()
ax.plot(y_actual.values[:200], label="Actual")
ax.plot(y_pred[:200], label="Predicted")
ax.legend()
st.pyplot(fig)

# Predict today's generation
last_row = df.iloc[-1]
today_features = [[last_row['DC_POWER'], last_row['AC_POWER'], last_row['DAILY_YIELD']]]
today_pred = model.predict(today_features)[0]

st.success(f"☀️ Estimated Today's Generation: {today_pred:.2f} units")