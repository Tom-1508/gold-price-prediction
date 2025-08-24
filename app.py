# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics

# -------------------------
# Page Config
# -------------------------
st.set_page_config(page_title="Gold Price Prediction", page_icon="🏆", layout="wide")

# -------------------------
# Title
# -------------------------
st.title("🏆 Gold Price Prediction App")
st.markdown("An interactive machine learning app to analyze and predict **Gold Prices (GLD)** using market indicators.")

# -------------------------
# Load Data
# -------------------------
@st.cache_data
def load_data():
    return pd.read_csv("gld_price_data.csv")

df = load_data()

st.subheader("📂 Dataset Preview")
st.dataframe(df.head())

# -------------------------
# Data Overview
# -------------------------
st.subheader("📊 Dataset Info")
col1, col2 = st.columns(2)

with col1:
    st.write("Shape of dataset:", df.shape)
    st.write("Missing values per column:")
    st.write(df.isnull().sum())

with col2:
    st.write("Statistical Summary:")
    st.write(df.describe())

# -------------------------
# Correlation Analysis
# -------------------------
st.subheader("🔗 Correlation Heatmap")
corr = df.drop('Date', axis=1).corr()
fig, ax = plt.subplots(figsize=(8,6))
sns.heatmap(corr, cbar=True, square=True, fmt='.1f', annot=True, annot_kws={'size':8}, cmap="Blues", ax=ax)
st.pyplot(fig)

st.subheader("📌 Correlation with Gold Price (GLD)")
st.bar_chart(corr['GLD'])

# -------------------------
# Distribution Plot
# -------------------------
st.subheader("📈 Distribution of Gold Price (GLD)")
fig, ax = plt.subplots()
sns.histplot(df['GLD'], kde=True, color="green", ax=ax)
st.pyplot(fig)

# -------------------------
# Model Training
# -------------------------
X = df.drop(['Date','GLD'], axis=1)
Y = df['GLD']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)

regressor = RandomForestRegressor(n_estimators=100, random_state=2)
regressor.fit(X_train, Y_train)

# Prediction
y_pred = regressor.predict(X_test)

# Evaluation
r2 = metrics.r2_score(Y_test, y_pred)
st.subheader("⚙️ Model Performance")
st.write(f"**R² Score:** {r2:.4f}")

# Actual vs Predicted Plot
st.subheader("📊 Actual vs Predicted Gold Prices")
fig, ax = plt.subplots()
plt.plot(list(Y_test), color="blue", label="Actual")
plt.plot(y_pred, color="green", label="Predicted")
plt.title("Actual vs Predicted Gold Price")
plt.xlabel("Samples")
plt.ylabel("GLD Price")
plt.legend()
st.pyplot(fig)

# -------------------------
# User Input Prediction
# -------------------------
st.subheader("🔮 Try It Yourself - Predict Gold Price")

spx = st.number_input("S&P 500 Index (SPX)", min_value=0.0, value=3000.0)
uso = st.number_input("US Oil Price (USO)", min_value=0.0, value=50.0)
slv = st.number_input("Silver Price (SLV)", min_value=0.0, value=15.0)
eurusd = st.number_input("EUR/USD Exchange Rate", min_value=0.0, value=1.1)

if st.button("Predict Gold Price"):
    input_data = np.array([[spx, uso, slv, eurusd]])
    prediction = regressor.predict(input_data)
    st.success(f"Predicted Gold Price: **{prediction[0]:.2f} USD**")
