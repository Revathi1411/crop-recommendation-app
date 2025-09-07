# streamlit_crop_app.py
import streamlit as st
import pandas as pd
import requests
import pickle
import datetime

# -------------------------------
# App Title & Description
# -------------------------------
st.set_page_config(page_title="AI Crop Recommendation", page_icon="🌾", layout="wide")
st.title("🌾 AI Crop Recommendation System")
st.markdown("### 🤖 Get the best crop suggestions based on soil & weather conditions")

# -------------------------------
# Load trained model
# -------------------------------
with open("crop_model.pkl", "rb") as file:
    model = pickle.load(file)

# -------------------------------
# Crop data (expandable)
# -------------------------------
crop_yields = {
    'rice': 35, 'wheat': 24, 'maize': 19.4, 'mango': 15, 'jute': 12, 'coffee': 10,
    'cotton': 20, 'sugarcane': 40, 'banana': 30, 'apple': 12, 'grapes': 18
}
crop_prices = {
    'rice': 3460, 'wheat': 2543, 'maize': 1940, 'mango': 5000, 'jute': 4200, 'coffee': 6000,
    'cotton': 5500, 'sugarcane': 3100, 'banana': 1500, 'apple': 7000, 'grapes': 4500
}

# -------------------------------
# Sidebar Inputs
# -------------------------------
st.sidebar.header("🧪 Enter Soil & Rainfall Data")

N = st.sidebar.slider("Nitrogen (N)", 0, 200, 90)
P = st.sidebar.slider("Phosphorus (P)", 0, 200, 42)
K = st.sidebar.slider("Potassium (K)", 0, 200, 43)
ph = st.sidebar.slider("Soil pH", 0.0, 14.0, 6.5, step=0.1)
rainfall = st.sidebar.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=100.0)

city = st.sidebar.text_input("🌍 Enter City", "Bengaluru")

# -------------------------------
# Fetch Weather
# -------------------------------
API_KEY = "YOUR_OPENWEATHER_API_KEY"  # Replace with your key
weather_url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"

response = requests.get(weather_url)
if response.status_code == 200:
    data_weather = response.json()
    temperature = data_weather["main"]["temp"]
    humidity = data_weather["main"]["humidity"]
    st.sidebar.success(f"🌡 {temperature}°C | 💧 {humidity}%")
else:
    st.sidebar.error("⚠ Could not fetch weather. Using defaults.")
    temperature, humidity = 25.0, 60

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔍 Predict Best Crop"):
    input_df = pd.DataFrame([{
        "N": N, "P": P, "K": K, "temperature": temperature,
        "humidity": humidity, "ph": ph, "rainfall": rainfall
    }])

    prediction = model.predict(input_df)[0]

    # Results UI
    st.subheader("📊 Prediction Result")
    st.success(f"✅ Recommended Crop: **{prediction.capitalize()}**")

    yield_est = crop_yields.get(prediction, 10)
    profit = crop_prices.get(prediction, 2000) * yield_est

    col1, col2 = st.columns(2)
    with col1:
        st.info(f"🌱 **Estimated Yield:** {yield_est} quintals/acre")
    with col2:
        st.success(f"💰 **Estimated Income:** {profit:,} INR/acre")

    # -------------------------------
    # Save History
    # -------------------------------
    history_data = {
        "Date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "City": city,
        "Temperature": temperature,
        "Humidity": humidity,
        "Rainfall": rainfall,
        "Crop": prediction,
        "Yield (q/acre)": yield_est,
        "Income (INR/acre)": profit
    }
    history_df = pd.DataFrame([history_data])

    try:
        old_history = pd.read_csv("prediction_history.csv")
        history_df = pd.concat([old_history, history_df], ignore_index=True)
    except FileNotFoundError:
        pass

    history_df.to_csv("prediction_history.csv", index=False)

    # Show history
    st.subheader("📜 Prediction History")
    st.dataframe(history_df.tail(5))  # Show last 5 entries
