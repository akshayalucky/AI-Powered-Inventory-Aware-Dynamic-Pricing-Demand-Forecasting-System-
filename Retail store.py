import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from geopy.geocoders import Nominatim
from geopy.distance import geodesic
import folium
from streamlit_folium import st_folium
import os

st.set_page_config(page_title="🚦 AI Travel Time Predictor", layout="wide")

theme = st.sidebar.radio("🎨 Choose Theme", ["Light", "Dark", "Road Background"])

if theme == "Dark":
    st.markdown("""
        <style>
        .stApp { background-color: #1E1E1E; color: white; }
        label, .stTextInput, .stSelectbox, .stNumberInput, .stTextArea, .stCheckbox { color: white !important; }
        .stTextInput input, .stSelectbox div, .stNumberInput input, .stTextArea textarea { background-color: #333 !important; color: white !important; }
        .stDownloadButton button, .stButton button { background-color: #444 !important; color: white !important; border: 1px solid #666 !important; }
        </style>
    """, unsafe_allow_html=True)
    card_bg = "#2b2b2b"
    card_text = "#FFD700"
elif theme == "Road Background":
    st.markdown("""
        <style>
        .stApp {
            background: linear-gradient(rgba(0,0,0,0.85), rgba(0,0,0,0.85)), 
            url("https://images.unsplash.com/photo-1501785888041-af3ef285b470") no-repeat center center fixed;
            background-size: cover; color: #00FFFF;
        }
        h1,h2,h3,h4,h5,h6,label,.stCheckbox,.stMarkdown,.stTextInput label,.stSelectbox label,.stNumberInput label { color: #00FFFF !important; }
        .stTextInput input, .stSelectbox div, .stNumberInput input, .stTextArea textarea { background-color: #333 !important; color: #00FFFF !important; }
        .stDownloadButton button, .stButton button { background-color: #444 !important; color: #00FFFF !important; border: 1px solid #666 !important; }
        </style>
    """, unsafe_allow_html=True)
    card_bg = "rgba(0,0,0,0.7)"
    card_text = "#00FFFF"
else:
    card_bg = "#ffffff"
    card_text = "black"

if "history" not in st.session_state:
    st.session_state.history = pd.DataFrame(columns=["Source", "Destination", "Distance (km)",
                                                     "Predicted Time (min)", "Traffic Level", "Best Route"])

geolocator = Nominatim(user_agent="travel_app")
@st.cache_data
def get_location(place):
    try:
        return geolocator.geocode(place)
    except:
        return None

tab1, tab2, tab3, tab4 = st.tabs(["📂 Dataset", "⚡ Prediction", "📜 Results & Routes", "🗺️ Map View"])

with tab1:
    st.header("📂 Upload Dataset")
    uploaded_file = st.file_uploader("Upload your dataset (CSV)", type=["csv"])
    df, encoders, scaler, time_model, traffic_model, traffic_encoder = None, {}, None, None, None, None

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success("✅ Dataset uploaded successfully!")
        if st.checkbox("👀 Show Dataset Preview"):
            st.dataframe(df.head())

        for col in df.select_dtypes(include="object").columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

        possible_time_cols = ["TotalTime", "travel_time", "TravelTime"]
        target_time = next((c for c in possible_time_cols if c in df.columns), None)

        if target_time:
            y_time = df[target_time]
            X = df.drop(columns=[target_time])
            if "TrafficLevel" in df.columns:
                y_traffic = df["TrafficLevel"]
                X = X.drop(columns=["TrafficLevel"])
            else:
                y_traffic = None

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_time, test_size=0.2, random_state=42)

            time_model = LinearRegression().fit(X_train, y_train)

            if y_traffic is not None:
                traffic_model = RandomForestClassifier(random_state=42).fit(X_train, y_traffic)
                traffic_encoder = encoders.get("TrafficLevel", None)

            y_pred = time_model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)

            st.markdown(f"""
                <div style="background-color:{card_bg};color:{card_text};
                            padding:20px;border-radius:15px;margin:10px 0;box-shadow:2px 2px 10px rgba(0,0,0,0.7);">
                    <h3>📊 Model Performance</h3>
                    <p><b>MAE:</b> {mae:.2f}</p>
                    <p><b>RMSE:</b> {rmse:.2f}</p>
                    <p><b>R²:</b> {r2:.2f}</p>
                </div>
            """, unsafe_allow_html=True)
with tab2:
    st.header("⚡ Predict Travel Time")

    source = st.text_input("Source", "Chennai, India")
    destination = st.text_input("Destination", "Madurai, India")

    loc1 = get_location(source)
    loc2 = get_location(destination)
    if loc1 and loc2:
        distance = geodesic((loc1.latitude, loc1.longitude), (loc2.latitude, loc2.longitude)).km
        st.success(f"📏 Auto Distance: {distance:.2f} km")
    else:
        distance = st.number_input("Distance (km)", min_value=1.0, max_value=1000.0, value=10.0)
        if not loc1 or not loc2:
            st.warning("⚠️ Could not fetch distance automatically. Please enter manually.")

    weather = st.selectbox("Weather", ["Clear", "Rainy", "Foggy", "Snowy"])
    road_condition = st.selectbox("Road Condition", ["Good", "Moderate", "Bad"])
    traffic_level = st.selectbox("Traffic Level", ["Low", "Medium", "High"])
    climate = st.selectbox("Climate", ["Tropical", "Dry", "Temperate", "Continental"])
    speed = st.slider("Average Speed (km/h)", 20, 120, 60, 5)

    if st.button("🚀 Predict"):
        if time_model:  
            input_df = pd.DataFrame({"Distance": [distance], "Weather": [weather],
                                     "RoadCondition": [road_condition], "TrafficLevel": [traffic_level],
                                     "Climate": [climate]})
            for col in input_df.columns:
                if col in encoders:
                    input_df[col] = encoders[col].transform(input_df[col])

            input_scaled = scaler.transform(input_df.reindex(columns=df.drop(columns=[target_time]).columns, fill_value=0))
            pred_time = time_model.predict(input_scaled)[0]
            if traffic_model:
                pred_traffic_encoded = traffic_model.predict(input_scaled)[0]
                pred_traffic = traffic_encoder.inverse_transform([pred_traffic_encoded])[0] if traffic_encoder else pred_traffic_encoded
            else:
                pred_traffic = traffic_level
        else: 
            pred_time = (distance / speed) * 60
            pred_traffic = traffic_level

        routes = {
            "Route A": {"time": pred_time, "condition": "Main highway, direct route"},
            "Route B": {"time": pred_time * 1.2, "condition": "Longer but less traffic"},
            "Route C": {"time": pred_time * 1.5, "condition": "Scenic route, low congestion"}
        }
        if pred_traffic == "High" or road_condition == "Bad":
            best_route = "Route B"
        elif weather in ["Rainy", "Foggy", "Snowy"]:
            best_route = "Route C"
        else:
            best_route = "Route A"

        # Styled cards
        for value, label in [(f"{pred_time:.2f} minutes", "Predicted Travel Time"),
                             (pred_traffic, "Predicted Traffic Level"),
                             (best_route, "Recommended Route")]:
            st.markdown(f"""
                <div style="background-color:{card_bg};color:{card_text};
                            padding:20px;border-radius:15px;text-align:center;margin:10px 0;
                            box-shadow:2px 2px 10px rgba(0,0,0,0.7);">
                    <h2 style="color:{card_text};">{value}</h2>
                    <p>{label}</p>
                </div>
            """, unsafe_allow_html=True)

        st.session_state.history = pd.concat([st.session_state.history,
                                              pd.DataFrame([[source, destination, distance,
                                                             round(pred_time, 2), pred_traffic, best_route]],
                                                           columns=st.session_state.history.columns)],
                                             ignore_index=True)


with tab3:
    st.header("📜 Prediction History & Routes")
    if not st.session_state.history.empty:
        st.dataframe(st.session_state.history)

        csv = st.session_state.history.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download CSV", csv, "predictions.csv", "text/csv")

        excel_path = "predictions.xlsx"
        st.session_state.history.to_excel(excel_path, index=False)
        with open(excel_path, "rb") as f:
            st.download_button("⬇️ Download Excel", f, "predictions.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else:
        st.info("No predictions yet!")


with tab4:
    st.header("🗺️ Map View")
    if not st.session_state.history.empty:
        last = st.session_state.history.iloc[-1]
        loc1 = get_location(last["Source"])
        loc2 = get_location(last["Destination"])

        if loc1 and loc2:
           
            if theme == "Dark":
                tiles = "CartoDB dark_matter"
                line_color = "yellow"
            elif theme == "Road Background":
                tiles = "OpenStreetMap"
                line_color = "cyan"
            else:
                tiles = "OpenStreetMap"
                line_color = "blue"

            m = folium.Map(
                location=[(loc1.latitude + loc2.latitude)/2, (loc1.longitude + loc2.longitude)/2],
                zoom_start=6,
                tiles=tiles
            )

            folium.CircleMarker(
                [loc1.latitude, loc1.longitude],
                radius=10,
                color="green",
                fill=True,
                fill_opacity=0.7,
                tooltip=f"Source: {last['Source']}"
            ).add_to(m)

            folium.CircleMarker(
                [loc2.latitude, loc2.longitude],
                radius=10,
                color="red",
                fill=True,
                fill_opacity=0.7,
                tooltip=f"Destination: {last['Destination']}"
            ).add_to(m)

            folium.PolyLine(
                [(loc1.latitude, loc1.longitude), (loc2.latitude, loc2.longitude)],
                color=line_color,
                weight=5,
                opacity=0.9
            ).add_to(m)

            st_folium(m, width=700, height=500)
        else:
            st.warning(f"⚠️ Could not find location: {last['Source']} or {last['Destination']}")
    else:
        st.info("Run a prediction first to see map.")
