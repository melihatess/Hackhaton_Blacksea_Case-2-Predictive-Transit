"""
Predictive Transit: Intelligent Bus Arrival Assistant
A Streamlit application for real-time bus delay prediction in Sivas, Turkey.

Features:
- Predicts bus arrival delays using machine learning
- Integrates weather and traffic data
- Provides user-friendly interface with real-time forecasts
"""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import streamlit as st
import os

# ============================================================================
# 1. MODEL PREPARATION & DATA LOADING
# ============================================================================

@st.cache_resource
def prepare_model():
    """
    Load, process, and train the Random Forest model for delay prediction.
    
    Process:
    1. Load arrival and weather datasets
    2. Convert timestamps and sort by date
    3. Merge datasets using nearest neighbor join
    4. Engineer features (hour, day of week, etc.)
    5. Train Random Forest regressor
    
    Returns:
        tuple: (trained_model, list_of_feature_names)
    """
    try:
        arrivals = pd.read_csv('stop_arrivals.csv')
        weather = pd.read_csv('weather_observations.csv')

    except FileNotFoundError as e:
        st.error(f"Data files not found: {e}")
        st.stop()
    
    # Convert timestamp columns to datetime objects
    arrivals['actual_arrival'] = pd.to_datetime(arrivals['actual_arrival'])
    weather['timestamp'] = pd.to_datetime(weather['timestamp'])
    
    # Sort by time to prepare for merge
    arrivals = arrivals.sort_values('actual_arrival')
    weather = weather.sort_values('timestamp')
    
    # Merge using nearest timestamp (within same observation time)
    df = pd.merge_asof(
        arrivals,
        weather,
        left_on='actual_arrival',
        right_on='timestamp',
        direction='nearest'
    )
    
    # ---- FEATURE ENGINEERING ----
    
    # Extract temporal features
    df['hour'] = df['actual_arrival'].dt.hour
    df['day_of_week'] = df['actual_arrival'].dt.dayofweek
    
    # Handle missing values
    df = df.fillna(0)
    
    # Encode categorical traffic levels as numeric values
    # low=1, moderate=2, high=3, congested=4
    if 'traffic_level' in df.columns:
        traffic_mapping = {
            'low': 1,
            'moderate': 2,
            'high': 3,
            'congested': 4
        }
        df['traffic_level'] = df['traffic_level'].map(traffic_mapping).fillna(1)
    
    # Define all potential features
    # Note: Only available features will be used for training
    potential_features = [
        'hour',
        'day_of_week',
        'temperature_c',
        'precipitation_mm',
        'passengers_waiting',
        'traffic_level'
    ]
    
    # Filter to only available features in dataset
    available_features = [col for col in potential_features if col in df.columns]
    
    # Prepare training data
    X = df[available_features]
    y = df['delay_min']
    
    # ---- MODEL TRAINING ----
    
    model = RandomForestRegressor(
        n_estimators=100,      # Number of decision trees
        random_state=42,       # For reproducibility
        n_jobs=-1,            # Use all CPU cores
        verbose=0
    )
    
    model.fit(X, y)
    
    st.success(f"✓ Model trained successfully with {len(available_features)} features")
    
    return model, available_features


# Load the model
model, selected_features = prepare_model()


# ============================================================================
# 2. STREAMLIT USER INTERFACE
# ============================================================================

# Page configuration
st.set_page_config(
    page_title="Predictive Transit",
    page_icon="🚌",
    layout="wide"
)

# Main title and description
st.title("🚌 Predictive Transit: Intelligent Bus Arrival Assistant")
st.markdown(
    """
    **Real-time bus delay prediction for Sivas city.**
    
    This application uses machine learning to predict bus arrival delays
    by analyzing weather conditions, traffic patterns, and temporal factors.
    """
)

# ---- SIDEBAR: USER INPUT ----

st.sidebar.header("📊 Enter Current Conditions")

# Time input
selected_hour = st.sidebar.slider(
    "What time is it?",
    min_value=0,
    max_value=23,
    value=12,
    step=1,
    help="Hour of the day (0-23)"
)

# Day of week input
day_names = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

selected_day = st.sidebar.selectbox(
    "Day of the week",
    options=list(range(7)),
    format_func=lambda x: day_names[x],
    help="Select the day of the week"
)

# Temperature input
temperature = st.sidebar.number_input(
    "Air temperature (°C)",
    value=15.0,
    step=0.5,
    help="Current temperature in Celsius"
)

# Precipitation input
precipitation = st.sidebar.number_input(
    "Precipitation (mm)",
    value=0.0,
    step=0.1,
    min_value=0.0,
    help="Current rainfall amount in millimeters"
)

# Passenger waiting input
passenger_count = st.sidebar.slider(
    "Passenger density at stop",
    min_value=0,
    max_value=50,
    value=10,
    step=1,
    help="Approximate number of people waiting"
)

# Traffic level input
traffic_text_options = [
    "Light (Low)",
    "Moderate",
    "Heavy (High)",
    "Congested"
]

traffic_text = st.sidebar.selectbox(
    "Traffic condition",
    options=traffic_text_options,
    help="Current traffic situation"
)

# Convert traffic text to numeric value that model understands
traffic_mapping = {
    "Light (Low)": 1,
    "Moderate": 2,
    "Heavy (High)": 3,
    "Congested": 4
}
traffic_numeric = traffic_mapping[traffic_text]

# ---- PREDICTION ----

# Prediction button
predict_button = st.sidebar.button(
    "🔮 Predict Arrival Time",
    use_container_width=True,
    type="primary"
)

if predict_button:
    # Prepare input data as DataFrame
    # Must match feature order used in training
    input_data = pd.DataFrame(
        [[
            selected_hour,
            selected_day,
            temperature,
            precipitation,
            passenger_count,
            traffic_numeric
        ]],
        columns=selected_features
    )
    
    # Make prediction
    predicted_delay = model.predict(input_data)[0]
    
    # Display results
    st.subheader("🤖 Artificial Intelligence Prediction")
    
    # Create columns for better layout
    col1, col2 = st.columns([2, 1])
    
    with col1:
        if predicted_delay < 1:
            st.success(
                f"✓ **Great news!** The bus will arrive **on time** or very shortly.\n\n"
                f"**Predicted delay:** {predicted_delay:.1f} minutes"
            )
        elif predicted_delay < 5:
            st.info(
                f"ℹ The bus is on its way. Expect approximately **{predicted_delay:.1f} minutes** of delay."
            )
        else:
            st.warning(
                f"⚠ **Caution!** Poor weather or traffic may cause "
                f"**{predicted_delay:.1f} minutes** of delay. Plan accordingly."
            )
    
    with col2:
        # Display input summary
        st.write("**Input Summary:**")
        st.metric("Hour", f"{selected_hour}:00")
        st.metric("Day", day_names[selected_day])
        st.metric("Temperature", f"{temperature}°C")
    
    # Additional insights
    st.divider()
    st.subheader("📈 Model Information")
    col3, col4 = st.columns(2)
    
    with col3:
        st.metric("Features used", len(selected_features))
        st.write(f"**Features:** {', '.join(selected_features)}")
    
    with col4:
        st.metric("Traffic Level", traffic_text)
        st.metric("Passengers waiting", passenger_count)


# ============================================================================
# 3. FOOTER / ADDITIONAL INFO
# ============================================================================

st.divider()
st.markdown(
    """
    ---
    **About this app:**
    - **Data source:** Sivas city transit system (March 2025)
    - **Model:** Random Forest Regressor (100 trees)
    - **Prediction target:** Bus arrival delay in minutes
    - **Accuracy metric:** Mean Absolute Error (MAE)
    
    *Disclaimer: Predictions are estimates based on historical patterns.*
    """
)
