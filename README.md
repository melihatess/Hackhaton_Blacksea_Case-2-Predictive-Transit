# Predictive Transit — Bus Delay Prediction Dataset
## Anadolu Hackathon 2026 | Case 2

---

## Overview

This dataset simulates urban bus transit operations in **Sivas, Turkey** during March 2025. It is designed to support machine learning models for:

- **Real-time bus arrival time prediction**
- **Passenger crowd estimation**
- **Transit delay analysis**

The dataset combines vehicle motion data (inspired by Yandex Shifts), weather observations, traffic conditions, and passenger flow information to create a realistic multi-modal prediction challenge.

**Geographic scope:** Sivas city center (39.60–39.80°N, 36.95–37.15°E)  
**Time period:** March 1–30, 2025  
**Bus lines:** 5 lines (L01–L05)  
**Total stops:** 62  
**Total trips:** ~13,400  
**Stop arrival observations:** ~4,500

---

## Dataset Files

### 1. `bus_stops.csv` — Static Stop Information (62 rows)

Metadata for all bus stops in the network.

| Column | Type | Description |
|--------|------|-------------|
| `stop_id` | string | Unique stop identifier (format: STP-LXX-NN) |
| `line_id` | string | Bus line ID (e.g., L01, L02) |
| `line_name` | string | Bus line name (e.g., "Merkez - Hastane") |
| `stop_sequence` | int | Position on route (1-indexed) |
| `latitude` | float | Geographic latitude |
| `longitude` | float | Geographic longitude |
| `stop_type` | string | Stop category: terminal, transfer_hub, university, hospital, market, residential, or regular |
| `is_terminal` | int (0/1) | 1 if first or last stop on the line |
| `is_transfer_hub` | int (0/1) | 1 if passengers can transfer to other lines here |
| `distance_from_prev_km` | float | Distance from previous stop (km) |
| `scheduled_travel_time_min` | float | Planned travel time from previous stop (minutes) |
| `shelter_available` | int (0/1) | 1 if covered shelter exists at stop |
| `bench_available` | int (0/1) | 1 if seating is available |

**Use case:** Join with arrival records for geographic and route context.

---

### 2. `bus_trips.csv` — Trip-Level Records (~13,440 rows)

One row per scheduled bus run (completed trip from first to last stop).

| Column | Type | Description |
|--------|------|-------------|
| `trip_id` | string | Unique trip identifier (format: TRP-XXXXX) |
| `line_id` | string | Bus line ID |
| `line_name` | string | Bus line name |
| `date` | date | Trip date (YYYY-MM-DD) |
| `day_of_week` | int | Day of week (0=Monday, 6=Sunday) |
| `is_weekend` | int (0/1) | 1 if Saturday or Sunday |
| `planned_departure` | datetime | Scheduled departure time from first stop |
| `actual_departure` | datetime | Real departure time from first stop |
| `departure_delay_min` | float | Delay at route start (minutes) |
| `planned_duration_min` | float | Total scheduled trip duration (minutes) |
| `actual_duration_min` | float | Real total trip duration (minutes) |
| `total_delay_min` | float | End-to-end delay: actual - planned (minutes) |
| `num_stops` | int | Number of stops on this line |
| `weather_condition` | string | Weather category: clear, cloudy, rain, snow, fog, or wind |
| `temperature_c` | float | Air temperature (°C) |
| `precipitation_mm` | float | Total precipitation during trip (mm) |
| `wind_speed_kmh` | float | Wind speed (km/h) |
| `humidity_pct` | float | Relative humidity (%) |
| `traffic_level` | string | Traffic condition: low, moderate, high, or congested |
| `speed_factor` | float | Composite travel speed multiplier [0–1]; lower = slower |
| `bus_capacity` | int | Total seats on bus (typically 60) |
| `avg_occupancy_pct` | float | Average load during trip (% of capacity) |

**Use case:** Understand trip-level patterns; join with stop arrivals for context.

---

### 3. `stop_arrivals.csv` — Per-Stop Arrival Records (~4,500 rows)

**Primary prediction target table.** One row per bus arrival at each stop.

| Column | Type | Description |
|--------|------|-------------|
| `observation_id` | string | Unique record identifier |
| `trip_id` | string | Foreign key to `bus_trips.csv` |
| `line_id` | string | Bus line ID |
| `stop_id` | string | Foreign key to `bus_stops.csv` |
| `stop_sequence` | int | Position on route |
| `stop_type` | string | Stop category (see `bus_stops.csv`) |
| `date` | date | Observation date |
| `day_of_week` | int | Day of week (0=Monday, 6=Sunday) |
| `hour_of_day` | int | Hour (0–23) |
| `time_bucket` | string | Time period (e.g., "06:00-09:00", "peak_morning") |
| `planned_arrival` | datetime | Scheduled arrival time at this stop |
| `actual_arrival` | datetime | Real arrival time at this stop |
| `delay_min` | float | Arrival delay in minutes (negative = early) |
| `is_delayed` | int (0/1) | 1 if delay > 2 minutes |
| `passengers_waiting` | int | Number of people at stop when bus arrives **[CROWD MODEL TARGET]** |
| `passengers_boarding` | int | Passengers who board at this stop |
| `passengers_alighting` | int | Passengers who exit at this stop |
| `dwell_time_min` | float | Time bus spends at stop (minutes) |
| `cumulative_delay_min` | float | Total delay accumulated from route start |
| `weather_condition` | string | Weather at observation time |
| `traffic_level` | string | Traffic condition at observation time |
| `speed_factor` | float | Speed multiplier at observation time |
| `minutes_to_next_bus` | int | Estimated gap to next bus on same line (minutes) |

**Use case:**
- **Arrival time prediction:** Predict `delay_min` using weather + traffic + temporal features
- **Crowd estimation:** Predict `passengers_waiting` at a stop
- **Real-time ETA:** Predict `minutes_to_next_bus` for user-facing apps

---

### 4. `passenger_flow.csv` — Aggregated Crowd Statistics (~3,500 rows)

Pre-aggregated statistics by stop × hour × day-of-week × weather. Useful for baseline models and exploratory analysis.

| Column | Type | Description |
|--------|------|-------------|
| `stop_id` | string | Stop identifier |
| `line_id` | string | Bus line ID |
| `stop_type` | string | Stop category |
| `hour_of_day` | int | Hour (0–23) |
| `day_of_week` | int | Day of week |
| `is_weekend` | int (0/1) | 1 if weekend |
| `time_bucket` | string | Time period label |
| `weather_condition` | string | Weather category |
| `avg_passengers_waiting` | float | Mean crowd size (people) |
| `avg_passengers_boarding` | float | Mean boardings per arrival |
| `avg_dwell_time_min` | float | Mean dwell time (minutes) |
| `sample_count` | int | Number of observations in this group |
| `std_passengers_waiting` | float | Standard deviation of crowd size |
| `max_passengers_waiting` | int | Peak crowd observed in this group |
| `crowding_level` | string | Category: empty, light, moderate, busy, or crowded |

**Use case:** Quick aggregated features for baseline models; understanding crowd patterns without row-level prediction.

---

### 5. `weather_observations.csv` — Weather Readings (300 records)

Point-in-time weather observations across the city.

| Column | Type | Description |
|--------|------|-------------|
| `obs_id` | string | Unique observation ID |
| `timestamp` | datetime | Observation time |
| `latitude` | float | Geographic latitude of sensor |
| `longitude` | float | Geographic longitude of sensor |
| `weather_condition` | string | Category: clear, cloudy, rain, snow, fog, wind |
| `temperature_c` | float | Temperature (°C) |
| `feels_like_c` | float | Perceived temperature (°C) |
| `precipitation_mm` | float | Rainfall amount (mm) |
| `precipitation_type` | string | Type: rain, snow, sleet, or mixed |
| `wind_speed_kmh` | float | Wind speed (km/h) |
| `wind_direction_deg` | int | Wind direction (0–359 degrees) |
| `humidity_pct` | float | Relative humidity (%) |
| `pressure_hpa` | float | Atmospheric pressure (hPa) |
| `visibility_km` | float | Visibility distance (km) |
| `road_surface` | string | Surface condition: dry, wet, icy, or snow_covered |
| `transit_delay_risk` | float | Composite weather-based delay risk [0–1] |
| `passenger_demand_multiplier` | float | Weather-driven crowd increase factor (multiplier) |

**Use case:** Join with bus arrivals by nearest timestamp for real-time weather context.

---

## Key Dataset Statistics

| Metric | Value |
|--------|-------|
| **Average arrival delay** | 8.2 minutes |
| **Trips with delay > 2 min** | 66.3% |
| **Average passengers waiting** | 34.2 people |
| **Max passengers at a stop** | 180 people |
| **Bus lines** | 5 |
| **Stops** | 62 |
| **Total trips** | 13,440 |
| **Total observations** | ~4,500 |
| **Time period** | March 1–30, 2025 |

---

## Suggested Machine Learning Tasks

### Task 1: Arrival Time Prediction
**Objective:** Predict `delay_min` at a specific stop.

- **Target variable:** `delay_min`
- **Input features:** hour, day_of_week, temperature_c, precipitation_mm, passengers_waiting, traffic_level, cumulative_delay_min
- **Model type:** Regression (Linear, Random Forest, Gradient Boosting, LSTM)
- **Evaluation metric:** **MAE** (Mean Absolute Error) — measures average prediction error in minutes
- **Business impact:** Help commuters plan departure time

### Task 2: Crowd Estimation
**Objective:** Predict `passengers_waiting` at a stop.

- **Target variable:** `passengers_waiting`
- **Input features:** hour, day_of_week, stop_type, weather_condition, is_weekend, traffic_level
- **Model type:** Regression (Linear, Random Forest)
- **Evaluation metric:** **RMSE** (Root Mean Square Error) — penalizes large errors
- **Business impact:** Optimize staff scheduling and vehicle capacity planning

### Task 3: Crowding Classification
**Objective:** Predict `crowding_level` (categorical).

- **Target variable:** `crowding_level` (empty, light, moderate, busy, crowded)
- **Input features:** Same as Task 2
- **Model type:** Classification (Logistic Regression, Random Forest, Gradient Boosting)
- **Evaluation metric:** F1-score (weighted for class imbalance)
- **Business impact:** Show crowding status in real-time app (visual indicator)

### Task 4: Next Bus ETA
**Objective:** Predict `minutes_to_next_bus`.

- **Target variable:** `minutes_to_next_bus`
- **Input features:** hour, day_of_week, stop_type, traffic_level, weather_condition
- **Model type:** Regression
- **Evaluation metric:** MAE
- **Business impact:** Real-time countdown for next bus in mobile app

---

## Data Quality & Assumptions

1. **Timestamps** are in local Turkey time (EET/EEST).
2. **Coordinates** are in WGS84 (latitude/longitude).
3. **Missing values** are minimal; `fillna(0)` or `fillna(mode)` is typically safe.
4. **Weather observations** are merged using nearest neighbor join (within ~5 min) due to sparse coverage.
5. **Delays** can be negative (early arrivals), especially for first stops.
6. **Passenger counts** are estimates; actual counts may vary ±5%.

---

## Getting Started: Quick Example

### Load and Explore Data
```python
import pandas as pd

# Load primary prediction table
arrivals = pd.read_csv('stop_arrivals.csv')

# Basic statistics
print(arrivals['delay_min'].describe())
print(arrivals['crowding_level'].value_counts())

# Time-based aggregation
hourly_delays = arrivals.groupby('hour_of_day')['delay_min'].mean()
print(hourly_delays)
```

### Prepare for Modeling
```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Feature selection
features = ['hour', 'day_of_week', 'temperature_c', 'precipitation_mm', 
            'passengers_waiting', 'traffic_level']
target = 'delay_min'

X = arrivals[features].fillna(0)
y = arrivals[target]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
from sklearn.metrics import mean_absolute_error
mae = mean_absolute_error(y_test, model.predict(X_test))
print(f"MAE: {mae:.2f} minutes")
```

---

## Submission Requirements

Per Anadolu Hackathon 2026 specifications:

1. **Prediction accuracy:**
   - Arrival delay prediction: **MAE ≤ 5 minutes** (target)
   - Passenger count estimation: **RMSE ≤ 15 people** (target)

2. **Interface responsiveness:**
   - Prediction delivery within **1 second** (UX criterion)
   - No model retraining during prediction phase

3. **Code quality:**
   - Clean, documented code
   - Reproducible results (fixed random seeds)
   - Proper error handling and input validation

---

## References & Inspiration

- **Yandex Shifts:** Vehicle motion prediction dataset (structure inspiration)
- **Public Transit Datasets:** GTFS standards (General Transit Feed Specification)
- **Weather Integration:** Real-world transit delay causality

---

## License & Attribution

This dataset is provided for Anadolu Hackathon 2026 participants. Use for competition and educational purposes only.

**Questions?** Contact the hackathon organizers or refer to the case brief.

---

## Changelog

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2025-03-01 | Initial dataset release for Case 2 |
| 1.1 | 2025-03-15 | Added passenger_flow.csv aggregations |

