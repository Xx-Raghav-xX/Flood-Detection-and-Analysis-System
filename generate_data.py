"""
Flood Detection System — Synthetic Data Generator
Author: Raghav Chhabra
Generates 500 rows of realistic sensor data with daily temperature
cycles and simulated flood events for ML training.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)
ROWS = 500

# --- 1. TIMESTAMPS: Every 20 minutes across ~7 days ---
base_time = datetime(2026, 3, 29, 0, 0, 0)
timestamps = [base_time + timedelta(minutes=i * 20) for i in range(ROWS)]

# --- 2. TEMPERATURE: Sinusoidal daily pattern + wide range for real LM35 sensor ---
hours = np.array([(t.hour + t.minute / 60) for t in timestamps])
# Peak at ~2 PM (hour 14), trough at ~4 AM (hour 4)
# Range: 0°C to 45°C to cover real LM35 readings (which can read very low)
temp = 22 + 12 * np.sin((hours - 8) * np.pi / 12) + np.random.normal(0, 4, ROWS)
temp = np.clip(np.round(temp, 2), 0, 45)

# --- 3. WATER LEVEL: Mostly low with flood spike events ---
water = np.random.uniform(2, 18, ROWS)  # Base: calm 2-18cm

# Simulate 4 flood events at different intensities
flood_events = [
    {"center": 75,  "intensity": 85, "spread": 12},  # Moderate flood
    {"center": 180, "intensity": 95, "spread": 18},  # Major flood
    {"center": 310, "intensity": 70, "spread": 10},  # Minor flood
    {"center": 430, "intensity": 90, "spread": 15},  # Severe flood
]

for event in flood_events:
    c, intensity, spread = event["center"], event["intensity"], event["spread"]
    for i in range(max(0, c - spread), min(ROWS, c + spread)):
        distance = abs(i - c)
        # Bell curve shaped flood event
        spike = max(0, intensity * np.exp(-0.5 * (distance / (spread / 3)) ** 2))
        spike += np.random.normal(0, 3)  # Noise
        water[i] += max(0, spike)

water = np.clip(np.round(water, 2), 0, 100)

# --- 4. FLOOD RISK: Derived from water level (0.0 to 1.0) ---
risk = (water / 100) + np.random.normal(0, 0.02, ROWS)
risk = np.clip(np.round(risk, 2), 0.0, 1.0)

# --- 5. SAVE ---
df = pd.DataFrame({
    "timestamp": [t.strftime("%Y-%m-%d %H:%M:%S") for t in timestamps],
    "temperature": temp,
    "water_level": water,
    "flood_risk": risk,
})

df.to_csv("flood_data.csv", index=False)

# --- 6. SUMMARY ---
print("=" * 50)
print("  🌊 FLOOD DATA GENERATOR")
print("=" * 50)
print(f"  Rows generated  : {ROWS}")
print(f"  Time span        : {timestamps[0].date()} → {timestamps[-1].date()}")
print(f"  Temperature range: {temp.min():.1f}°C  → {temp.max():.1f}°C")
print(f"  Water level range: {water.min():.1f}cm → {water.max():.1f}cm")
print(f"  Flood events     : {len(flood_events)}")
print(f"  High risk readings (>0.7): {(risk > 0.7).sum()}")
print("=" * 50)
print("  ✅ Saved to flood_data.csv")