"""
Flood Detection System — Dashboard Server
Author: Raghav Chhabra
Flask + Socket.IO server that serves the real-time monitoring dashboard,
receives sensor data via HTTP POST and broadcasts via WebSocket.
"""

from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO
import csv
import os
import json
import time
from datetime import datetime
from threading import Lock
import joblib
import numpy as np

# ─── CONFIG ──────────────────────────────────────────────
CSV_FILE    = "flood_data.csv"
MODEL_PATH  = "model/flood_model.pkl"
SCALER_PATH = "model/scaler.pkl"
META_PATH   = "model/metadata.json"
SETTINGS_PATH = "settings.json"

# ─── FLASK APP ───────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = "flood-detection-2026"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")

# ─── LOAD ML MODEL (if available) ────────────────────────
model  = None
scaler = None
risk_labels = ["Low", "Medium", "High", "Critical"]

def load_model():
    global model, scaler, risk_labels
    try:
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            model  = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            if os.path.exists(META_PATH):
                with open(META_PATH, "r") as f:
                    meta = json.load(f)
                    risk_labels = meta.get("labels", risk_labels)
            print(f"  🤖 ML Model loaded — {risk_labels}")
        else:
            print("  ⚠️  No trained model found. Run flood_analysis.py first.")
    except Exception as e:
        print(f"  ❌ Error loading model: {e}")

SENSOR_HEIGHT = 100.0  # Must match the value in live_logger.py and ESP8266

# ─── CONFIGURABLE SETTINGS ───────────────────────────────
settings_lock = Lock()
settings = {
    "min_water_level": 30.0,  # Default minimum water level threshold (cm distance)
}

# Rate-of-Rise server-side tracking (fallback if not provided by ESP/logger)
ror_buffer = []  # List of (timestamp_seconds, distance_cm) tuples
ROR_BUFFER_SIZE = 10

def load_settings():
    """Load settings from JSON file."""
    global settings
    try:
        if os.path.exists(SETTINGS_PATH):
            with open(SETTINGS_PATH, "r") as f:
                saved = json.load(f)
                settings.update(saved)
            print(f"  ⚙️  Settings loaded — Min Water Level: {settings['min_water_level']} cm")
        else:
            save_settings()
            print(f"  ⚙️  Default settings created — Min Water Level: {settings['min_water_level']} cm")
    except Exception as e:
        print(f"  ⚠️  Error loading settings: {e}")

def save_settings():
    """Save settings to JSON file."""
    try:
        with open(SETTINGS_PATH, "w") as f:
            json.dump(settings, f, indent=2)
    except Exception as e:
        print(f"  ❌ Settings save error: {e}")

def predict_risk(raw_distance, temperature, risk_score):
    """
    Use the trained model to predict risk category.
    raw_distance: ultrasonic sensor distance in cm (higher = water further away = safer)
    The model was trained on water_height (higher = more water = more danger),
    so we convert: water_height = SENSOR_HEIGHT - raw_distance
    """
    if model is None or scaler is None:
        return None
    try:
        # Convert sensor distance to water height
        water_height = max(0.0, SENSOR_HEIGHT - float(raw_distance))

        X = np.array([[water_height, float(temperature)]])
        X_scaled = scaler.transform(X)
        prediction = model.predict(X_scaled)[0]
        probabilities = model.predict_proba(X_scaled)[0]
        confidence = probabilities[prediction]

        # Also use the actual risk score as a sanity check
        # If calculated risk is very low but model says critical, trust the risk score
        actual_risk = float(risk_score)
        if actual_risk < 0.1 and prediction >= 2:
            prediction = 0  # Override to Low
            confidence = 0.95
        elif actual_risk < 0.3 and prediction >= 3:
            prediction = 1  # Override to Medium at most
            confidence = 0.8

        return {
            "label": risk_labels[prediction],
            "category": int(prediction),
            "confidence": round(float(confidence), 3),
            "risk_value": float(prediction) / 3.0,
        }
    except Exception as e:
        print(f"  ⚠️  Prediction error: {e}")
        return None


def calculate_rate_of_rise(distance):
    """Server-side rate-of-rise calculation (fallback).
    Returns cm/min. Positive = rising, negative = falling."""
    global ror_buffer
    now = time.time()
    dist = float(distance)
    ror_buffer.append((now, dist))

    if len(ror_buffer) > ROR_BUFFER_SIZE:
        ror_buffer = ror_buffer[-ROR_BUFFER_SIZE:]

    if len(ror_buffer) < 3:
        return 0.0

    oldest_time, oldest_dist = ror_buffer[0]
    elapsed_min = (now - oldest_time) / 60.0
    if elapsed_min < 0.05:
        return 0.0

    dist_change = oldest_dist - dist
    return round(dist_change / elapsed_min, 2)


# ─── LOAD HISTORICAL DATA ────────────────────────────────

def load_history(limit=100):
    """Load last N rows from the CSV file."""
    rows = []
    try:
        if os.path.exists(CSV_FILE):
            with open(CSV_FILE, "r", newline="") as f:
                reader = csv.DictReader(f)
                all_rows = list(reader)
                for row in all_rows[-limit:]:
                    rows.append({
                        "timestamp":   row.get("timestamp", ""),
                        "temperature": float(row.get("temperature", 0)),
                        "water_level": float(row.get("water_level", 0)),
                        "flood_risk":  float(row.get("flood_risk", 0)),
                    })
    except Exception as e:
        print(f"  ⚠️  Error reading CSV: {e}")
    return rows


def save_to_csv(data):
    """Append a reading to the CSV file."""
    try:
        file_exists = os.path.isfile(CSV_FILE)
        with open(CSV_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["timestamp", "temperature", "water_level", "flood_risk"])
            writer.writerow([
                data.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                data["temperature"],
                data["water_level"],
                data["flood_risk"],
            ])
    except Exception as e:
        print(f"  ❌ CSV write error: {e}")


# ─── ROUTES ──────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/history")
def api_history():
    """Return historical sensor data as JSON."""
    limit = request.args.get("limit", 100, type=int)
    data = load_history(limit)
    return jsonify(data)


@app.route("/api/data", methods=["POST"])
def api_receive_data():
    """
    Receive sensor data from ESP8266 or live_logger.
    Expects JSON: { "temperature": float, "water_level": float }
    Calculates risk, runs ML prediction, saves to CSV, and broadcasts.
    """
    try:
        payload = request.get_json(force=True)

        temp  = float(payload.get("temperature", 0))
        water = float(payload.get("water_level", 0))

        # Validate data
        if temp < -20 or temp > 70:
            return jsonify({"error": "Temperature out of range"}), 400
        if water < 0 or water > 500:
            return jsonify({"error": "Water level out of range"}), 400

        # Calculate risk (simple formula — same as live_logger)
        sensor_height = 100.0
        risk = max(0.0, min(1.0, (sensor_height - water) / sensor_height))

        # Check against minimum water level threshold
        with settings_lock:
            min_level = settings.get("min_water_level", 30.0)

        # Use provided risk if available (live_logger already calculated it)
        if "flood_risk" in payload:
            risk = float(payload["flood_risk"])

        timestamp = payload.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        reading = {
            "timestamp":   timestamp,
            "temperature": round(temp, 2),
            "water_level": round(water, 2),
            "flood_risk":  round(risk, 2),
            "min_water_level": min_level,
            "below_threshold": water <= min_level,
        }

        # Rate-of-Rise: use client value if provided, else compute server-side
        if "rate_of_rise" in payload:
            reading["rate_of_rise"] = round(float(payload["rate_of_rise"]), 2)
        else:
            reading["rate_of_rise"] = calculate_rate_of_rise(water)

        # ML Prediction (pass raw distance — predict_risk converts to water height)
        prediction = predict_risk(water, temp, risk)
        if prediction:
            reading["prediction"] = prediction

        # Save to CSV
        save_to_csv(reading)

        # Broadcast to all connected dashboard clients
        socketio.emit("new_reading", reading)

        return jsonify({"status": "ok", "reading": reading})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/settings", methods=["GET"])
def api_get_settings():
    """Return current settings."""
    with settings_lock:
        return jsonify(settings)


@app.route("/api/settings", methods=["POST"])
def api_update_settings():
    """Update settings from the dashboard."""
    try:
        payload = request.get_json(force=True)

        with settings_lock:
            if "min_water_level" in payload:
                val = float(payload["min_water_level"])
                if val < 0 or val > 500:
                    return jsonify({"error": "Min water level must be between 0 and 500 cm"}), 400
                settings["min_water_level"] = round(val, 1)

            save_settings()

        # Broadcast updated settings to all dashboard clients
        socketio.emit("settings_updated", settings)

        return jsonify({"status": "ok", "settings": settings})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/status")
def api_status():
    """Health check endpoint."""
    return jsonify({
        "status":     "running",
        "model":      "loaded" if model else "not loaded",
        "csv_exists": os.path.exists(CSV_FILE),
        "timestamp":  datetime.now().isoformat(),
        "settings":   settings,
    })


# ─── SOCKET EVENTS ───────────────────────────────────────

@socketio.on("connect")
def handle_connect():
    print(f"  📡 Dashboard client connected")

@socketio.on("disconnect")
def handle_disconnect():
    print(f"  📡 Dashboard client disconnected")


# ─── STARTUP ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("  🌊 FLOOD DETECTION — Dashboard Server")
    print("=" * 55)

    load_settings()
    load_model()

    history = load_history()
    print(f"  📊 Historical data: {len(history)} records")
    print(f"  🌐 Dashboard: http://localhost:5000")
    print(f"  📡 API endpoint: http://localhost:5000/api/data")
    print("=" * 55)
    print()

    socketio.run(app, host="0.0.0.0", port=5000, debug=False, use_reloader=False)
