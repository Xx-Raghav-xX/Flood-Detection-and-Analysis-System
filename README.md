 🌊 Real-Time IoT Flood Detection & Analysis System

> An ESP8266-based IoT system that monitors water levels and temperature in real-time, predicts flood risk using Machine Learning, and displays everything on a stunning live web dashboard.

**Author:** Raghav Chhabra  
**Date:** March 2026

---

## 📸 Features

| Feature | Description |
|---------|-------------|
| **🖥️ Live Dashboard** | Real-time web dashboard with animated gauges, charts, and alerts |
| **🤖 AI Prediction** | Random Forest ML model classifies risk as Low / Medium / High / Critical |
| **📡 Dual Data Path** | WiFi HTTP POST + Serial fallback for reliable data collection |
| **📊 Visualizations** | Confusion matrix, feature importance, risk distribution plots |
| **⚡ Smart Alerts** | Adaptive polling — faster updates during high-risk conditions |
| **💾 Data Logging** | Continuous CSV logging with timestamped sensor readings |

---

## 🏗️ Architecture

```
┌─────────────────────┐     WiFi HTTP POST      ┌──────────────────────┐
│   ESP8266 NodeMCU   │ ─────────────────────►   │   Flask Dashboard    │
│  (Ultrasonic + LM35)│                          │   (app.py :5000)     │
│                     │     Serial (USB)         │                      │
│                     │ ─────────────────────►   │  ┌────────────────┐  │
└─────────────────────┘                          │  │  WebSocket     │  │
                             live_logger.py      │  │  Broadcast     │  │
                          ─────────────────────► │  └───────┬────────┘  │
                           (reads serial, POSTs) │          │           │
                                                 └──────────┼───────────┘
                                                            │
                                                            ▼
                                                 ┌──────────────────────┐
                                                 │   Browser Dashboard  │
                                                 │  (Chart.js + Gauge)  │
                                                 └──────────────────────┘
```

---

## 🔧 Hardware Required

| Component | Purpose |
|-----------|---------|
| ESP8266 / NodeMCU | Microcontroller with WiFi |
| HC-SR04 Ultrasonic Sensor | Measures water distance |
| LM35 Temperature Sensor | Measures ambient temp |
| Breadboard + Jumper Wires | Connections |
| USB Cable | Power + Serial data |

### Wiring

| Sensor Pin | ESP8266 Pin |
|------------|-------------|
| HC-SR04 Trig | D5 |
| HC-SR04 Echo | D7 |
| HC-SR04 VCC | 5V (VIN) |
| HC-SR04 GND | GND |
| LM35 OUT | A0 |
| LM35 VCC | 3.3V |
| LM35 GND | GND |

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.9+** installed
- **Arduino IDE** with ESP8266 board support
- **pip** package manager

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate Training Data (if no hardware)

```bash
python generate_data.py
```

This creates 500 rows of realistic sensor data with flood event patterns.

### 3. Train the AI Model

```bash
python flood_analysis.py
```

Trains a Random Forest model and saves it to `model/`. You'll see:
- Classification report with accuracy metrics
- 4 visualization plots saved to `model/`

### 4. Launch the Dashboard

```bash
python app.py
```

Open **http://localhost:5000** in your browser. The dashboard loads historical data automatically.

### 5. Flash the ESP8266 (if you have hardware)

1. Open `Flood_Detection_ESP8266.ino` in Arduino IDE
2. Update `SERVER_URL` with your computer's local IP (find it with `ipconfig`)
3. Select board: **NodeMCU 1.0 (ESP-12E Module)**
4. Flash and open Serial Monitor at **9600 baud**

### 6. Start the Serial Logger (alternative to WiFi)

```bash
python live_logger.py
```

Reads serial data from the ESP8266 and pushes it to the dashboard.

---

## 📁 Project Structure

```
Flood_Detection_ESP8266/
├── Flood_Detection_ESP8266.ino   # ESP8266 firmware (Arduino)
├── app.py                        # Flask dashboard server
├── templates/
│   └── index.html                # Dashboard UI
├── static/
│   └── style.css                 # Dashboard theme
├── flood_analysis.py             # ML training pipeline
├── live_logger.py                # Serial → Dashboard bridge
├── generate_data.py              # Synthetic data generator
├── flood_data.csv                # Sensor data (generated or real)
├── model/
│   ├── flood_model.pkl           # Trained Random Forest model
│   ├── scaler.pkl                # Feature scaler
│   ├── metadata.json             # Model metadata
│   ├── confusion_matrix.png      # Evaluation plot
│   ├── feature_importance.png    # Feature importance plot
│   ├── water_vs_risk.png         # Scatter plot
│   └── risk_distribution.png     # Risk histogram
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## 🤖 ML Model Details

| Property | Value |
|----------|-------|
| Algorithm | Random Forest Classifier |
| Features | `water_level`, `temperature` |
| Classes | Low (0–0.3), Medium (0.3–0.6), High (0.6–0.8), Critical (0.8–1.0) |
| Trees | 100 estimators |
| Validation | 5-fold cross-validation |

---

## 🛠️ Configuration

### ESP8266 (in `.ino` file)
- `WIFI_SSID` / `WIFI_PASSWORD` — Your WiFi credentials
- `SERVER_URL` — IP of the machine running `app.py`
- `SENSOR_HEIGHT` — Distance in cm when water level is 0

### Live Logger (in `live_logger.py`)
- `SERIAL_PORT` — COM port of your ESP8266 (check Device Manager)
- `DASHBOARD_URL` — URL of the Flask API
- `PUSH_TO_DASH` — Enable/disable dashboard push

---

## 📜 License

This project is for educational purposes. Built as part of an IoT & AI coursework project.

---

**Made with ❤️ by Raghav Chhabra**
