"""
Flood Detection System — Live Serial Logger
Author: Raghav Chhabra
Reads sensor data from ESP8266 via Serial, calculates flood risk,
logs to CSV, and pushes data to the Flask dashboard via HTTP POST.
"""

import serial
import csv
import time
import os
import sys
import requests
import signal
from datetime import datetime

try:
    from colorama import init, Fore, Style
    init(autoreset=True)
    HAS_COLOR = True
except ImportError:
    HAS_COLOR = False

# ─── CONFIGURATION ────────────────────────────────────────
SERIAL_PORT     = "COM3"          # Update to your actual COM port
BAUD_RATE       = 9600
CSV_FILE        = "flood_data.csv"
SENSOR_HEIGHT   = 100             # Distance in cm when water is at 0 (empty)
DASHBOARD_URL   = "http://localhost:5000/api/data"  # Flask dashboard endpoint
PUSH_TO_DASH    = True            # Set False to disable dashboard push

# ─── GLOBALS ──────────────────────────────────────────────
total_readings  = 0
high_risk_count = 0
start_time      = None
running         = True

# Rate-of-Rise tracking (circular buffer)
ROR_BUFFER_SIZE = 10
ror_buffer = []  # List of (timestamp_seconds, distance_cm) tuples


# ─── HELPERS ──────────────────────────────────────────────

def color(text, fore):
    if HAS_COLOR:
        return f"{fore}{text}{Style.RESET_ALL}"
    return text


def calculate_risk(distance):
    """Convert sensor distance to a 0.0 – 1.0 risk scale."""
    try:
        dist = float(distance)
        if dist <= 0 or dist > 400:
            return 0.0
        risk = (SENSOR_HEIGHT - dist) / SENSOR_HEIGHT
        return round(max(0.0, min(1.0, risk)), 2)
    except (ValueError, TypeError):
        return 0.0


def calculate_rate_of_rise(distance):
    """Track water level over time and compute cm/min rise rate.
    Positive = water rising, Negative = water falling."""
    global ror_buffer
    now = time.time()
    dist = float(distance)
    ror_buffer.append((now, dist))

    # Keep only the last N readings
    if len(ror_buffer) > ROR_BUFFER_SIZE:
        ror_buffer = ror_buffer[-ROR_BUFFER_SIZE:]

    if len(ror_buffer) < 3:
        return 0.0

    oldest_time, oldest_dist = ror_buffer[0]
    elapsed_min = (now - oldest_time) / 60.0
    if elapsed_min < 0.05:  # Need at least 3 seconds
        return 0.0

    # Distance decreasing = water rising = positive rate
    dist_change = oldest_dist - dist
    return round(dist_change / elapsed_min, 2)


def ror_label(ror):
    """Human-readable rate-of-rise status."""
    if ror >= 5.0:   return "RAPID RISE"
    if ror >= 2.0:   return "RISING"
    if ror >= 0.5:   return "SLOW RISE"
    if ror <= -2.0:  return "FALLING"
    if ror <= -0.5:  return "SLOW FALL"
    return "STABLE"


def ror_color(ror):
    if not HAS_COLOR:
        return ""
    if ror >= 5.0:   return Fore.RED
    if ror >= 2.0:   return Fore.LIGHTYELLOW_EX
    if ror >= 0.5:   return Fore.YELLOW
    if ror <= -0.5:  return Fore.CYAN
    return Fore.WHITE


def risk_label(risk):
    if risk < 0.3:  return "LOW"
    if risk < 0.6:  return "MEDIUM"
    if risk < 0.8:  return "HIGH"
    return "CRITICAL"


def risk_color(risk):
    if not HAS_COLOR:
        return ""
    if risk < 0.3:  return Fore.GREEN
    if risk < 0.6:  return Fore.YELLOW
    if risk < 0.8:  return Fore.LIGHTYELLOW_EX
    return Fore.RED


def validate_reading(temp, water):
    """Reject impossible sensor values."""
    try:
        t, w = float(temp), float(water)
        if t < -20 or t > 70:
            return False, f"Temperature out of range: {t}°C"
        if w < 0 or w > 400:
            return False, f"Water level out of range: {w}cm"
        return True, None
    except ValueError:
        return False, "Non-numeric values"


def push_to_dashboard(data):
    """POST reading to the Flask dashboard API."""
    if not PUSH_TO_DASH:
        return
    try:
        requests.post(DASHBOARD_URL, json=data, timeout=2)
    except requests.ConnectionError:
        pass  # Dashboard not running — that's fine
    except Exception:
        pass


def graceful_shutdown(sig, frame):
    """Handle Ctrl+C cleanly."""
    global running
    running = False
    elapsed = time.time() - start_time if start_time else 0
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)

    print(f"\n\n{'=' * 55}")
    print(f"  🛑 FLOOD DETECTION SERVICE — Stopped")
    print(f"{'=' * 55}")
    print(f"  Total readings     : {total_readings}")
    print(f"  High risk events   : {high_risk_count}")
    print(f"  Session duration   : {mins}m {secs}s")
    print(f"  Data saved to      : {CSV_FILE}")
    print(f"{'=' * 55}")
    sys.exit(0)


signal.signal(signal.SIGINT, graceful_shutdown)


# ─── MAIN SERVICE ────────────────────────────────────────

def start_service():
    global total_readings, high_risk_count, start_time
    start_time = time.time()

    print("=" * 55)
    print("  🌊 FLOOD DETECTION — Live Logger Service")
    print("=" * 55)
    print(f"  Serial Port  : {SERIAL_PORT}")
    print(f"  Baud Rate    : {BAUD_RATE}")
    print(f"  CSV File     : {CSV_FILE}")
    print(f"  Dashboard    : {'Enabled' if PUSH_TO_DASH else 'Disabled'}")
    print("=" * 55)
    print()

    while running:
        try:
            # 1. Connect to serial port
            print(f"  ⏳ Connecting to {SERIAL_PORT}...")
            ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=2)
            ser.reset_input_buffer()
            print(color(f"  ✅ Connected to {SERIAL_PORT}", Fore.GREEN if HAS_COLOR else ""))
            print()

            # 2. Open CSV file
            file_exists = os.path.isfile(CSV_FILE)
            with open(CSV_FILE, "a", newline="") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["timestamp", "temperature", "water_level", "flood_risk"])

                # 3. Continuous reading loop
                while running:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue

                    parts = line.split(",")
                    if len(parts) < 2:
                        continue

                    temp_str, water_str = parts[0].strip(), parts[1].strip()
                    # Rate-of-rise: use ESP8266 value if available, else compute locally
                    ror_from_esp = None
                    if len(parts) >= 3:
                        try:
                            ror_from_esp = float(parts[2].strip())
                        except ValueError:
                            pass

                    # Validate
                    valid, err = validate_reading(temp_str, water_str)
                    if not valid:
                        print(color(f"  ⚠️  Rejected: {err}", Fore.YELLOW if HAS_COLOR else ""))
                        continue

                    # Calculate risk
                    risk = calculate_risk(water_str)
                    # Calculate rate-of-rise (use ESP value if available)
                    ror = ror_from_esp if ror_from_esp is not None else calculate_rate_of_rise(water_str)
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    total_readings += 1

                    if risk >= 0.7:
                        high_risk_count += 1

                    # Log to CSV
                    writer.writerow([timestamp, temp_str, water_str, risk])
                    f.flush()

                    # Console output
                    label = risk_label(risk)
                    rc = risk_color(risk)
                    bar_len = int(risk * 20)
                    bar = "█" * bar_len + "░" * (20 - bar_len)
                    ror_lbl = ror_label(ror)
                    ror_clr = ror_color(ror)

                    # Determine arrow indicator for rate
                    if ror >= 2.0:
                        ror_arrow = "↑↑"
                    elif ror >= 0.5:
                        ror_arrow = "↑"
                    elif ror <= -2.0:
                        ror_arrow = "↓↓"
                    elif ror <= -0.5:
                        ror_arrow = "↓"
                    else:
                        ror_arrow = "→"

                    print(
                        f"  [{timestamp}] "
                        f"🌡️  {float(temp_str):>5.1f}°C  "
                        f"💧 {float(water_str):>6.1f}cm  "
                        f"⚡ {color(f'{risk:.2f} {label:>8}', rc)}  "
                        f"[{color(bar, rc)}]  "
                        f"{color(f'{ror_arrow} {ror:>+.1f}cm/m {ror_lbl}', ror_clr)}"
                    )

                    # Push to dashboard
                    push_to_dashboard({
                        "timestamp": timestamp,
                        "temperature": float(temp_str),
                        "water_level": float(water_str),
                        "flood_risk": risk,
                        "rate_of_rise": ror,
                    })

                    # Adaptive delay: faster when risk is high
                    if risk >= 0.7:
                        time.sleep(1)
                    else:
                        time.sleep(3)

        except serial.SerialException:
            print(color(f"\n  ⚠️  Port {SERIAL_PORT} disconnected. Retrying in 10s...",
                        Fore.YELLOW if HAS_COLOR else ""))
            time.sleep(10)
        except Exception as e:
            print(color(f"\n  ❌ Error: {e}. Retrying in 5s...",
                        Fore.RED if HAS_COLOR else ""))
            time.sleep(5)


if __name__ == "__main__":
    start_service()