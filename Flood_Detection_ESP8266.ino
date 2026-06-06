#include <ESP8266WiFi.h>
#include <ESP8266HTTPClient.h>
#include <WiFiClient.h>
const char* WIFI_SSID     = "Raghav's P4 Pro";
const char* WIFI_PASSWORD = "qwerty12345";
const char* SERVER_URL = "http://152.59.84.211:5000/api/data";
const int trigPin  = D5;
const int echoPin  = D7;
const int tempPin  = A0;
const int ledPin   = LED_BUILTIN;
const int  NUM_SAMPLES     = 7;  
const int  MIN_VALID       = 4;  
const int  NORMAL_DELAY    = 1000;
const int  ALERT_DELAY     = 500; 
const float SENSOR_HEIGHT  = 100.0;
const float MIN_DISTANCE   = 3.0;  
const float MAX_DISTANCE   = 400.0;
const int   ROR_BUFFER_SIZE = 10;  
const float ROR_ALERT_THRESHOLD = 2.0;
WiFiClient wifiClient;
long duration;
float distance_cm;
float temp_c;
float risk;
float rateOfRise = 0.0;              
bool wifiConnected = false;
float lastStableDistance = -1;       
float    rorDistances[ROR_BUFFER_SIZE];
unsigned long rorTimes[ROR_BUFFER_SIZE];
int      rorIndex = 0;                  
int      rorCount = 0;                  
void setup() {
  Serial.begin(9600);
  
  pinMode(trigPin, OUTPUT);
  pinMode(echoPin, INPUT);
  pinMode(ledPin, OUTPUT);
  digitalWrite(trigPin, LOW);
  delay(100);
  Serial.println();
  Serial.println("=== Flood Detection System ===");
  Serial.print("Connecting to WiFi: ");
  Serial.println(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    Serial.print(".");
    digitalWrite(ledPin, !digitalRead(ledPin)); // Blink
    attempts++;
  }
  if (WiFi.status() == WL_CONNECTED) {
    wifiConnected = true;
    Serial.println();
    Serial.print("Connected! IP: ");
    Serial.println(WiFi.localIP());
    digitalWrite(ledPin, LOW);
  } else {
    Serial.println();
    Serial.println("WiFi FAILED - Running in Serial-only mode");
    digitalWrite(ledPin, HIGH);
  }
  
  Serial.println("==============================");
  delay(1000);
}
void sortArray(float arr[], int len) {
  for (int i = 0; i < len - 1; i++) {
    for (int j = i + 1; j < len; j++) {
      if (arr[j] < arr[i]) {
        float tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
      }
    }
  }
}
float readDistance() {
  float readings[NUM_SAMPLES];
  int valid = 0;
  for (int i = 0; i < NUM_SAMPLES; i++) {
    yield();
    digitalWrite(trigPin, LOW);
    delayMicroseconds(60);
    digitalWrite(trigPin, HIGH);
    delayMicroseconds(10);
    digitalWrite(trigPin, LOW);
    unsigned long pulse = pulseIn(echoPin, HIGH, 30000);
    if (pulse > 0) {
      float d = pulse * 0.034 / 2.0;
      if (d >= MIN_DISTANCE && d <= MAX_DISTANCE) {
        readings[valid] = d;
        valid++;
      }
    }
    delay(120);
  }
  if (valid < MIN_VALID) {
    return -1;
  }
  sortArray(readings, valid);
  float median = readings[valid / 2];
  if (lastStableDistance > 0 && abs(median - lastStableDistance) > 40.0) {
    delay(200);
    float confirm = readDistanceRaw();
    if (confirm < 0 || abs(confirm - median) > 20.0) {
      return lastStableDistance;
    }
  }
  lastStableDistance = median;
  return median;
}
float readDistanceRaw() {
  float readings[3];
  int valid = 0;
  for (int i = 0; i < 3; i++) {
    yield();
    digitalWrite(trigPin, LOW);
    delayMicroseconds(60);
    digitalWrite(trigPin, HIGH);
    delayMicroseconds(10);
    digitalWrite(trigPin, LOW);
    unsigned long pulse = pulseIn(echoPin, HIGH, 30000);
    if (pulse > 0) {
      float d = pulse * 0.034 / 2.0;
      if (d >= MIN_DISTANCE && d <= MAX_DISTANCE) {
        readings[valid] = d;
        valid++;
      }
    }
    delay(120);
  }
  if (valid < 2) return -1;
  sortArray(readings, valid);
  return readings[valid / 2];
}
float readTemperature() {
  float total = 0;
  for (int i = 0; i < NUM_SAMPLES; i++) {
    total += analogRead(tempPin);
    delay(10);
  }
  float avgVal = total / NUM_SAMPLES;
  return avgVal * 3.3 * 100.0 / 1024.0;
}

float calculateRisk(float dist) {
  if (dist < 0 || dist > 400) return 0.0;
  float r = (SENSOR_HEIGHT - dist) / SENSOR_HEIGHT;
  if (r < 0) r = 0;
  if (r > 1) r = 1;
  return r;
}
float calculateRateOfRise(float currentDistance) {
  unsigned long now = millis();
  rorDistances[rorIndex] = currentDistance;
  rorTimes[rorIndex] = now;
  rorIndex = (rorIndex + 1) % ROR_BUFFER_SIZE;
  if (rorCount < ROR_BUFFER_SIZE) rorCount++;
  if (rorCount < 3) return 0.0;
  int oldestIdx = (rorCount < ROR_BUFFER_SIZE) ? 0 : rorIndex;
  float oldDist = rorDistances[oldestIdx];
  unsigned long oldTime = rorTimes[oldestIdx];
  float elapsedMin = (now - oldTime) / 60000.0;
  if (elapsedMin < 0.05) return 0.0;
  float distChange = oldDist - currentDistance;
  return distChange / elapsedMin;
}
void sendToServer(float temp, float water, float risk, float ror) {
  if (!wifiConnected || WiFi.status() != WL_CONNECTED) return;
  HTTPClient http;
  http.begin(wifiClient, SERVER_URL);
  http.addHeader("Content-Type", "application/json");
  String json = "{";
  json += "\"temperature\":" + String(temp, 2) + ",";
  json += "\"water_level\":" + String(water, 2) + ",";
  json += "\"flood_risk\":" + String(risk, 2) + ",";
  json += "\"rate_of_rise\":" + String(ror, 2);
  json += "}";
  int httpCode = http.POST(json);
  if (httpCode == 200) {
    digitalWrite(ledPin, HIGH);
    delay(50);
    digitalWrite(ledPin, LOW);
  } else {
    for (int i = 0; i < 2; i++) {
      digitalWrite(ledPin, HIGH);
      delay(100);
      digitalWrite(ledPin, LOW);
      delay(100);
    }
  }
  http.end();
}
void loop() {
  distance_cm = readDistance();
  temp_c = readTemperature();
  bool hasError = false;
  if (distance_cm < 0) {
    Serial.println("ERROR: Ultrasonic sensor (HC-SR04) — no echo received on D7. Check Trig(D5)/Echo(D7) wiring.");
    hasError = true;
  }
  if (temp_c < -10 || temp_c > 60) {
    Serial.print("ERROR: Temperature sensor (LM35) — reading out of range: ");
    Serial.print(temp_c, 1);
    Serial.println("°C. Check A0 wiring.");
    hasError = true;
  }
  if (hasError) {
    delay(2000);
    return;
  }
  risk = calculateRisk(distance_cm);
  rateOfRise = calculateRateOfRise(distance_cm);
  Serial.print(temp_c, 2);
  Serial.print(",");
  Serial.print(distance_cm, 2);
  Serial.print(",");
  Serial.println(rateOfRise, 2);
  sendToServer(temp_c, distance_cm, risk, rateOfRise);
  if (wifiConnected && WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi lost — reconnecting...");
    WiFi.reconnect();
    delay(5000);
  }
  if (risk >= 0.7 || rateOfRise >= ROR_ALERT_THRESHOLD) {
    delay(ALERT_DELAY);
  } else {
    delay(NORMAL_DELAY);
  }
}