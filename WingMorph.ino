#include <Wire.h>
#include <Servo.h>

const uint8_t MPU_ADDR = 0x68;
const uint8_t SERVO_PINS[4] = {9, 10, 6, 5};
const float LOWS[4] = {30.0f, 40.0f, 45.0f, 60.0f};
const float HIGHS[4] = {150.0f, 140.0f, 135.0f, 120.0f};
const float CENTER = 90.0f;
const float MAX_STEP = 4.0f;
const float FILTER_ALPHA = 0.98f;
const unsigned long REPORT_MS = 20;
const unsigned long SERVO_MS = 10;
const unsigned long FAILSAFE_MS = 1500;
const long BAUD = 115200;

Servo servos[4];
float targets[4] = {90.0f, 90.0f, 90.0f, 90.0f};
float positions[4] = {90.0f, 90.0f, 90.0f, 90.0f};
float gyroBias[3] = {0.0f, 0.0f, 0.0f};
float roll = 0.0f;
float pitch = 0.0f;
float yaw = 0.0f;
unsigned long lastImu = 0;
unsigned long lastReport = 0;
unsigned long lastServo = 0;
unsigned long lastCommand = 0;
bool commanded = false;
char line[64];
uint8_t lineLength = 0;

int16_t readWord() {
  uint8_t high = Wire.read();
  uint8_t low = Wire.read();
  return (int16_t)((high << 8) | low);
}

bool readImu(float values[6]) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) {
    return false;
  }
  Wire.requestFrom(MPU_ADDR, (uint8_t)14, (uint8_t)true);
  if (Wire.available() < 14) {
    return false;
  }
  float ax = readWord() / 16384.0f;
  float ay = readWord() / 16384.0f;
  float az = readWord() / 16384.0f;
  readWord();
  float gx = readWord() / 131.0f;
  float gy = readWord() / 131.0f;
  float gz = readWord() / 131.0f;
  values[0] = ax;
  values[1] = ay;
  values[2] = az;
  values[3] = gx;
  values[4] = gy;
  values[5] = gz;
  return true;
}

void startImu() {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B);
  Wire.write(0x00);
  Wire.endTransmission(true);
  delay(100);
}

void calibrateGyro() {
  float sum[3] = {0.0f, 0.0f, 0.0f};
  uint16_t good = 0;
  float values[6];
  for (uint16_t i = 0; i < 200; i++) {
    if (readImu(values)) {
      sum[0] += values[3];
      sum[1] += values[4];
      sum[2] += values[5];
      good++;
    }
    delay(5);
  }
  if (good > 0) {
    for (uint8_t i = 0; i < 3; i++) {
      gyroBias[i] = sum[i] / good;
    }
  }
}

void updateImu() {
  unsigned long now = millis();
  float values[6];
  if (!readImu(values)) {
    return;
  }
  float dt = (now - lastImu) / 1000.0f;
  lastImu = now;
  if (dt <= 0.0f || dt > 0.5f) {
    return;
  }
  float gx = values[3] - gyroBias[0];
  float gy = values[4] - gyroBias[1];
  float gz = values[5] - gyroBias[2];
  float accRoll = atan2(values[1], values[2]) * 180.0f / PI;
  float accPitch = atan2(-values[0], sqrt(values[1] * values[1] + values[2] * values[2])) * 180.0f / PI;
  roll = FILTER_ALPHA * (roll + gx * dt) + (1.0f - FILTER_ALPHA) * accRoll;
  pitch = FILTER_ALPHA * (pitch + gy * dt) + (1.0f - FILTER_ALPHA) * accPitch;
  yaw += gz * dt;
  if (yaw > 180.0f) {
    yaw -= 360.0f;
  } else if (yaw < -180.0f) {
    yaw += 360.0f;
  }
}

void parseCommand(char *text) {
  if (text[0] != 'A' || text[1] != ',') {
    return;
  }
  float values[4];
  uint8_t count = 0;
  char *token = strtok(text + 2, ",");
  while (token != NULL && count < 4) {
    values[count++] = atof(token);
    token = strtok(NULL, ",");
  }
  if (count < 4) {
    return;
  }
  for (uint8_t i = 0; i < 4; i++) {
    targets[i] = constrain(values[i], LOWS[i], HIGHS[i]);
  }
  lastCommand = millis();
  commanded = true;
}

void readSerial() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      line[lineLength] = '\0';
      parseCommand(line);
      lineLength = 0;
    } else if (c != '\r') {
      if (lineLength < sizeof(line) - 1) {
        line[lineLength++] = c;
      } else {
        lineLength = 0;
      }
    }
  }
}

void applyServos() {
  unsigned long now = millis();
  if (now - lastServo < SERVO_MS) {
    return;
  }
  lastServo = now;
  for (uint8_t i = 0; i < 4; i++) {
    float difference = targets[i] - positions[i];
    if (difference > MAX_STEP) {
      difference = MAX_STEP;
    } else if (difference < -MAX_STEP) {
      difference = -MAX_STEP;
    }
    positions[i] += difference;
    servos[i].write((int)(positions[i] + 0.5f));
  }
}

void checkFailsafe() {
  if (commanded && millis() - lastCommand > FAILSAFE_MS) {
    for (uint8_t i = 0; i < 4; i++) {
      targets[i] = CENTER;
    }
    commanded = false;
  }
}

void reportOrientation() {
  unsigned long now = millis();
  if (now - lastReport < REPORT_MS) {
    return;
  }
  lastReport = now;
  Serial.print("S,");
  Serial.print(roll, 2);
  Serial.print(",");
  Serial.print(pitch, 2);
  Serial.print(",");
  Serial.println(yaw, 2);
}

void setup() {
  Serial.begin(BAUD);
  Wire.begin();
  startImu();
  calibrateGyro();
  for (uint8_t i = 0; i < 4; i++) {
    servos[i].attach(SERVO_PINS[i]);
    servos[i].write((int)CENTER);
  }
  float values[6];
  if (readImu(values)) {
    roll = atan2(values[1], values[2]) * 180.0f / PI;
    pitch = atan2(-values[0], sqrt(values[1] * values[1] + values[2] * values[2])) * 180.0f / PI;
  }
  lastImu = millis();
  lastCommand = millis();
}

void loop() {
  readSerial();
  updateImu();
  checkFailsafe();
  applyServos();
  reportOrientation();
}