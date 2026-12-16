// =====================================================
// 6-DOF ROBOT ARM + GRIPPER  -  ESP32 firmware
// Synchronized TRAPEZOIDAL velocity profile in joint space.
//
// The Python GUI computes the points (inverse kinematics, elbow up /
// elbow down) and sends the target and the timing. The ESP32 generates
// the trapezoidal profile every 20 ms and applies it to the servos. All
// joints start and stop at the same time.
//
// Servo angles: -90 to +90 (0 = physical servo at 90 = HOME).
//
// SERIAL PROTOCOL (115200 baud, "\n" terminator, case-insensitive)
//
//   MOVE:tf,tc,s1,s2,s3,s4,s5,s6   move the arm
//        tf = duration (s), tc = acceleration time (s)
//        s1..s6 = target servo angles (degrees)
//   GRIP:c                         gripper closure in % (0 open, 100 closed)
//   P:s1,s2,s3,s4,s5,s6            follow one point of a trajectory computed by
//                                  the GUI (quadratic, Jacobian) or of a manual
//                                  move. It must be repeated continuously:
//                                  with no P for 250 ms the arm stops
//   STOP                           stop everything where it is
//
// Replies:
//   R:t,c1..c6,m1..m6   t = ms since the move started
//                           (-1 if the arm is idle)
//                       c = commanded angle (profile)
//                       m = angle measured by the potentiometer
//                       25 times per second while moving,
//                       2 times per second while idle
//   DONE:ARM  DONE:GRIP  READY  STOPPED  WARN:...  ERROR:...
//
// SERVO PROTECTION
//   - No joint exceeds VEL_MAX deg/s or ACC_MAX deg/s^2: if the requested
//     time is too short, it is stretched.
//   - At power-up the arm position is read and the arm goes slowly to
//     home, without jumps.
//   - Angles are clamped to -90 .. 90.
//
// WIRING (prototype)
//
//   Joint   signal     potentiometer
//   J1      GPIO 13    GPIO 32
//   J2      GPIO 14    GPIO 33
//   J3      GPIO 27    GPIO 34
//   J4      GPIO 26    GPIO 35
//   J5      GPIO 25    GPIO 36  (VP)
//   J6      GPIO 22    GPIO 39  (VN)
//   Gripper GPIO 19    no sensor
//
//   Servos: V+ and GND straight from the external supply (5-6 V, 5 A or more).
//   The supply ground is tied to the ESP32 GND.
//   Potentiometer voltage must never exceed 3.3 V.
//
// OPTIONAL LCD (not used on the prototype)
//   An I2C 16x2 LCD (SDA = GPIO 21, SCL = GPIO 22) can show the measured
//   angles. GPIO 22 is also the J6 servo signal, so enabling the LCD
//   requires moving J6 to a free pin first (edit servoPins below).
//   Set USE_LCD to 1 only after doing that.
// =====================================================

#include <ESP32Servo.h>

#define USE_LCD 0

#if USE_LCD
#include <LiquidCrystal_I2C.h>
LiquidCrystal_I2C lcd(0x27, 16, 2);
unsigned long tLcd       = 0;
bool          lcdSecond  = false;    // false = J1-J4, true = J5-J6
#endif

#define NUM_ARM    6
#define NUM_SERVOS 7
#define GRIPPER    6

#define SERVO_MIN_US 500
#define SERVO_MAX_US 2500

const int servoPins[NUM_SERVOS]  = {13, 14, 27, 26, 25, 22, 19};
const int sensorPins[NUM_ARM]    = {32, 33, 34, 35, 36, 39};

// All servos enabled.
const bool SERVO_ENABLED[NUM_SERVOS] = {true, true, true, true, true, true, true};

// Direction of each servo: 1 = normal, -1 = physically inverted.
const int SERVO_DIR[NUM_SERVOS] = {1, 1, 1, 1, 1, 1, 1};

Servo servos[NUM_SERVOS];


// =====================================================
// SAFETY LIMITS
// =====================================================

const float VEL_MAX = 60.0;          // deg/s, arm
const float ACC_MAX = 120.0;         // deg/s^2, arm

const float VEL_STARTUP = 30.0;      // trip to home at power-up (slower)
const float ACC_STARTUP = 60.0;

const float GRIP_TF = 1.2;           // s to open or close the gripper
const float GRIP_TC = 0.3;


// =====================================================
// POTENTIOMETER CALIBRATION
//   voltage = SLOPE * physical angle + OFFSET
// =====================================================

const float SLOPE[NUM_ARM]  = {0.014672, 0.014535, 0.014602, 0.015063, 0.015074, 0.015063};
const float OFFSET[NUM_ARM] = {0.2953,   0.3029,   0.3111,   0.1959,   0.1949,   0.1959};

#define VOLTAGE_MIN 0.10
#define VOLTAGE_MAX 3.10


// =====================================================
// STATE
// =====================================================

// One synchronized trapezoidal profile for several joints
struct Motion {
  bool  active;
  int   n;                   // number of joints
  int   first;               // index of the first servo
  float q0[NUM_ARM];
  float qf[NUM_ARM];
  float tf;
  float tc;
  unsigned long startMs;     // millis() when it started
};

Motion arm     = {false, NUM_ARM, 0,       {0}, {0}, 0, 0, 0};
Motion gripper = {false, 1,       GRIPPER, {0}, {0}, 0, 0, 0};

float output[NUM_SERVOS];            // angle being commanded to each servo
float measured[NUM_ARM];             // measured angle (filtered)
float voltage[NUM_ARM];
bool  sensorValid[NUM_ARM];
bool  firstReading = true;

#define WINDOW       5               // median window (cycles)
#define FILTER_ALPHA 0.3             // exponential filter (lower = smoother, more lag)
float   history[NUM_ARM][WINDOW];
uint8_t historyPos = 0;

unsigned long tCycle = 0;
unsigned long tReport = 0;

// Point following (P command)
bool  following = false;
float target[NUM_ARM];
unsigned long tLastP = 0;
unsigned long followStart = 0;
const unsigned long NO_P_LIMIT = 250;       // ms

const unsigned long CYCLE         = 20;     // ms (servo PWM period)
const unsigned long REPORT_MOVING = 40;     // ms
const unsigned long REPORT_IDLE   = 500;    // ms


// =====================================================
// SERVOS
// =====================================================

void writeServo(int i) {
  if (!SERVO_ENABLED[i]) return;
  float a = constrain(output[i] * SERVO_DIR[i], -90.0, 90.0);
  int us = (int)lround(SERVO_MIN_US + (a + 90.0) * (SERVO_MAX_US - SERVO_MIN_US) / 180.0);
  servos[i].writeMicroseconds(us);
}


// =====================================================
// POTENTIOMETERS: median of 9 readings + exponential filter
// =====================================================

float readVoltage(int pin) {
  const int N = 9;
  uint16_t m[N];
  for (int i = 0; i < N; i++) {
    m[i] = analogReadMilliVolts(pin);
  }
  for (int i = 1; i < N; i++) {          // insertion sort: only a few samples
    uint16_t v = m[i];
    int j = i - 1;
    while (j >= 0 && m[j] > v) {
      m[j + 1] = m[j];
      j--;
    }
    m[j + 1] = v;
  }
  return (m[3] + m[4] + m[5]) / 3000.0;  // mean of the 3 middle samples, in volts
}

// Median of the last WINDOW cycles: removes isolated spikes
// (20 ms between readings: a median of 5 discards spikes of up to 2 cycles)
float historyMedian(const float *h) {
  float c[WINDOW];
  for (int i = 0; i < WINDOW; i++) {
    float v = h[i];
    int j = i - 1;
    while (j >= 0 && c[j] > v) {
      c[j + 1] = c[j];
      j--;
    }
    c[j + 1] = v;
  }
  return c[WINDOW / 2];
}

void readSensors() {
  for (int i = 0; i < NUM_ARM; i++) {
    if (!SERVO_ENABLED[i]) {
      sensorValid[i] = false;
      measured[i] = output[i];           // no sensor: report the commanded value
      continue;
    }
    float v = readVoltage(sensorPins[i]);
    if (firstReading) {
      for (int k = 0; k < WINDOW; k++) history[i][k] = v;
    } else {
      history[i][historyPos] = v;
    }
    float vm = historyMedian(history[i]);
    voltage[i] = firstReading ? vm : voltage[i] + FILTER_ALPHA * (vm - voltage[i]);
    sensorValid[i] = voltage[i] >= VOLTAGE_MIN && voltage[i] <= VOLTAGE_MAX;
    float physical = (voltage[i] - OFFSET[i]) / SLOPE[i];
    measured[i] = constrain(physical, 0.0, 180.0) - 90.0;
  }
  historyPos = (historyPos + 1) % WINDOW;
  firstReading = false;
}


// =====================================================
// TRAPEZOIDAL PROFILE
//
//   v = (qf - q0) / (tf - tc)      cruise velocity
//   a = v / tc                     acceleration
//
//   0 <= t < tc         q = q0 + a t^2 / 2
//   tc <= t <= tf - tc  q = q0 + v (t - tc/2)
//   tf - tc < t < tf    q = qf - a (tf - t)^2 / 2
//   t >= tf             q = qf
// =====================================================

float trapezoid(float q0, float qf, float tf, float tc, float t) {
  if (t <= 0)  return q0;
  if (t >= tf) return qf;
  float v = (qf - q0) / (tf - tc);
  float a = v / tc;
  if (t < tc)      return q0 + 0.5 * a * t * t;
  if (t > tf - tc) return qf - 0.5 * a * (tf - t) * (tf - t);
  return q0 + v * (t - 0.5 * tc);
}

// Prepares a motion from the current output. If with tf and tc any
// joint would exceed vMax or aMax, both times are stretched by the
// same factor (v drops with 1/k and a with 1/k^2).
// Returns the tf that was used.
float startMotion(Motion &mv, const float *dest, float tf, float tc, float vMax, float aMax) {

  tf = max(tf, 0.05f);
  tc = constrain(tc, 0.05f * tf, 0.5f * tf);

  float dMax = 0;
  for (int k = 0; k < mv.n; k++) {
    mv.q0[k] = output[mv.first + k];
    mv.qf[k] = SERVO_ENABLED[mv.first + k] ? constrain(dest[k], -90.0, 90.0) : mv.q0[k];
    dMax = max(dMax, fabsf(mv.qf[k] - mv.q0[k]));
  }

  float v = dMax / (tf - tc);
  float a = v / tc;
  float k = max(1.0f, max(v / vMax, sqrtf(a / aMax)));

  mv.tf = tf * k;
  mv.tc = tc * k;
  mv.startMs = millis();
  mv.active = true;
  return mv.tf;
}

// Advances a motion. Returns true on the cycle in which it finishes.

bool advance(Motion &mv) {
  if (!mv.active) return false;
  float t = (millis() - mv.startMs) / 1000.0;
  for (int k = 0; k < mv.n; k++) {
    output[mv.first + k] = trapezoid(mv.q0[k], mv.qf[k], mv.tf, mv.tc, t);
  }
  if (t >= mv.tf) {
    mv.active = false;
    return true;
  }
  return false;
}


// =====================================================
// FEEDBACK
// =====================================================

#if USE_LCD
void updateLcd() {
  char buf[17];
  if (!lcdSecond) {
    snprintf(buf, 17, "J1:%-4d J2:%-4d", (int)round(measured[0]), (int)round(measured[1]));
    lcd.setCursor(0, 0); lcd.print(buf);
    snprintf(buf, 17, "J3:%-4d J4:%-4d", (int)round(measured[2]), (int)round(measured[3]));
    lcd.setCursor(0, 1); lcd.print(buf);
  } else {
    snprintf(buf, 17, "J5:%-4d J6:%-4d", (int)round(measured[4]), (int)round(measured[5]));
    lcd.setCursor(0, 0); lcd.print(buf);
    snprintf(buf, 17, "%-16s", arm.active ? "MOVING..." : "IDLE");
    lcd.setCursor(0, 1); lcd.print(buf);
  }
}
#endif

void report() {
  long t = arm.active ? (long)(millis() - arm.startMs)
         : following  ? (long)(millis() - followStart) : -1;
  Serial.print("R:");
  Serial.print(t);
  for (int i = 0; i < NUM_ARM; i++) {
    Serial.print(',');
    Serial.print(output[i], 1);
  }
  for (int i = 0; i < NUM_ARM; i++) {
    Serial.print(',');
    Serial.print(measured[i], 1);
  }
  Serial.println();
}


// =====================================================
// COMMANDS
// =====================================================

void processLine(char *line) {

  if (strcmp(line, "STOP") == 0) {
    arm.active = false;              // the output stays where it is
    gripper.active = false;
    following = false;
    Serial.println("STOPPED");
    return;
  }

  if (strncmp(line, "P:", 2) == 0) {

    if (arm.active) {
      Serial.println("ERROR:BUSY");
      return;
    }

    float v[NUM_ARM];
    int n = 0;
    char *p = strtok(line + 2, ",");
    while (p != NULL && n < NUM_ARM) {
      v[n++] = atof(p);
      p = strtok(NULL, ",");
    }
    if (n != NUM_ARM) {
      Serial.println("ERROR:P needs 6 angles");
      return;
    }

    for (int i = 0; i < NUM_ARM; i++) {
      target[i] = constrain(v[i], -90.0, 90.0);
    }
    if (!following) {
      followStart = millis();
    }
    following = true;
    tLastP = millis();
    return;
  }

  if (strncmp(line, "GRIP:", 5) == 0) {
    float closure = constrain(atof(line + 5), 0.0, 100.0);
    float dest = 90.0 * closure / 100.0 - 90.0;     // 0 % = -90 open, 100 % = 0 closed
    startMotion(gripper, &dest, GRIP_TF, GRIP_TC, 1000.0, 10000.0);
    return;
  }

  if (strncmp(line, "MOVE:", 5) == 0) {

    if (arm.active) {
      Serial.println("ERROR:BUSY");
      return;
    }

    float v[2 + NUM_ARM];
    int n = 0;
    char *p = strtok(line + 5, ",");
    while (p != NULL && n < 2 + NUM_ARM) {
      v[n++] = atof(p);
      p = strtok(NULL, ",");
    }
    if (n != 2 + NUM_ARM || v[0] <= 0) {
      Serial.println("ERROR:MOVE needs tf,tc and 6 angles");
      return;
    }

    following = false;
    float tfUsed = startMotion(arm, v + 2, v[0], v[1], VEL_MAX, ACC_MAX);
    if (tfUsed > v[0] * 1.001) {
      Serial.print("WARN:tf stretched to ");
      Serial.print(tfUsed, 2);
      Serial.println(" s by the speed limits");
    }
    return;
  }

  Serial.print("ERROR:unknown command: ");
  Serial.println(line);
}

// Non-blocking read: the line is built character by character

char lineBuffer[96];
uint8_t lineLength = 0;

void readSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineLength > 0) {
        lineBuffer[lineLength] = '\0';
        processLine(lineBuffer);
        lineLength = 0;
      }
    } else if (lineLength < sizeof(lineBuffer) - 1) {
      lineBuffer[lineLength++] = toupper(c);
    } else {
      lineLength = 0;                // line too long: discarded
    }
  }
}


// =====================================================
// SETUP
// =====================================================

void setup() {
  Serial.begin(115200);
  delay(300);

#if USE_LCD
  lcd.init();
  lcd.backlight();
  lcd.clear();
  lcd.setCursor(0, 0); lcd.print("Robot arm 6DOF");
  lcd.setCursor(0, 1); lcd.print("Starting...    ");
#endif

  for (int i = 0; i < NUM_ARM; i++) {
    pinMode(sensorPins[i], INPUT);
    analogSetPinAttenuation(sensorPins[i], ADC_11db);
  }

  // Find out where the arm is before powering the servos
  for (int k = 0; k < 2 * WINDOW; k++) {
    readSensors();
    delay(20);
  }
  for (int i = 0; i < NUM_ARM; i++) {
    output[i] = sensorValid[i] ? measured[i] : 0.0;
  }
  output[GRIPPER] = 0.0;             // gripper closed

  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  ESP32PWM::allocateTimer(3);

  // Servos are attached one at a time at their current position: no jumps
  // and no sudden current demand
  for (int i = 0; i < NUM_SERVOS; i++) {
    if (!SERVO_ENABLED[i]) continue;
    servos[i].setPeriodHertz(50);
    servos[i].attach(servoPins[i], SERVO_MIN_US, SERVO_MAX_US);
    writeServo(i);
    delay(150);
  }

  // Then they go slowly to home
  float home[NUM_ARM] = {0, 0, 0, 0, 0, 0};
  startMotion(arm, home, 0.1, 0.025, VEL_STARTUP, ACC_STARTUP);

#if USE_LCD
  lcd.clear();
#endif
  Serial.println("READY");
}


// =====================================================
// LOOP
// =====================================================

void loop() {

  readSerial();

  unsigned long now = millis();

  if (now - tCycle >= CYCLE) {
    tCycle = now;

    readSensors();

    if (advance(arm)) {
      Serial.println("DONE:ARM");
    }
    if (advance(gripper)) {
      Serial.println("DONE:GRIP");
    }
    if (following) {
      if (now - tLastP > NO_P_LIMIT) {
        following = false;                   // the stream stopped: stay where it is
      } else {
        float maxStep = VEL_MAX * CYCLE / 1000.0;
        for (int i = 0; i < NUM_ARM; i++) {
          if (SERVO_ENABLED[i]) {
            output[i] += constrain(target[i] - output[i], -maxStep, maxStep);
          }
        }
      }
    }
    for (int i = 0; i < NUM_SERVOS; i++) {
      writeServo(i);
    }
  }

  if (now - tReport >= (arm.active || following ? REPORT_MOVING : REPORT_IDLE)) {
    tReport = now;
    report();
  }

#if USE_LCD
  // LCD: alternates J1-J4 / J5-J6 every 2 seconds
  if (now - tLcd >= 2000) {
    tLcd = now;
    lcdSecond = !lcdSecond;
    updateLcd();
  }
#endif
}
