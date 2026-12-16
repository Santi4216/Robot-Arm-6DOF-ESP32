#pragma once
#include "Arduino.h"

struct Servo {
  int pin = -1;
  int us = -1;
  bool attached = false;
  void setPeriodHertz(int) {}
  void attach(int p, int, int) { pin = p; attached = true; }
  void writeMicroseconds(int v) { us = v; }
};

struct ESP32PWM {
  static void allocateTimer(int) {}
};
