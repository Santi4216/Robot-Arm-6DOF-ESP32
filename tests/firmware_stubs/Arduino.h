// Minimal Arduino/ESP32 stand-ins so the firmware compiles and runs on a PC.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <deque>

#define constrain(a, lo, hi) ((a) < (lo) ? (lo) : ((a) > (hi) ? (hi) : (a)))
#define max(a, b) ((a) > (b) ? (a) : (b))
#define min(a, b) ((a) < (b) ? (a) : (b))
#define INPUT 0
#define ADC_11db 3

extern unsigned long fake_ms;
inline unsigned long millis() { return fake_ms; }
inline void delay(unsigned long ms) { fake_ms += ms; }
inline void pinMode(int, int) {}
inline void analogSetPinAttenuation(int, int) {}
uint32_t analogReadMilliVolts(int pin);

struct SerialStub {
  std::deque<char> in;
  std::string out;
  void begin(long) {}
  int available() { return (int)in.size(); }
  int read() { char c = in.front(); in.pop_front(); return c; }
  void print(const char *s) { out += s; }
  void print(char c) { out += c; }
  void print(long v) { out += std::to_string(v); }
  void print(int v) { out += std::to_string(v); }
  void print(float v, int d = 2) { char b[40]; snprintf(b, sizeof b, "%.*f", d, v); out += b; }
  void print(double v, int d = 2) { print((float)v, d); }
  void println() { out += '\n'; }
  void println(const char *s) { print(s); out += '\n'; }
};
extern SerialStub Serial;
