// Test harness: runs the firmware on a PC with a simulated clock, servos and potentiometers.
// Script on stdin, one line each:
//   at <ms> <text>      send <text>\n to the serial port at that time
//   probe <ms>          print servo pulses at that time
//   end <ms>            stop the run
#include "Arduino.h"
#include "ESP32Servo.h"

unsigned long fake_ms = 0;
SerialStub Serial;

#include "../../firmware/robot_arm/robot_arm.ino"

// A servo follows its command instantly; the potentiometer reads that physical angle.
static double physical_angle(int joint) {
  if (!servos[joint].attached) return 90.0;
  return (servos[joint].us - 500) * 180.0 / 2000.0;
}
uint32_t analogReadMilliVolts(int pin) {
  for (int i = 0; i < NUM_ARM; i++)
    if (sensorPins[i] == pin) {
      double v = SLOPE[i] * physical_angle(i) + OFFSET[i];
      return (uint32_t)lround(v * 1000.0);
    }
  return 0;
}

struct Event { unsigned long t; int kind; std::string text; };

int main() {
  std::deque<Event> events;
  unsigned long end_ms = 1000;
  char kind[16];
  char line[256];
  while (fgets(line, sizeof line, stdin)) {
    unsigned long t;
    if (sscanf(line, "%15s %lu", kind, &t) < 2) continue;
    if (!strcmp(kind, "at")) {
      char *p = strchr(strchr(line, ' ') + 1, ' ') + 1;
      std::string text(p);
      while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
      events.push_back({t, 0, text});
    } else if (!strcmp(kind, "probe")) events.push_back({t, 1, ""});
    else if (!strcmp(kind, "end")) end_ms = t;
  }
  setup();
  size_t flushed = 0;
  auto flush = [&]() {
    size_t pos;
    std::string &o = Serial.out;
    while ((pos = o.find('\n', flushed)) != std::string::npos) {
      printf("[%lu] %s\n", fake_ms, o.substr(flushed, pos - flushed).c_str());
      flushed = pos + 1;
    }
  };
  flush();
  for (; fake_ms <= end_ms; fake_ms++) {
    while (!events.empty() && events.front().t <= fake_ms) {
      Event e = events.front();
      events.pop_front();
      if (e.kind == 0) {
        for (char c : e.text) Serial.in.push_back(c);
        Serial.in.push_back('\n');
      } else {
        printf("[%lu] SERVOS", fake_ms);
        for (int i = 0; i < NUM_SERVOS; i++) printf(" %d", servos[i].us);
        printf("\n");
      }
    }
    loop();
    flush();
  }
  return 0;
}
