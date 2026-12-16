"""Compiles the ESP32 firmware for the PC against Arduino/ESP32 stubs and checks its behaviour
with scripted serial sessions (simulated clock, servos and potentiometers)."""
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUBS = ROOT / 'tests' / 'firmware_stubs'
HAVE_GPP = shutil.which('g++') is not None
BIN = None


def us_to_deg(us):
    return (us - 500) * 180.0 / 2000.0 - 90.0


@unittest.skipUnless(HAVE_GPP, 'g++ not available')
class Firmware(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.bin = str(Path(cls.tmp.name) / 'fw')
        r = subprocess.run(['g++', '-std=c++17', '-Wall', '-Wextra', '-Werror', f'-I{STUBS}',
                            '-o', cls.bin, str(STUBS / 'harness.cpp')], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_script(self, script):
        r = subprocess.run([self.bin], input=script, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0)
        return [ln for ln in r.stdout.splitlines()]

    @staticmethod
    def texts(lines):
        return [re.sub(r'^\[\d+\] ', '', ln) for ln in lines if not re.match(r'^\[\d+\] (R:|SERVOS)', ln)]

    @staticmethod
    def servos(lines):
        return [[int(x) for x in ln.split()[2:]] for ln in lines if ' SERVOS ' in ln]

    def test_boot_goes_home_and_reports_ready(self):
        lines = self.run_script('probe 3000\nend 3100\n')
        self.assertEqual(self.texts(lines)[:2], ['READY', 'DONE:ARM'])
        self.assertTrue(all(abs(us_to_deg(u)) < 0.5 for u in self.servos(lines)[0]))

    def test_move_reaches_target_and_all_joints_finish_together(self):
        lines = self.run_script('at 2000 MOVE:2,0.5,30,-20,10,0,0,40\nprobe 2900\nprobe 5000\nend 5100\n')
        mid, end = self.servos(lines)
        target = [30, -20, 10, 0, 0, 40]
        for u, t in zip(end[:6], target):
            self.assertAlmostEqual(us_to_deg(u), t, delta=0.2)
        self.assertEqual(self.texts(lines).count('DONE:ARM'), 2)     # boot home + this move
        # at mid-move every joint is at a similar fraction of its way (synchronized)
        fracs = [us_to_deg(m) / t for m, t in zip(mid[:6], target) if t]
        self.assertLess(max(fracs) - min(fracs), 0.05)

    def test_short_time_is_stretched(self):
        lines = self.run_script('at 2000 MOVE:0.2,0.05,90,0,0,0,0,0\nend 6000\n')
        self.assertTrue(any(t.startswith('WARN:tf stretched') for t in self.texts(lines)))
        done = [ln for ln in lines if 'DONE:ARM' in ln][-1]
        t_done = int(re.match(r'\[(\d+)\]', done).group(1))
        self.assertGreaterEqual(t_done - 2000, 90 / 60 * 1000 * 0.95)   # at most 60 deg/s

    def test_angles_are_clamped(self):
        lines = self.run_script('at 2000 MOVE:2,0.5,150,-150,0,0,0,0\nprobe 5000\nend 5100\n')
        end = self.servos(lines)[0]
        self.assertAlmostEqual(us_to_deg(end[0]), 90, delta=0.2)
        self.assertAlmostEqual(us_to_deg(end[1]), -90, delta=0.2)

    def test_busy_while_moving(self):
        lines = self.run_script('at 2000 MOVE:3,0.5,30,0,0,0,0,0\nat 2500 MOVE:1,0.2,0,0,0,0,0,0\n'
                                'at 2600 P:1,2,3,4,5,6\nend 2700\n')
        self.assertEqual(self.texts(lines).count('ERROR:BUSY'), 2)

    def test_stop(self):
        lines = self.run_script('at 2000 MOVE:4,1,60,0,0,0,0,0\nat 3000 STOP\nprobe 3200\nprobe 5000\nend 5100\n')
        self.assertIn('STOPPED', self.texts(lines))
        a, b = self.servos(lines)
        self.assertEqual(a, b)                                  # stays where it stopped
        self.assertGreater(us_to_deg(a[0]), 5)
        self.assertLess(us_to_deg(a[0]), 59)

    def test_bad_commands(self):
        lines = self.run_script('at 2000 MOVE:1,0.2,1,2\nat 2100 MOVE:-1,0.2,0,0,0,0,0,0\n'
                                'at 2200 P:1,2\nat 2300 HELLO\nend 2400\n')
        t = self.texts(lines)
        self.assertIn('ERROR:MOVE needs tf,tc and 6 angles', t)
        self.assertIn('ERROR:P needs 6 angles', t)
        self.assertIn('ERROR:unknown command: HELLO', t)
        self.assertEqual(t.count('ERROR:MOVE needs tf,tc and 6 angles'), 2)

    def test_commands_are_case_insensitive(self):
        lines = self.run_script('at 2000 move:2,0.5,20,0,0,0,0,0\nprobe 5000\nend 5100\n')
        self.assertAlmostEqual(us_to_deg(self.servos(lines)[0][0]), 20, delta=0.2)

    def test_streamed_points_are_followed_and_time_out(self):
        script = ''.join(f'at {2000 + 20 * i} P:30,0,0,0,0,0\n' for i in range(40))
        script += 'probe 2900\nprobe 4000\nend 4100\n'
        lines = self.run_script(script)
        a, b = self.servos(lines)
        self.assertAlmostEqual(us_to_deg(a[0]), 30, delta=0.5)   # reached the target
        self.assertEqual(a[0], b[0])                              # and holds without new P

    def test_stream_stop_freezes_arm(self):
        script = ''.join(f'at {2000 + 20 * i} P:90,0,0,0,0,0\n' for i in range(10))
        script += 'probe 2600\nprobe 4000\nend 4100\n'
        a, b = self.servos(self.run_script(script))
        self.assertEqual(a[0], b[0])
        self.assertLess(us_to_deg(b[0]), 30)                      # about 0.45 s at 60 deg/s, then it holds

    def test_stream_speed_is_limited(self):
        script = ''.join(f'at {2000 + 20 * i} P:90,0,0,0,0,0\n' for i in range(50))
        script += 'probe 3000\nend 3100\n'
        deg = us_to_deg(self.servos(self.run_script(script))[0][0])
        self.assertLessEqual(deg, 60 * 1.0 + 1.5)                 # 1 s at 60 deg/s at most

    def test_gripper(self):
        lines = self.run_script('at 2000 GRIP:100\nprobe 4000\nat 4100 GRIP:0\nprobe 6000\nend 6100\n')
        a, b = self.servos(lines)
        self.assertAlmostEqual(us_to_deg(a[6]), 0, delta=0.2)
        self.assertAlmostEqual(us_to_deg(b[6]), -90, delta=0.2)
        self.assertEqual(self.texts(lines).count('DONE:GRIP'), 2)

    def test_status_report_rates_and_format(self):
        lines = self.run_script('at 2000 MOVE:3,0.5,30,0,0,0,0,0\nend 5500\n')
        rs = [(int(re.match(r'\[(\d+)\]', ln).group(1)), ln.split('] ')[1])
              for ln in lines if '] R:' in ln]
        for _, r in rs:
            self.assertEqual(len(r[2:].split(',')), 13)
        idle = [t for t, r in rs if r.startswith('R:-1')]
        moving = [t for t, r in rs if not r.startswith('R:-1')]
        self.assertGreater(len(moving), 40)                       # about 25 per second
        self.assertTrue(all(b - a >= 400 for a, b in zip(idle, idle[1:])))

    def test_long_line_is_discarded(self):
        lines = self.run_script('at 2000 ' + 'A' * 200 + '\nat 2100 MOVE:2,0.5,20,0,0,0,0,0\nprobe 5000\nend 5100\n')
        self.assertAlmostEqual(us_to_deg(self.servos(lines)[0][0]), 20, delta=0.2)

    def test_acceleration_is_limited_when_time_is_stretched(self):
        probes = ''.join(f'probe {2000 + 100 * k}\n' for k in range(0, 6))
        lines = self.run_script('at 2000 MOVE:0.2,0.1,90,0,0,0,0,0\n' + probes + 'end 2600\n')
        pos = [us_to_deg(s[0]) for s in self.servos(lines)]
        vel = [(b - a) / 0.1 for a, b in zip(pos, pos[1:])]
        self.assertLessEqual(vel[0], 120 * 0.1 + 2)               # a <= 120 deg/s2 from rest
        self.assertLessEqual(max(vel), 60 + 2)

    def test_stop_also_stops_the_gripper(self):
        lines = self.run_script('at 2000 GRIP:0\nat 2500 STOP\nprobe 2600\nprobe 5000\nend 5100\n')
        a, b = self.servos(lines)
        self.assertEqual(a[6], b[6])
        self.assertLess(us_to_deg(b[6]), -10)                    # it started opening
        self.assertGreater(us_to_deg(b[6]), -85)                 # and did not finish

    def test_lcd_is_disabled_by_default(self):
        src = (ROOT / 'firmware' / 'robot_arm' / 'robot_arm.ino').read_text()
        self.assertIn('#define USE_LCD 0', src)


if __name__ == '__main__':
    unittest.main()
