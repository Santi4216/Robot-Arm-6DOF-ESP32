"""
comm.py - Link with the ESP32 (serial port) and with Gazebo (UDP)

ESP32 (115200 baud, lines terminated with \\n)
  The GUI sends:
    MOVE:tf,tc,s1,s2,s3,s4,s5,s6   trapezoidal profile to the servo angles s
    GRIP:c                          gripper closure in % (0 open, 100 closed)
    P:s1,...,s6                     one point of a streamed trajectory
    STOP                            stop the robot where it is
  The ESP32 replies:
    R:t,c1..c6,m1..m6   t = ms since the move started (-1 = idle)
                        c = commanded angle, m = measured angle (servo, degrees)
    DONE:ARM  DONE:GRIP  READY  STOPPED  WARN:...  ERROR:...

Gazebo
  The GUI sends over UDP a JSON list with the 8 URDF positions in radians
  (J1..J6, G1, G2). A separate ROS node (not included in this repository)
  is expected to publish them to the position controller of the simulated
  robot.
"""

import json
import queue
import socket
import threading
import time

import serial
import serial.tools.list_ports


class ESP32:
    BAUD = 115200

    def __init__(self):
        self.port = None
        self.queue = queue.Queue()         # messages for the GUI
        self.arm_done = threading.Event()
        self.gripper_done = threading.Event()
        self.ready = threading.Event()
        self.moving = False
        self._thread = None
        self._active = False
        self._lock = threading.Lock()

    @staticmethod
    def available_ports():
        return [p.device for p in serial.tools.list_ports.comports()]

    @property
    def connected(self):
        return self.port is not None and self.port.is_open

    def connect(self, name):
        self.disconnect()
        self.port = serial.Serial(name, self.BAUD, timeout=0.1)
        self.ready.clear()
        self._active = True
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def disconnect(self):
        self._active = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.port is not None:
            try:
                self.port.close()
            except serial.SerialException:
                pass
            self.port = None

    def send(self, text):
        if not self.connected:
            raise ConnectionError('The ESP32 is not connected.')
        with self._lock:
            self.port.write((text + '\n').encode('ascii'))

    def _read_loop(self):
        while self._active:
            try:
                line = self.port.readline().decode('ascii', errors='ignore').strip()
            except (serial.SerialException, OSError) as e:
                self.queue.put(('error', f'Connection lost: {e}'))
                self._active = False
                break
            if not line:
                continue
            self._process(line)

    def _process(self, line):
        if line.startswith('R:'):
            try:
                v = [float(x) for x in line[2:].split(',')]
            except ValueError:
                return
            if len(v) != 13:
                return
            self.moving = v[0] >= 0
            self.queue.put(('R', time.perf_counter(), v[0], v[1:7], v[7:13]))
            return

        if line == 'DONE:ARM':
            self.arm_done.set()
        elif line == 'DONE:GRIP':
            self.gripper_done.set()
        elif line == 'READY':
            self.ready.set()

        self.queue.put(('text', line))


class GazeboClient:
    """Plays a trajectory in Gazebo by sending each sample at its time."""

    def __init__(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._thread = None
        self.stop_event = threading.Event()

    def send(self, urdf_positions, ip, port):
        data = json.dumps([round(float(x), 5) for x in urdf_positions]).encode()
        self._sock.sendto(data, (ip, int(port)))

    def play(self, t, urdf_positions, ip, port):
        """t: times (s); urdf_positions: N x 8 in radians. Runs in a separate thread."""
        self.stop()
        self.stop_event.clear()

        def job():
            start = time.perf_counter()
            for ti, pos in zip(t, urdf_positions):
                if self.stop_event.is_set():
                    return
                wait = start + ti - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                try:
                    self.send(pos, ip, port)
                except OSError:
                    return

        self._thread = threading.Thread(target=job, daemon=True)
        self._thread.start()

    def stop(self):
        self.stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None
