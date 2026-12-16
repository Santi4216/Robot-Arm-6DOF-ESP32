# 6-DOF Robot Arm — Trajectory Planning GUI and ESP32 Firmware

Control software for a 6-degree-of-freedom servo robot arm with a gripper. A desktop GUI (PySide6) plans trajectories with three methods, previews them on the 3D CAD model, and executes them on the real robot through an ESP32 over a serial link. The ESP32 firmware generates the motion profiles and keeps every joint inside speed and acceleration limits.

Developed as the final lab project of the Robotics course (Mechatronics Engineering, Universidad Militar Nueva Granada). It received the maximum grade (5.0 out of 5.0 on the Colombian scale) for its accuracy and correct operation with every trajectory method. This repository is the English-language release of that project.

## Demo

The robot picking up and placing a ball, driven from the GUI:

<img src="docs/media/robot-pick-demo.gif" alt="Robot arm picking up a ball" width="400">

Pick-and-place task simulated in the GUI (screen recording):

<img src="docs/media/gui-simulation.gif" alt="Pick-and-place simulation in the GUI" width="720">

Joint positions and velocities of the same task:

<img src="docs/media/gui-plots.png" alt="Joint position and velocity plots" width="720">

Comparison of the three trajectory methods for the same A to B move:

<img src="docs/media/gui-comparison.png" alt="Comparison of the three methods" width="720">

Trajectory drawn over the CAD model:

<img src="docs/media/gui-3d.png" alt="3D view with the trajectory" width="720">

The full-length videos are attached to the [Releases](https://github.com/Santi4216/Robot-Arm-6DOF-ESP32/releases) page.

## My contribution

I developed this project on my own: the software (firmware and GUI), the kinematics and trajectory planning, the sensor characterization (potentiometer calibration), and the assembly of the robot.

## Features

- **Kinematics:** forward kinematics (Denavit-Hartenberg), closed-form inverse kinematics with wrist decoupling (up to 8 solutions, elbow up / elbow down), geometric Jacobian.
- **Three trajectory methods A → B:**
  - quadratic velocity profile (cubic polynomial, joint space)
  - trapezoidal velocity profile, synchronized so all joints start and stop together (joint space)
  - inverse Jacobian along a straight line (workspace), closed loop, damped near singularities
- **Limits respected everywhere:** 60 deg/s and 120 deg/s² per joint, ±90° per servo. If the requested time is too short, it is stretched and a warning is shown.
- **Pick-and-place task:** open, approach, grasp, carry, release and return home, with approach points along the gripper axis.
- **GUI:** 3D model from the URDF and STL meshes, position/velocity plots, a side-by-side comparison of the three methods (duration, peak velocity and acceleration, deviation from the line, minimum Jacobian singular value), manual jogging per joint, saving of points A and B.
- **Real robot:** the ESP32 reports commanded and measured joint angles (potentiometer feedback) and the GUI plots both.
- **Gazebo (optional):** the GUI can stream joint positions over UDP to a ROS node. The node itself is not included in this repository.

## Hardware

| Part | Notes |
|---|---|
| ESP32 development board | 115200 baud serial link to the PC |
| 7 hobby servos | 6 joints + gripper, powered from an external 5–6 V supply (5 A or more), common ground with the ESP32 |
| 6 potentiometers | Joint position feedback, wired to ADC1 pins |

| Joint | Servo signal | Potentiometer |
|---|---|---|
| J1 | GPIO 13 | GPIO 32 |
| J2 | GPIO 14 | GPIO 33 |
| J3 | GPIO 27 | GPIO 34 |
| J4 | GPIO 26 | GPIO 35 |
| J5 | GPIO 25 | GPIO 36 |
| J6 | GPIO 22 | GPIO 39 |
| Gripper | GPIO 19 | none |

An I2C 16x2 LCD to display the angles is supported by the firmware but is disabled by default (`USE_LCD`), because it shares GPIO 22 with the J6 servo. Details are in the firmware header.

Arm dimensions used by the kinematics (mm): L1 = 110, L2 = 110, LW = 100, LT = 130 (`python/kinematics.py`).

## Getting started

**Firmware:** open `firmware/robot_arm/robot_arm.ino` in the Arduino IDE with the ESP32 board package and the `ESP32Servo` library, then upload it.

**GUI:**

```bash
pip install -r requirements.txt
python python/gui.py
```

The GUI also works without the robot: simulation, plots and comparison need no connection. Pick the serial port in the side bar to execute on the real arm.

## Project structure

```
firmware/robot_arm/robot_arm.ino   ESP32 firmware (profile generation, safety limits, feedback)
python/kinematics.py               DH model, inverse kinematics, Jacobian
python/trajectories.py             quadratic, trapezoidal and inverse-Jacobian planners, metrics
python/tasks.py                    A -> B move and pick-and-place task
python/comm.py                     serial link with the ESP32, UDP client for Gazebo
python/urdf_model.py               URDF + STL loader for the 3D view
python/gui.py                      PySide6 interface
model/                             URDF and STL meshes
docs/PROTOCOL.md                   serial protocol
tests/                             automated tests
```

## Firmware safety

- No joint exceeds 60 deg/s or 120 deg/s²; longer times are requested automatically.
- On power-up the firmware reads the potentiometers to learn where the arm is, attaches the servos one at a time at that position, and then moves slowly to home.
- Streamed points (`P:`) stop the arm if they stop arriving for 250 ms.
- Angles are clamped to ±90° and malformed commands are rejected.

The serial protocol is documented in [docs/PROTOCOL.md](docs/PROTOCOL.md).

## Tests

```bash
python -m unittest discover -s tests
```

The suite runs on a PC without hardware (57 tests):

- kinematics: forward/inverse round trips over random poses, all 8 solutions reach the pose, Jacobian against finite differences, limits
- trajectories: profile endpoints, speed/acceleration limits, time stretching, straight-line tracking, pick-and-place sequence
- firmware: compiled with `g++ -Wall -Wextra -Werror` against Arduino/ESP32 stubs and driven with scripted serial sessions on a simulated clock, with simulated servos and potentiometers (synchronization, limits, streaming timeout, `STOP`, error handling, report rates)
- GUI: headless smoke test (offscreen Qt)
- repository hygiene: no personal data, English-only text, valid links, valid ESP32 pins

These tests run on the PC against simulated hardware. The original lab version of this firmware and GUI ran on the physical robot.

## Notes and limitations

- The serial commands were renamed to English for this release (`MOVE`, `GRIP`, `STOP`; replies `READY`, `DONE:ARM`, ...). Use the firmware and GUI from the same version.
- The Gazebo bridge node is not part of this repository; the URDF in `model/urdf` can be used to build one.

- `requirements.txt` pins `PyOpenGL<4`: with PyOpenGL 4.0.0 the 3D view of the GUI froze in testing with pyqtgraph 0.14 and PySide6 6.12 on Windows; PyOpenGL 3.1.10 works.

## License

MIT, see [LICENSE](LICENSE).
