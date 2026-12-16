# Serial protocol

115200 baud, one command per line terminated with `\n`. Commands are case-insensitive.
Lines longer than 95 characters are discarded.

## PC -> ESP32

| Command | Meaning |
|---|---|
| `MOVE:tf,tc,s1,s2,s3,s4,s5,s6` | Synchronized trapezoidal move. `tf` = duration (s), `tc` = acceleration time (s), `s1..s6` = target servo angles (degrees, -90..90). If `tf` is too short for the speed/acceleration limits (60 deg/s, 120 deg/s²) it is stretched and `WARN:` is sent. |
| `GRIP:c` | Gripper closure in percent (0 open, 100 closed), 1.2 s profile. |
| `P:s1,s2,s3,s4,s5,s6` | One point of a streamed trajectory (quadratic, Jacobian or manual jog). Must be repeated continuously: with no `P` for 250 ms the arm stops. Speed is limited to 60 deg/s. |
| `STOP` | Stops the arm, the gripper and any streaming where they are. |

`MOVE` and `P` are refused with `ERROR:BUSY` while a `MOVE` is running.

## ESP32 -> PC

| Line | Meaning |
|---|---|
| `READY` | Boot finished (the arm is travelling slowly to home). |
| `R:t,c1..c6,m1..m6` | Status. `t` = ms since the move started (`-1` = idle), `c` = commanded angles, `m` = angles measured by the potentiometers. 25 per second while moving, 2 per second idle. |
| `DONE:ARM` / `DONE:GRIP` | A move finished. |
| `STOPPED` | Reply to `STOP`. |
| `WARN:...` | Informational (e.g. time stretched). |
| `ERROR:...` | `BUSY`, wrong argument count, unknown command. |

## Angle conventions

Servo angles are -90..90 with 0 = home. The GUI works in DH angles; the sign of
J3 and J5 is inverted between both (`kinematics.SERVO_SIGN`).
