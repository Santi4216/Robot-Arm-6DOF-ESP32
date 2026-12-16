"""
kinematics.py - Kinematic model of the 6-DOF robot arm with gripper

Everything the trajectory planners need:
  - Forward kinematics (Denavit-Hartenberg)
  - Inverse kinematics with wrist decoupling (elbow up / elbow down)
  - Geometric Jacobian
  - Conversion of DH angles to servo angles (ESP32) and to the URDF (Gazebo)

Units: angles in degrees and distances in millimeters unless noted.
"""

import numpy as np


# =====================================================================
# ROBOT PARAMETERS (measured on the real robot, in mm)
#
#   L1: base support        -> shoulder axis (J2)
#   L2: shoulder (J2)       -> elbow (J3)
#   LW: elbow (J3)          -> wrist center (J4, J5, J6)
#   LT: wrist center        -> gripper grasp point
# =====================================================================

L1 = 110.0
L2 = 110.0
LW = 100.0
LT = 130.0

# DH table (home = arm fully vertical)
#   i   theta_i    d_i    a_i   alpha_i
#   1   q1         L1     0     -90
#   2   q2 - 90    0      L2      0
#   3   q3 - 90    0      0     -90
#   4   q4         LW     0     +90
#   5   q5         0      0     -90
#   6   q6         LT     0       0

DH_THETA_OFFSET = np.radians([0.0, -90.0, -90.0, 0.0, 0.0, 0.0])
DH_D = np.array([L1, 0.0, 0.0, LW, 0.0, LT])
DH_A = np.array([0.0, L2, 0.0, 0.0, 0.0, 0.0])
DH_ALPHA = np.radians([-90.0, 0.0, -90.0, 90.0, -90.0, 0.0])

# Servo limits (degrees). 0 = physical servo at 90 = home.
Q_MIN = -90.0
Q_MAX = 90.0

# Rotation direction of each servo relative to DH (J3 and J5 inverted)
SERVO_SIGN = np.array([1, 1, -1, 1, -1, 1], dtype=float)

# What must be added to each q so the URDF stands vertical at home
URDF_OFFSET = np.array([90.0, 0.0, 90.0, 0.0, -90.0, 90.0])

# Rotation of each URDF finger between closed gripper (0) and open (degrees)
FINGER_OPENING = np.array([89.01, 82.94])


# =====================================================================
# ROTATIONS
# =====================================================================

def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rpy_to_matrix(roll, pitch, yaw):
    """Orientation from roll, pitch, yaw in degrees: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = np.radians([roll, pitch, yaw])
    return rot_z(y) @ rot_y(p) @ rot_x(r)


def matrix_to_rpy(R):
    """Inverse of rpy_to_matrix. Returns (roll, pitch, yaw) in degrees."""
    pitch = np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0]))
    if abs(np.cos(pitch)) < 1e-9:              # gimbal lock: yaw and roll share an axis
        roll = 0.0
        yaw = np.arctan2(-R[0, 1], R[1, 1])
    else:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.degrees([roll, pitch, yaw])


def axis_angle(R):
    """Rotation R as a unit axis and an angle (rad)."""
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))
    if ang < 1e-9:
        return np.array([0.0, 0.0, 1.0]), 0.0
    if np.pi - ang < 1e-6:                      # 180 degrees: the axis comes from the diagonal
        k = np.sqrt(np.clip((np.diag(R) + 1) / 2, 0, None))
        i = int(np.argmax(k))
        k[[j for j in range(3) if j != i]] = R[i, [j for j in range(3) if j != i]] / (2 * k[i])
        return k / np.linalg.norm(k), ang
    k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
    return k, ang


def rotation_about_axis(k, ang):
    """Rodrigues formula: rotation of 'ang' rad about the unit axis k."""
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def angle_between(Ra, Rb):
    """Angle (rad) of the rotation that takes Ra to Rb."""
    return axis_angle(Ra.T @ Rb)[1]


# =====================================================================
# FORWARD KINEMATICS
# =====================================================================

def dh_matrix(theta, d, a, alpha):
    """Homogeneous transform of one link (angles in rad)."""
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def frames(q):
    """List of the 7 matrices T0k (k = 0..6) for q in degrees."""
    T = np.eye(4)
    out = [T]
    qr = np.radians(q)
    for k in range(6):
        T = T @ dh_matrix(qr[k] + DH_THETA_OFFSET[k], DH_D[k], DH_A[k], DH_ALPHA[k])
        out.append(T)
    return out


def forward(q):
    """T06: pose of the grasp point for q in degrees."""
    return frames(q)[6]


# =====================================================================
# INVERSE KINEMATICS (wrist decoupling)
# =====================================================================

# |sin q5| below this is treated as a straight wrist (q5 = 0). A saved point
# with 1 decimal arrives with up to 0.1 degrees of rounding, and with that
# noise q4 would come out random.
SINGULAR_SB = 0.003


def _wrap(q):
    """Brings angles in degrees into the range -180 .. 180."""
    return (np.asarray(q) + 180.0) % 360.0 - 180.0


def within_limits(q):
    s = SERVO_SIGN * np.asarray(q)
    return bool(np.all(s >= Q_MIN - 1e-6) and np.all(s <= Q_MAX + 1e-6))


def inverse(p, R, q_current=None):
    """
    All solutions (up to 8) that bring the grasp point to p (mm)
    with orientation R.

      1) Wrist center:  pw = p - LT * R[:, 2]
      2) q1 = atan2(pwy, pwx)  (shoulder forward) or + 180 (shoulder back)
      3) Law of cosines for q3 (elbow up / elbow down)
      4) q2 = atan2(r, n) - atan2(LW sin q3, L2 + LW cos q3)
      5) R36 = R03^T R  ->  ZYZ Euler angles of the wrist (q5 = -beta)

    Returns a list of dictionaries with q (degrees) and its configuration.
    """
    if q_current is None:
        q_current = np.zeros(6)

    p = np.asarray(p, dtype=float)
    pw = p - LT * R[:, 2]
    r = np.hypot(pw[0], pw[1])
    n = pw[2] - L1
    D = np.hypot(r, n)

    if D > L2 + LW + 1e-6 or D < abs(L2 - LW) - 1e-6:
        return []                                   # the wrist cannot reach that point

    c3 = np.clip((r * r + n * n - L2 * L2 - LW * LW) / (2 * L2 * LW), -1.0, 1.0)
    q1_base = np.radians(q_current[0]) if r < 1e-6 else np.arctan2(pw[1], pw[0])

    solutions = []

    for shoulder in (1, -1):
        q1 = q1_base + (np.pi if shoulder == -1 else 0.0)
        rr = shoulder * r

        for elbow in (1, -1):
            s3 = elbow * np.sqrt(1 - c3 * c3)
            q3 = np.arctan2(s3, c3)
            q2 = np.arctan2(rr, n) - np.arctan2(LW * s3, L2 + LW * c3)

            R03 = rot_z(q1) @ rot_x(-np.pi / 2) @ rot_z(q2 + q3 - np.pi) @ rot_x(-np.pi / 2)
            M = R03.T @ R
            sb = np.hypot(M[0, 2], M[1, 2])

            for wrist in (1, -1):
                if sb < SINGULAR_SB:                # wrist singularity (J4 and J6 aligned)
                    if wrist == -1:
                        continue
                    q4 = np.radians(q_current[3])
                    if M[2, 2] > 0:
                        q5 = 0.0
                        q6 = np.arctan2(M[1, 0], M[0, 0]) - q4
                    else:
                        q5 = -np.pi
                        q6 = q4 - np.arctan2(-M[1, 0], -M[0, 0])
                else:
                    beta = np.arctan2(wrist * sb, M[2, 2])
                    q4 = np.arctan2(wrist * M[1, 2], wrist * M[0, 2])
                    q6 = np.arctan2(wrist * M[2, 1], -wrist * M[2, 0])
                    q5 = -beta

                q = _wrap(np.degrees([q1, q2, q3, q4, q5, q6]))
                solutions.append({
                    'q': q,
                    'elbow': 'up' if shoulder * q[2] >= 0 else 'down',
                    'valid': within_limits(q),
                })

    return solutions


def solve_point(p, R, elbow, q_ref=None, R_ref=None):
    """
    Picks the solution of the requested configuration ('up' or 'down') that
    respects the servo limits and is closest to q_ref.

    The gripper is symmetric (two identical fingers): turning it 180 degrees
    about its axis gives the same grasp, so R * Rz(180) is also tried. If
    R_ref is given, the variant most similar to that orientation is preferred
    (so that A and B use the same side of the gripper).

    Returns (q, R_used) or (None, None) if there is no valid solution.
    """
    if q_ref is None:
        q_ref = np.zeros(6)

    variants = [R, R @ rot_z(np.pi)]
    if R_ref is not None:
        variants.sort(key=lambda Rv: angle_between(R_ref, Rv))

    for Rv in variants:
        candidates = [s['q'] for s in inverse(p, Rv, q_ref)
                      if s['valid'] and s['elbow'] == elbow]
        if candidates:
            q = min(candidates, key=lambda qc: np.sum((qc - q_ref) ** 2))
            return q, Rv

    return None, None


# =====================================================================
# GEOMETRIC JACOBIAN
#
#   For a revolute joint i:
#     Jp_i = z_{i-1} x (p_e - p_{i-1})      (linear velocity, mm/rad)
#     Jo_i = z_{i-1}                        (angular velocity)
# =====================================================================

def jacobian(q):
    T = frames(q)
    pe = T[6][:3, 3]
    J = np.zeros((6, 6))
    for i in range(6):
        z = T[i][:3, 2]
        o = T[i][:3, 3]
        J[:3, i] = np.cross(z, pe - o)
        J[3:, i] = z
    return J


REF_LENGTH = 100.0    # mm: scale so linear and angular rows weigh about the same


def min_sigma(q):
    """Smallest singular value of the normalized Jacobian: 0 = singularity."""
    J = jacobian(q)
    J[:3, :] /= REF_LENGTH
    return float(np.linalg.svd(J, compute_uv=False)[-1])


# =====================================================================
# CONVERSIONS TO THE ACTUATORS
# =====================================================================

def to_servo(q):
    """DH angles -> angles the ESP32 receives (-90 .. 90)."""
    return SERVO_SIGN * np.asarray(q)


def from_servo(s):
    """Servo angles -> DH angles."""
    return SERVO_SIGN * np.asarray(s)


def gripper_to_servo(closure):
    """Closure percentage (0 open, 100 closed) -> gripper servo angle."""
    return 90.0 * np.clip(closure, 0, 100) / 100.0 - 90.0


def to_urdf(q, closure):
    """DH angles and gripper closure -> the 8 URDF positions in radians (J1..J6, G1, G2)."""
    fingers = FINGER_OPENING * (100.0 - np.clip(closure, 0, 100)) / 100.0
    return np.radians(np.concatenate([np.asarray(q) + URDF_OFFSET, fingers]))
