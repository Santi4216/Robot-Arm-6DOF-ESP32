"""
trajectories.py - Trajectory planning

Methods (Siciliano and Sciavicco, ch. 4):

  Joint space
    - QUADRATIC velocity profile: the position is a cubic polynomial with
      zero initial and final velocity. The velocity is a parabola.
    - TRAPEZOIDAL velocity profile: constant acceleration, constant cruise
      velocity and constant deceleration. All joints are synchronized so
      they start and finish together.

  Workspace
    - INVERSE JACOBIAN: the grasp point follows the straight line A -> B
      (and the orientation turns uniformly). At every instant
      qdot = J^-1 (xdot_desired + K * error) is computed, i.e. closed-loop
      differential inverse kinematics, with damped least squares near
      singularities.

All methods respect a maximum joint velocity and acceleration: if the
requested time is too short, it is stretched and a warning is reported.
"""

from dataclasses import dataclass, field

import numpy as np

import kinematics as kin


# Safety limits (the same as the ESP32 firmware)
SAFE_MAX_VEL = 60.0     # deg/s
SAFE_MAX_ACC = 120.0    # deg/s^2

METHODS = {
    'quadratic': 'Quadratic (joint space)',
    'trapezoidal': 'Trapezoidal (joint space)',
    'jacobian': 'Inverse Jacobian (Cartesian)',
}


@dataclass
class Trajectory:
    method: str
    t: np.ndarray            # time (s), N
    q: np.ndarray            # DH angles (degrees), N x 6
    qd: np.ndarray           # velocities (deg/s), N x 6
    qdd: np.ndarray          # accelerations (deg/s^2), N x 6
    p: np.ndarray            # grasp point position (mm), N x 3
    tf: float                # final duration (s)
    tc: float = 0.0          # acceleration time (trapezoidal only)
    warnings: list = field(default_factory=list)


def _time_axis(tf, dt):
    n = max(2, int(round(tf / dt)) + 1)
    return np.linspace(0.0, tf, n)


def _end_effector_positions(q):
    return np.array([kin.forward(qi)[:3, 3] for qi in q])


# =====================================================================
# QUADRATIC VELOCITY PROFILE (cubic polynomial)
#
#   q(t)   = q0 + dq (3 tau^2 - 2 tau^3),        tau = t / tf
#   qd(t)  = dq (6 tau - 6 tau^2) / tf           -> parabola, maximum at tf/2
#   qdd(t) = dq (6 - 12 tau) / tf^2
#
#   Maximum velocity       = 1.5 dq / tf
#   Maximum acceleration   = 6 dq / tf^2  (at t = 0 and t = tf)
# =====================================================================

def min_tf_quadratic(dq, vmax, amax):
    d = np.max(np.abs(dq))
    return max(1.5 * d / vmax, np.sqrt(6.0 * d / amax))


def quadratic_profile(q0, qf, tf, t):
    tau = (t / tf)[:, None]
    dq = (qf - q0)[None, :]
    q = q0 + dq * (3 * tau ** 2 - 2 * tau ** 3)
    qd = dq * (6 * tau - 6 * tau ** 2) / tf
    qdd = dq * (6 - 12 * tau) / tf ** 2
    return q, qd, qdd


# =====================================================================
# TRAPEZOIDAL VELOCITY PROFILE (synchronized)
#
#   tc = acceleration time (same for all joints, tc <= tf/2)
#   v  = dq / (tf - tc)          cruise velocity of each joint
#   a  = v / tc                  acceleration of each joint
#
#   0 <= t < tc:           q = q0 + a t^2 / 2
#   tc <= t <= tf - tc:    q = q0 + v (t - tc / 2)
#   tf - tc < t <= tf:     q = qf - a (tf - t)^2 / 2
#
#   With frac = tc / tf:
#     v_max = dq / (tf (1 - frac))
#     a_max = dq / (tf^2 frac (1 - frac))
# =====================================================================

def min_tf_trapezoidal(dq, frac, vmax, amax):
    d = np.max(np.abs(dq))
    return max(d / (vmax * (1 - frac)), np.sqrt(d / (amax * frac * (1 - frac))))


def trapezoidal_profile(q0, qf, tf, tc, t):
    dq = qf - q0
    v = dq / (tf - tc)
    a = v / tc
    T = t[:, None]

    accel = T < tc
    brake = T > tf - tc

    q = np.where(accel, q0 + 0.5 * a * T ** 2,
                 np.where(brake, qf - 0.5 * a * (tf - T) ** 2, q0 + v * (T - tc / 2)))
    qd = np.where(accel, a * T, np.where(brake, a * (tf - T), v + 0 * T))
    qdd = np.where(accel, a + 0 * T, np.where(brake, -a + 0 * T, 0 * T))
    return q, qd, qdd


# =====================================================================
# JOINT-SPACE SEGMENTS
# =====================================================================

def joint_segment(method, q0, qf, tf, frac, dt, vmax, amax):
    """Trajectory q0 -> qf with the quadratic or trapezoidal profile."""
    q0 = np.asarray(q0, dtype=float)
    qf = np.asarray(qf, dtype=float)
    dq = qf - q0
    warnings = []

    if method == 'quadratic':
        tf_min = min_tf_quadratic(dq, vmax, amax)
    else:
        tf_min = min_tf_trapezoidal(dq, frac, vmax, amax)

    if tf < tf_min:
        warnings.append(f'tf stretched from {tf:.2f} s to {tf_min:.2f} s to stay under '
                        f'{vmax:.0f} deg/s and {amax:.0f} deg/s2')
        tf = tf_min

    tf = max(tf, 2 * dt)
    t = _time_axis(tf, dt)

    if method == 'quadratic':
        q, qd, qdd = quadratic_profile(q0, qf, tf, t)
        tc = 0.0
    else:
        tc = frac * tf
        q, qd, qdd = trapezoidal_profile(q0, qf, tf, tc, t)

    return Trajectory(method, t, q, qd, qdd, _end_effector_positions(q), tf, tc, warnings)


# =====================================================================
# WORKSPACE SEGMENT: INVERSE JACOBIAN
#
#   Path:         p(s) = pA + s (pB - pA)
#                 R(s) = RA Rot(k, s theta)     (k, theta: axis-angle of RA^T RB)
#   Time law:     s(t) cubic (starts and ends with zero velocity)
#
#   At every integration step (Euler, h = 5 ms):
#     e_p   = p_d - p
#     e_o   = 1/2 (n x n_d + s x s_d + a x a_d)
#     u     = [ v_d + K e_p ;  w_d + K e_o ]
#     qdot  = J^T (J J^T + lambda^2 I)^-1 u      (lambda > 0 only near
#                                                  a singularity)
#     q    <- q + qdot h
# =====================================================================

CLIK_GAIN = 20.0           # 1/s
INTEGRATION_STEP = 0.005   # s
SIGMA_THRESHOLD = 0.08     # below this the damping is activated
LAMBDA_MAX = 0.08


def _cubic_law(t, tf):
    tau = t / tf
    return 3 * tau ** 2 - 2 * tau ** 3, (6 * tau - 6 * tau ** 2) / tf


def _integrate_jacobian(q0, pB, RB, tf):
    T0 = kin.forward(q0)
    pA, RA = T0[:3, 3], T0[:3, :3]
    k_axis, theta = kin.axis_angle(RA.T @ RB)
    w_axis = RA @ k_axis * theta                     # rotation axis in the base frame

    n_steps = int(np.ceil(tf / INTEGRATION_STEP))
    tt = np.linspace(0.0, tf, n_steps + 1)
    h = tt[1] - tt[0]
    scale = np.array([1 / kin.REF_LENGTH] * 3 + [1.0] * 3)

    q = np.array(q0, dtype=float)
    Q = np.zeros((n_steps + 1, 6))
    QD = np.zeros((n_steps + 1, 6))
    max_error = 0.0
    min_sigma = np.inf

    for i, ti in enumerate(tt):
        s, sd = _cubic_law(ti, tf)
        p_d = pA + s * (pB - pA)
        R_d = RA @ kin.rotation_about_axis(k_axis, s * theta)
        v_d = sd * (pB - pA)
        w_d = sd * w_axis

        T = kin.forward(q)
        p, R = T[:3, 3], T[:3, :3]
        e_p = p_d - p
        e_o = 0.5 * sum(np.cross(R[:, j], R_d[:, j]) for j in range(3))
        max_error = max(max_error, float(np.linalg.norm(e_p)))

        u = np.concatenate([v_d + CLIK_GAIN * e_p, w_d + CLIK_GAIN * e_o]) * scale
        J = kin.jacobian(q) * scale[:, None]

        sv = np.linalg.svd(J, compute_uv=False)
        sigma = sv[-1]
        min_sigma = min(min_sigma, float(sigma))
        lam2 = 0.0 if sigma >= SIGMA_THRESHOLD else LAMBDA_MAX ** 2 * (1 - (sigma / SIGMA_THRESHOLD) ** 2)

        qdot = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), u)    # rad/s
        Q[i] = q
        QD[i] = np.degrees(qdot)

        if i < n_steps:
            q = q + np.degrees(qdot) * h

    return tt, Q, QD, max_error, min_sigma


def cartesian_segment(q0, pB, RB, tf, dt, vmax, amax):
    """Straight line from the current pose of q0 to (pB, RB) with the inverse Jacobian."""
    warnings = []

    # With the same path, qdot scales with 1/tf and qddot with 1/tf^2:
    # if the limits are exceeded it is enough to stretch the time
    for _ in range(3):
        tt, Q, QD, max_error, min_sigma = _integrate_jacobian(q0, pB, RB, tf)
        QDD = np.gradient(QD, tt, axis=0)
        factor = max(np.max(np.abs(QD)) / vmax, np.sqrt(np.max(np.abs(QDD)) / amax))
        if factor <= 1.0:
            break
        new_tf = tf * factor * 1.02
        warnings.append(f'tf stretched from {tf:.2f} s to {new_tf:.2f} s to stay under '
                        f'{vmax:.0f} deg/s and {amax:.0f} deg/s2')
        tf = new_tf

    t = _time_axis(tf, dt)
    q = np.column_stack([np.interp(t, tt, Q[:, j]) for j in range(6)])
    qd = np.column_stack([np.interp(t, tt, QD[:, j]) for j in range(6)])
    qdd = np.gradient(qd, t, axis=0)

    final_error = float(np.linalg.norm(kin.forward(q[-1])[:3, 3] - pB))
    if final_error > 2.0 or max_error > 5.0:
        warnings.append(f'line tracking error reached {max_error:.1f} mm '
                        f'(final {final_error:.1f} mm)')
    if min_sigma < SIGMA_THRESHOLD:
        warnings.append('the line passes near a singularity (damping was used)')

    return Trajectory('jacobian', t, q, qd, qdd, _end_effector_positions(q), tf, 0.0, warnings)


# =====================================================================
# PLANNING A MOVE A -> B
# =====================================================================

def solve_endpoints(pA, RA, pB, RB, elbow):
    """Joint angles at A and at B with the requested elbow configuration."""
    qA, RA_used = kin.solve_point(pA, RA, elbow)
    if qA is None:
        raise ValueError(f'Point A is not reachable with elbow {elbow} '
                         f'without exceeding the +-90 degree servo limits.')
    qB, RB_used = kin.solve_point(pB, RB, elbow, q_ref=qA, R_ref=RA_used)
    if qB is None:
        raise ValueError(f'Point B is not reachable with elbow {elbow} '
                         f'without exceeding the +-90 degree servo limits.')
    return qA, RA_used, qB, RB_used


def plan(method, q0, pB, RB, qB, tf, frac, dt, vmax, amax):
    """One segment from q0 to B with the chosen method (qB only for joint-space methods)."""
    if method == 'jacobian':
        traj = cartesian_segment(q0, pB, RB, tf, dt, vmax, amax)
    else:
        traj = joint_segment(method, q0, qB, tf, frac, dt, vmax, amax)

    if not all(kin.within_limits(qi) for qi in traj.q):
        traj.warnings.append('the trajectory exceeds +-90 degrees on some servo')
    return traj


def concatenate(segments):
    """Joins several segments into a single time-continuous trajectory."""
    t, q, qd, qdd, p, warnings = [], [], [], [], [], []
    t0 = 0.0
    for k, s in enumerate(segments):
        cut = 0 if k == 0 else 1                    # do not repeat the junction point
        t.append(s.t[cut:] + t0)
        q.append(s.q[cut:])
        qd.append(s.qd[cut:])
        qdd.append(s.qdd[cut:])
        p.append(s.p[cut:])
        warnings += s.warnings
        t0 += s.tf
    return Trajectory(segments[0].method, np.concatenate(t), np.vstack(q), np.vstack(qd),
                      np.vstack(qdd), np.vstack(p), t0, 0.0, warnings)


# =====================================================================
# COMPARISON CRITERIA
# =====================================================================

def distance_to_line(p, pA, pB):
    """Distance (mm) from each end-effector point to the segment A-B."""
    pA = np.asarray(pA, dtype=float)
    ab = np.asarray(pB, dtype=float) - pA
    length2 = float(ab @ ab)
    if length2 < 1e-12:
        return np.linalg.norm(p - pA, axis=1)
    s = np.clip((p - pA) @ ab / length2, 0, 1)
    return np.linalg.norm(p - (pA + s[:, None] * ab), axis=1)


def metrics(traj, pA, pB):
    pA = np.asarray(pA, dtype=float)
    pB = np.asarray(pB, dtype=float)
    length = np.linalg.norm(pB - pA)
    deviation = distance_to_line(traj.p, pA, pB).max()

    stride = max(1, len(traj.q) // 60)
    sigma = min(kin.min_sigma(qi) for qi in traj.q[::stride])

    return {
        'Duration (s)': traj.tf,
        'Max joint velocity (deg/s)': float(np.max(np.abs(traj.qd))),
        'Max joint acceleration (deg/s2)': float(np.max(np.abs(traj.qdd))),
        'Total joint travel (deg)': float(np.sum(np.abs(np.diff(traj.q, axis=0)))),
        'End-effector travel (mm)': float(np.sum(np.linalg.norm(np.diff(traj.p, axis=0), axis=1))),
        'Straight distance A-B (mm)': float(length),
        'Max deviation from the line (mm)': float(deviation),
        'Final position error (mm)': float(np.linalg.norm(traj.p[-1] - pB)),
        'Minimum sigma (0 = singular)': float(sigma),
        'Within +-90 degrees': 'yes' if all(kin.within_limits(qi) for qi in traj.q) else 'NO',
    }
