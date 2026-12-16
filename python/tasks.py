"""
tasks.py - Complete motions used by the GUI

  - plan_ab:        go to A, then A -> B with the chosen method
  - plan_task:      carry an object from A to B (open, grasp, carry, release, home)
  - step_from_segment: one trajectory segment converted to an ESP32 step

'd' is the dictionary with the GUI input data:
  pA, RA, pB, RB, method, elbow, tf, frac, dt, vmax, amax, approach
"""

import numpy as np

import kinematics as kin
import trajectories as trj

GRIPPER_TIME = 1.2          # s the gripper takes to open or close (same as the ESP32)
MIN_TF = 1.0                # s, minimum duration of each task segment


def segment(method, q0, p, R, q_dest, tf, d):
    """One segment towards (p, R) or q_dest. tf = 0 -> the minimum the limits allow."""
    if method == 'jacobian':
        t = trj.plan('jacobian', q0, p, R, q_dest, max(tf, MIN_TF),
                     d['frac'], d['dt'], d['vmax'], d['amax'])
        if tf == 0:                                   # automatic time: stretching is not a warning
            t.warnings = [w for w in t.warnings if not w.startswith('tf stretched')]
        return t

    minimum = trj.joint_segment(method, q0, q_dest, 0.0, d['frac'], d['dt'], d['vmax'], d['amax'])
    moves = np.any(np.asarray(q_dest) != np.asarray(q0))
    tf = max(tf, minimum.tf, MIN_TF if moves else 2 * d['dt'])
    return trj.joint_segment(method, q0, q_dest, tf, d['frac'], d['dt'], d['vmax'], d['amax'])


def pause(q, duration, d):
    return trj.joint_segment('trapezoidal', q, q, duration, d['frac'], d['dt'], d['vmax'], d['amax'])


def plan_ab(d, q_start):
    """Go to A (trapezoidal, not plotted) and the move A -> B with the chosen method."""
    qA, RA, qB, RB = trj.solve_endpoints(d['pA'], d['RA'], d['pB'], d['RB'], d['elbow'])
    go_to_A = segment('trapezoidal', q_start, d['pA'], RA, qA, 0.0, d)
    main = trj.plan(d['method'], qA, d['pB'], RB, qB, d['tf'],
                    d['frac'], d['dt'], d['vmax'], d['amax'])
    return go_to_A, main


def approach_point(p, R, q, requested_h, elbow, step=5.0):
    """Largest distance <= requested_h behind the point that the servos reach: (h, point, angles)."""
    h = float(requested_h)
    while h > 0:
        pa = p - h * R[:, 2]
        qa, _ = kin.solve_point(pa, R, elbow, q_ref=q, R_ref=R)
        if qa is not None:
            return h, pa, qa
        h -= step
    return 0.0, p, q


def plan_task(d, q_start, method, gripper_start):
    """
    Carry an object from A to B. Returns a list of (segment, closure_start, closure_end).
    The approach points sit 'approach' mm behind the gripper, on its own axis,
    so it enters and leaves along the grasp direction. If a servo cannot reach
    that distance, the largest reachable one is used and a warning is reported.
    """
    warnings = []
    points = []
    R_ref, q_ref = None, q_start
    for name, p, R in [('A', d['pA'], d['RA']), ('B', d['pB'], d['RB'])]:
        q, Ru = kin.solve_point(p, R, d['elbow'], q_ref=q_ref, R_ref=R_ref)
        if q is None:
            raise ValueError(f'Point "{name}" is not reachable with elbow {d["elbow"]} '
                             f'within +-90 degrees.')
        h, pa, qa = approach_point(p, Ru, q, d['approach'], d['elbow'])
        if h < d['approach']:
            warnings.append(f'approach of {name} reduced from {d["approach"]:.0f} to {h:.0f} mm '
                            'by the servo limits')
        points.append((pa, Ru, qa, p, q))
        R_ref, q_ref = Ru, q
    (pa1, Ra1, qa1, pA, qA), (pa2, Ra2, qa2, pB, qB) = points
    RA, RB = Ra1, Ra2

    # Going to and from home is always done in joint space: home is a
    # singularity and the Jacobian cannot be inverted there
    joint_method = 'trapezoidal' if method == 'jacobian' else method
    open_gripper = pause(q_start, GRIPPER_TIME, d)
    open_gripper.warnings += warnings
    return [
        (open_gripper, gripper_start, 0),                                      # open
        (segment(joint_method, q_start, pa1, Ra1, qa1, 0, d), 0, 0),           # go to the approach of A
        (segment(method, qa1, pA, RA, qA, 0, d), 0, 0),                        # go down
        (pause(qA, GRIPPER_TIME, d), 0, 100),                                  # grasp
        (segment(method, qA, pa1, Ra1, qa1, 0, d), 100, 100),                  # go up
        (segment(method, qa1, pa2, Ra2, qa2, d['tf'], d), 100, 100),           # carry
        (segment(method, qa2, pB, RB, qB, 0, d), 100, 100),                    # go down
        (pause(qB, GRIPPER_TIME, d), 100, 0),                                  # release
        (segment(method, qB, pa2, Ra2, qa2, 0, d), 0, 0),                      # go up
        (segment(joint_method, qa2, None, None, np.zeros(6), 0, d), 0, 0),     # home
    ]


def gripper_over_time(plan):
    """Gripper closure at each sample of the concatenated task."""
    return np.concatenate([np.linspace(g0, g1, len(s.t))[(0 if k == 0 else 1):]
                           for k, (s, g0, g1) in enumerate(plan)])


def step_from_segment(t):
    """
    One segment -> a step for the ESP32:
      trapezoidal:           ('MOVE', q_target, tf, tc), the ESP32 generates the profile
      quadratic / Jacobian:  ('TRAJ', t, q), the GUI streams the points one by one
    """
    if t.method == 'trapezoidal':
        return ('MOVE', t.q[-1], t.tf, t.tc)
    return ('TRAJ', t.t, t.q)


def out_of_limits(segments):
    """True if any segment asks for an angle the servos cannot reach."""
    return any(not kin.within_limits(q) for t in segments for q in t.q)


def robot_steps(plan):
    """The planned task -> list of steps the ESP32 understands."""
    steps = []
    for t, g0, g1 in plan:
        if g0 != g1:
            steps.append(('GRIP', g1))
        elif np.any(np.abs(t.q[-1] - t.q[0]) > 1e-6):
            steps.append(step_from_segment(t))
    return steps
