"""Tests for kinematics, trajectories, tasks, the URDF model and the serial parser.
Run with:  python -m unittest discover -s tests
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'python'))

import kinematics as kin          # noqa: E402
import tasks                      # noqa: E402
import trajectories as trj        # noqa: E402

A = (280, -60, 200, 180, -75, 0)
B = (280, 60, 200, 180, -75, 0)


def pose(p):
    return np.array(p[:3], float), kin.rpy_to_matrix(*p[3:])


def inputs(**over):
    pA, RA = pose(A)
    pB, RB = pose(B)
    d = dict(pA=pA, RA=RA, pB=pB, RB=RB, method='trapezoidal', elbow='up', tf=3.0,
             frac=0.25, dt=0.02, vmax=60.0, amax=120.0, approach=40.0)
    d.update(over)
    return d


class Kinematics(unittest.TestCase):
    def test_home_pose_is_vertical(self):
        T = kin.forward(np.zeros(6))
        self.assertAlmostEqual(T[0, 3], 0, places=6)
        self.assertAlmostEqual(T[1, 3], 0, places=6)
        self.assertAlmostEqual(T[2, 3], kin.L1 + kin.L2 + kin.LW + kin.LT, places=6)

    def test_forward_inverse_roundtrip(self):
        rng = np.random.default_rng(1)
        for _ in range(40):
            q = rng.uniform(-80, 80, 6)
            q[4] = rng.choice([-1, 1]) * rng.uniform(10, 80)     # away from the wrist singularity
            T = kin.forward(q)
            sols = kin.inverse(T[:3, 3], T[:3, :3], q)
            self.assertEqual(len(sols), 8)
            err = min(np.abs((s['q'] - q + 180) % 360 - 180).max() for s in sols)
            self.assertLess(err, 1e-6)
            for s in sols:                                       # every solution reaches the pose
                Ts = kin.forward(s['q'])
                self.assertLess(np.linalg.norm(Ts[:3, 3] - T[:3, 3]), 1e-6)
                self.assertLess(np.abs(Ts[:3, :3] - T[:3, :3]).max(), 1e-6)

    def test_unreachable_point(self):
        self.assertEqual(kin.inverse([2000, 0, 0], np.eye(3)), [])

    def test_rpy_roundtrip(self):
        for rpy in [(10, 20, 30), (-170, 45, 120), (0, -60, 90)]:
            back = kin.matrix_to_rpy(kin.rpy_to_matrix(*rpy))
            self.assertTrue(np.allclose(kin.rpy_to_matrix(*back), kin.rpy_to_matrix(*rpy)))

    def test_axis_angle_roundtrip(self):
        R = kin.rpy_to_matrix(20, 30, 40)
        k, a = kin.axis_angle(R)
        self.assertTrue(np.allclose(kin.rotation_about_axis(k, a), R))

    def test_jacobian_matches_finite_differences(self):
        q = np.array([10, -20, 30, 15, -40, 25.])
        J = kin.jacobian(q)
        h = 1e-5
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = h
            dp = (kin.forward(q + dq)[:3, 3] - kin.forward(q - dq)[:3, 3]) / (2 * np.radians(h))
            self.assertTrue(np.allclose(J[:3, i], dp, atol=1e-3))

    def test_limits(self):
        self.assertTrue(kin.within_limits(np.zeros(6)))
        self.assertFalse(kin.within_limits([0, 0, 0, 0, 0, 120]))

    def test_servo_conversion_is_involution(self):
        q = np.array([1, 2, 3, 4, 5, 6.])
        self.assertTrue(np.allclose(kin.from_servo(kin.to_servo(q)), q))
        self.assertEqual(kin.gripper_to_servo(0), -90)
        self.assertEqual(kin.gripper_to_servo(100), 0)

    def test_urdf_vector_has_eight_values(self):
        self.assertEqual(kin.to_urdf(np.zeros(6), 0).shape, (8,))

    def test_solve_point_respects_elbow(self):
        p, R = pose(A)
        for elbow in ('up', 'down'):
            q, _ = kin.solve_point(p, R, elbow)
            if q is not None:
                self.assertTrue(kin.within_limits(q))


class Profiles(unittest.TestCase):
    def test_trapezoid_endpoints_and_limits(self):
        q0, qf = np.zeros(6), np.array([40, -30, 20, 10, 0, 50.])
        tr = trj.joint_segment('trapezoidal', q0, qf, 4.0, 0.25, 0.02, 60, 120)
        self.assertTrue(np.allclose(tr.q[0], q0) and np.allclose(tr.q[-1], qf))
        self.assertLessEqual(np.abs(tr.qd).max(), 60 + 1e-6)
        self.assertLessEqual(np.abs(tr.qdd).max(), 120 + 1e-6)
        self.assertTrue(np.allclose(tr.qd[0], 0) and np.allclose(tr.qd[-1], 0))

    def test_quadratic_zero_end_velocity(self):
        tr = trj.joint_segment('quadratic', np.zeros(6), np.full(6, 30.), 3.0, 0.25, 0.02, 60, 120)
        self.assertTrue(np.allclose(tr.qd[0], 0, atol=1e-9) and np.allclose(tr.qd[-1], 0, atol=1e-9))
        self.assertTrue(np.allclose(tr.q[-1], 30))

    def test_short_time_is_stretched_with_warning(self):
        tr = trj.joint_segment('trapezoidal', np.zeros(6), np.full(6, 80.), 0.2, 0.25, 0.02, 60, 120)
        self.assertGreater(tr.tf, 0.2)
        self.assertTrue(tr.warnings)
        self.assertLessEqual(np.abs(tr.qd).max(), 60 + 1e-6)

    def test_jacobian_segment_follows_line(self):
        d = inputs()
        qA, RA, qB, RB = trj.solve_endpoints(d['pA'], d['RA'], d['pB'], d['RB'], 'up')
        tr = trj.plan('jacobian', qA, d['pB'], RB, qB, 4.0, 0.25, 0.02, 60, 120)
        self.assertLess(np.linalg.norm(tr.p[-1] - d['pB']), 2.0)
        self.assertLess(trj.distance_to_line(tr.p, d['pA'], d['pB']).max(), 5.0)

    def test_unreachable_endpoint_raises(self):
        d = inputs(pB=np.array([2000.0, 0, 0]))
        with self.assertRaises(ValueError):
            trj.solve_endpoints(d['pA'], d['RA'], d['pB'], d['RB'], 'up')

    def test_concatenate_is_continuous(self):
        s1 = trj.joint_segment('trapezoidal', np.zeros(6), np.full(6, 10.), 2, 0.25, 0.02, 60, 120)
        s2 = trj.joint_segment('trapezoidal', np.full(6, 10.), np.zeros(6), 2, 0.25, 0.02, 60, 120)
        c = trj.concatenate([s1, s2])
        self.assertAlmostEqual(c.tf, s1.tf + s2.tf)
        self.assertTrue(np.all(np.diff(c.t) > 0))

    def test_metrics_keys(self):
        d = inputs()
        _, main = tasks.plan_ab(d, np.zeros(6))
        m = trj.metrics(main, d['pA'], d['pB'])
        self.assertIn('Duration (s)', m)
        self.assertEqual(m['Within +-90 degrees'], 'yes')


class Tasks(unittest.TestCase):
    def test_plan_ab(self):
        go, main = tasks.plan_ab(inputs(), np.zeros(6))
        self.assertTrue(np.allclose(go.q[0], 0))
        self.assertTrue(np.allclose(go.q[-1], main.q[0], atol=1e-6))

    def test_pick_and_place_sequence(self):
        for method in ('trapezoidal', 'quadratic', 'jacobian'):
            plan = tasks.plan_task(inputs(method=method), np.zeros(6), method, 0)
            self.assertEqual(len(plan), 10)
            self.assertFalse(tasks.out_of_limits([s for s, _, _ in plan]))
            self.assertTrue(np.allclose(plan[-1][0].q[-1], 0, atol=1e-6))
            g = tasks.gripper_over_time(plan)
            self.assertEqual(g.min(), 0)
            self.assertEqual(g.max(), 100)
            steps = tasks.robot_steps(plan)
            self.assertEqual([s[0] for s in steps].count('GRIP'), 2)

    def test_step_kinds(self):
        s = trj.joint_segment('trapezoidal', np.zeros(6), np.full(6, 10.), 2, 0.25, 0.02, 60, 120)
        self.assertEqual(tasks.step_from_segment(s)[0], 'MOVE')
        s = trj.joint_segment('quadratic', np.zeros(6), np.full(6, 10.), 2, 0.25, 0.02, 60, 120)
        self.assertEqual(tasks.step_from_segment(s)[0], 'TRAJ')


class UrdfModel(unittest.TestCase):
    def test_model_loads_and_shoulder_height(self):
        from urdf_model import URDFModel
        m = URDFModel(ROOT / 'model' / 'urdf' / 'robot_arm.urdf')
        self.assertEqual(len(m.meshes), 9)
        T = m.transforms(np.zeros(6), 100.0)
        self.assertAlmostEqual(T['L2'][2, 3], kin.L1, places=6)
        for mesh in m.meshes.values():
            self.assertEqual(mesh.shape[1:], (3, 3))


class SerialParser(unittest.TestCase):
    def setUp(self):
        import comm
        self.e = comm.ESP32()

    def test_status_line(self):
        self.e._process('R:120,' + ','.join(['1.0'] * 6) + ',' + ','.join(['2.0'] * 6))
        kind, _, t, c, m = self.e.queue.get_nowait()
        self.assertEqual((kind, t, c[0], m[5]), ('R', 120.0, 1.0, 2.0))
        self.assertTrue(self.e.moving)

    def test_idle_status(self):
        self.e._process('R:-1,' + ','.join(['0'] * 12))
        self.assertFalse(self.e.moving)

    def test_bad_status_is_ignored(self):
        self.e._process('R:1,2,3')
        self.e._process('R:a,b')
        self.assertTrue(self.e.queue.empty())

    def test_events(self):
        for line, ev in [('DONE:ARM', self.e.arm_done), ('DONE:GRIP', self.e.gripper_done),
                         ('READY', self.e.ready)]:
            self.e._process(line)
            self.assertTrue(ev.is_set())
        self.assertEqual(self.e.queue.get_nowait(), ('text', 'DONE:ARM'))

    def test_send_requires_connection(self):
        with self.assertRaises(ConnectionError):
            self.e.send('STOP')


if __name__ == '__main__':
    unittest.main()
