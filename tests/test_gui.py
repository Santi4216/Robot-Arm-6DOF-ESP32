"""Headless smoke test of the PySide6 GUI (skipped if PySide6 / pyqtgraph are not installed)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'python'))

try:
    from PySide6 import QtWidgets
    import gui
    HAVE_GUI = True
except Exception:                         # noqa: BLE001 (missing optional dependency)
    HAVE_GUI = False


@unittest.skipUnless(HAVE_GUI, 'PySide6 / pyqtgraph not available')
class GuiSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.tmp = tempfile.TemporaryDirectory()
        gui.POINTS_PATH = Path(cls.tmp.name) / 'saved_points.json'

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.w = gui.RobotGUI()

    def tearDown(self):
        self.w.close()

    def test_urdf_model_is_loaded(self):
        self.assertIsNotNone(self.w.model)

    def test_inputs_use_english_keys(self):
        d = self.w._read_inputs()
        for key in ('pA', 'RA', 'pB', 'RB', 'method', 'elbow', 'tf', 'frac', 'dt', 'vmax', 'amax'):
            self.assertIn(key, d)

    def test_compare_fills_results(self):
        self.w.compare()
        self.app.processEvents()

    def test_simulate_runs_for_every_method(self):
        for method in ('quadratic', 'trapezoidal', 'jacobian'):
            self.w.seg_method.set(method)
            self.w.simulate()
            self.w.stop_simulation()

    def test_simulate_task(self):
        self.w.simulate_task()
        self.w.stop_simulation()

    def test_points_roundtrip(self):
        self.w._set_point('A', (250, -50, 190, 180, -70, 10))
        self.w._write_points()
        data = json.loads(gui.POINTS_PATH.read_text())
        self.assertEqual(data['A']['x'], 250)
        self.assertIn(data['elbow'], ('up', 'down'))
        other = gui.RobotGUI()
        try:
            self.assertEqual(other.fields['Ax'].value(), 250)
        finally:
            other.close()

    def test_corrupt_points_file_does_not_crash(self):
        gui.POINTS_PATH.write_text('{not json')
        w = gui.RobotGUI()
        w.close()
        gui.POINTS_PATH.unlink()

    def test_not_connected_commands_do_not_crash(self):
        self.w.stop()


if __name__ == '__main__':
    unittest.main()
