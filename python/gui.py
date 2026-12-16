"""
gui.py - Robot arm GUI: trajectory generation and execution

6-DOF robot with gripper. Run with:

    python gui.py

Requirements (once):

    pip install -r requirements.txt

What it does:
  - Computes A -> B trajectories with three methods:
        quadratic velocity profile    (joint space)
        trapezoidal velocity profile  (joint space)
        inverse Jacobian              (workspace, straight line)
  - Lets you choose elbow up or elbow down.
  - Animates the CAD model of the robot (URDF) and, if enabled, Gazebo.
  - When finished, shows the position and velocity of each joint vs time
    and the 3D path of the end effector.
  - Compares the three methods with the same input data.
  - Runs any of the three methods on the real robot: A -> B and the
    task of carrying an object from A to B.
  - Moves the real robot joint by joint and saves that posture
    as point A or B.
"""

import html
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.opengl import shaders
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

import kinematics as kin
import tasks
import trajectories as trj
from comm import ESP32, GazeboClient
from urdf_model import URDFModel

URDF_PATH = Path(__file__).resolve().parent.parent / 'model' / 'urdf' / 'robot_arm.urdf'
POINTS_PATH = Path(__file__).resolve().parent / 'saved_points.json'
EXAMPLE_POINTS = {'A': (280, -60, 200, 180, -75, 0), 'B': (280, 60, 200, 180, -75, 0)}
POINT_KEYS = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')
MANUAL_SPEED = 20.0          # deg/s when moving the robot with the sliders
MANUAL_JOINTS = 6            # J1 to J6


# =====================================================================
# STYLE
# =====================================================================

C = {
    'bg': '#05080F', 'panel': '#0A0F1A', 'card': '#0F1522', 'field': '#16202E',
    'border': '#1E3050', 'text': '#D6E4FF', 'soft': '#6B8FBF', 'dim': '#3A5070',
    'accent': '#1E90FF', 'accent2': '#4DAAFF', 'danger': '#E5484D', 'ok': '#00D68F',
    'warn': '#F5A524', 'view3d': '#060A12',
}
METHOD_COLOR = {'quadratic': '#B39DFF', 'trapezoidal': '#1E90FF', 'jacobian': '#00D4CC'}
METHOD_NAME = {'quadratic': 'Quadratic', 'trapezoidal': 'Trapezoidal', 'jacobian': 'Jacobian'}
JOINT_COLOR = ['#1E90FF', '#00D4CC', '#B39DFF', '#FFB347', '#FF6EB4', '#00D68F']

STYLE = f"""
* {{ font-family: 'Segoe UI'; font-size: 10pt; color: {C['text']}; }}
QMainWindow, #root {{ background: {C['bg']}; }}
#sideBar {{ background: {C['panel']}; border-right: 1px solid {C['border']}; }}
#sideContent {{ background: {C['panel']}; }}
QLabel {{ background: transparent; }}
#title {{ font-size: 15pt; font-weight: 700; }}
#subtitle {{ color: {C['soft']}; font-size: 9pt; }}
#card {{ background: {C['card']}; border: 1px solid {C['border']}; border-radius: 12px; }}
#cardTitle {{ color: {C['soft']}; font-size: 8pt; font-weight: 700; }}
#label {{ color: {C['soft']}; }}
#note {{ color: {C['dim']}; font-size: 8.5pt; }}
#badge {{ background: {C['accent']}; color: white; border-radius: 11px; font-weight: 700; }}
#badgeB {{ background: #2DD4BF; color: #04211D; border-radius: 11px; font-weight: 700; }}

QDoubleSpinBox, QSpinBox, QLineEdit, QComboBox {{
    background: {C['field']}; border: 1px solid {C['border']}; border-radius: 7px;
    padding: 5px 8px; selection-background-color: {C['accent']}; }}
QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus, QComboBox:focus {{ border: 1px solid {C['accent']}; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border; width: 0px;
    border: none; image: none; }}
QComboBox::drop-down {{ border: none; width: 20px; }}
QComboBox QAbstractItemView {{ background: {C['card']}; border: 1px solid {C['border']};
    selection-background-color: {C['accent']}; outline: none; }}

QPushButton {{ background: {C['field']}; border: 1px solid {C['border']}; border-radius: 8px;
    padding: 8px 12px; font-weight: 600; }}
QPushButton:hover {{ border-color: {C['accent']}; }}
QPushButton:pressed {{ background: {C['border']}; }}
QPushButton:disabled {{ color: {C['dim']}; border-color: {C['field']}; }}
QPushButton#primary {{ background: {C['accent']}; border: none; color: white; padding: 10px; font-size: 10.5pt; }}
QPushButton#primary:hover {{ background: {C['accent2']}; }}
QPushButton#primary:disabled {{ background: {C['field']}; color: {C['dim']}; }}
QPushButton#danger {{ background: {C['danger']}; border: none; color: white; padding: 10px; font-size: 10.5pt; }}
QPushButton#danger:hover {{ background: #F0676B; }}
QPushButton#ghost {{ background: transparent; }}
QPushButton#icon {{ padding: 6px 9px; }}
#segment {{ background: {C['field']}; border: 1px solid {C['border']}; border-radius: 9px; }}
QPushButton#seg {{ background: transparent; border: none; border-radius: 7px; padding: 6px 4px; color: {C['soft']}; }}
QPushButton#seg:hover {{ color: {C['text']}; }}
QPushButton#seg:checked {{ background: {C['accent']}; color: white; }}
QPushButton#view {{ background: transparent; border: 1px solid {C['border']}; padding: 4px 10px; font-weight: 500; color: {C['soft']}; }}
QPushButton#view:hover {{ color: {C['text']}; border-color: {C['accent']}; }}

QTabWidget::pane {{ border: none; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {C['soft']}; padding: 10px 18px; border: none;
    border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:selected {{ color: {C['text']}; border-bottom: 2px solid {C['accent']}; }}
QTabBar::tab:hover {{ color: {C['text']}; }}

QPlainTextEdit {{ background: #080A0E; border: 1px solid {C['border']}; border-radius: 10px;
    font-family: 'Cascadia Mono', 'Consolas'; font-size: 9pt; color: #AEB7C6; padding: 6px; }}
QTableWidget {{ background: {C['card']}; border: 1px solid {C['border']}; border-radius: 10px;
    gridline-color: {C['border']}; alternate-background-color: #1A202A; }}
QHeaderView::section {{ background: {C['field']}; color: {C['soft']}; border: none;
    border-bottom: 1px solid {C['border']}; padding: 8px; font-weight: 700; }}
QTableCornerButton::section {{ background: {C['field']}; border: none; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {C['border']}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QProgressBar {{ background: {C['field']}; border: none; border-radius: 2px; max-height: 4px; }}
QProgressBar::chunk {{ background: {C['accent']}; border-radius: 2px; }}

#pill {{ border-radius: 10px; padding: 3px 10px; font-size: 8.5pt; font-weight: 700; }}
#pill[state="ok"] {{ background: rgba(61,214,140,0.14); color: {C['ok']}; }}
#pill[state="off"] {{ background: {C['field']}; color: {C['soft']}; }}
#pill[state="warn"] {{ background: rgba(245,165,36,0.14); color: {C['warn']}; }}
#pill[state="active"] {{ background: rgba(76,141,255,0.16); color: {C['accent2']}; }}
#chip {{ background: {C['card']}; border: 1px solid {C['border']}; border-radius: 10px; }}
#chipName {{ color: {C['soft']}; font-size: 8.5pt; font-weight: 700; }}
#chipValue {{ font-size: 12.5pt; font-weight: 700; }}
#viewBar {{ background: {C['card']}; border: 1px solid {C['border']}; border-radius: 10px; }}
#clock {{ color: {C['soft']}; font-family: 'Cascadia Mono', 'Consolas'; }}
QToolTip {{ background: {C['card']}; color: {C['text']}; border: 1px solid {C['border']}; padding: 6px; }}
QMessageBox {{ background: {C['card']}; }}
"""


# Studio lighting for the CAD: key light and fill light from the camera side,
# specular highlight and lit edge. It lights both faces of every triangle, so
# the inverted normals of the STL do not render black.
STUDIO_SHADER = shaders.ShaderProgram('studio', [
    shaders.VertexShader("""
        uniform mat4 u_mvp;
        uniform mat3 u_normal;
        attribute vec4 a_position;
        attribute vec3 a_normal;
        attribute vec4 a_color;
        varying vec4 v_color;
        varying vec3 v_normal;
        void main() {
            v_normal = normalize(u_normal * a_normal);
            v_color = a_color;
            gl_Position = u_mvp * a_position;
        }
    """),
    shaders.FragmentShader("""
        #ifdef GL_ES
        precision mediump float;
        #endif
        varying vec4 v_color;
        varying vec3 v_normal;
        void main() {
            vec3 n = normalize(v_normal);
            float key = abs(dot(n, normalize(vec3(0.35, 0.55, 1.0))));
            float fill = abs(dot(n, normalize(vec3(-0.7, -0.3, 0.6))));
            float edge = pow(1.0 - abs(n.z), 3.0);
            float shine = pow(key, 28.0);
            vec3 rgb = v_color.rgb * (0.28 + 0.62 * key + 0.22 * fill) + 0.10 * edge + 0.22 * shine;
            gl_FragColor = vec4(min(rgb, vec3(1.0)), v_color.a);
        }
    """),
])


def dark_palette():
    p = QtGui.QPalette()
    for role, color in [(QtGui.QPalette.Window, C['card']), (QtGui.QPalette.WindowText, C['text']),
                        (QtGui.QPalette.Base, C['field']), (QtGui.QPalette.AlternateBase, C['card']),
                        (QtGui.QPalette.Text, C['text']), (QtGui.QPalette.Button, C['field']),
                        (QtGui.QPalette.ButtonText, C['text']), (QtGui.QPalette.Highlight, C['accent']),
                        (QtGui.QPalette.HighlightedText, '#FFFFFF'), (QtGui.QPalette.ToolTipBase, C['card']),
                        (QtGui.QPalette.ToolTipText, C['text'])]:
        p.setColor(role, QtGui.QColor(color))
    return p


# =====================================================================
# CONTROLS
# =====================================================================

class Field(QtWidgets.QDoubleSpinBox):
    """Numeric field without arrows. The mouse wheel only acts when it has focus."""

    def __init__(self, value, minimum, maximum, decimals=1, step=1.0, prefix='', suffix=''):
        super().__init__()
        self.setRange(minimum, maximum)
        self.setDecimals(decimals)
        self.setSingleStep(step)
        self.setValue(value)
        self.setPrefix(prefix)
        self.setSuffix(suffix)
        # The arrows are hidden with the style sheet (width 0): with NoButtons,
        # Qt leaves the inner text 1 px wide and the value is not visible
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.setMinimumWidth(60)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class Switch(QtWidgets.QAbstractButton):
    """Pill-style switch."""

    def __init__(self, text):
        super().__init__()
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self._text = text
        self.toggled.connect(self.update)

    def sizeHint(self):
        return QtCore.QSize(48 + self.fontMetrics().horizontalAdvance(self._text), 26)

    def paintEvent(self, _):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(C['accent'] if self.isChecked() else C['border']))
        p.drawRoundedRect(QtCore.QRectF(0, 4, 38, 20), 10, 10)
        p.setBrush(QtGui.QColor('#FFFFFF'))
        p.drawEllipse(QtCore.QRectF(20 if self.isChecked() else 2, 6, 16, 16))
        p.setPen(QtGui.QColor(C['text']))
        p.drawText(QtCore.QRectF(48, 0, self.width() - 48, self.height()),
                   Qt.AlignVCenter | Qt.AlignLeft, self._text)


class Segmented(QtWidgets.QFrame):
    """Group of mutually exclusive buttons styled as a segmented control."""

    def __init__(self, options, initial):
        super().__init__()
        self.setObjectName('segment')
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(3)
        self._group = QtWidgets.QButtonGroup(self)
        self.buttons = {}
        for key, text in options:
            b = QtWidgets.QPushButton(text)
            b.setObjectName('seg')
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setChecked(key == initial)
            self._group.addButton(b)
            row.addWidget(b)
            self.buttons[key] = b

    def value(self):
        return next(k for k, b in self.buttons.items() if b.isChecked())

    def set(self, key):
        self.buttons[key].setChecked(True)


def pill(text, state='off'):
    lbl = QtWidgets.QLabel(text)
    lbl.setObjectName('pill')
    lbl.setProperty('state', state)
    return lbl


def change_pill(lbl, text, state):
    lbl.setText(text)
    lbl.setProperty('state', state)
    lbl.style().unpolish(lbl)
    lbl.style().polish(lbl)


def card(title):
    frame = QtWidgets.QFrame()
    frame.setObjectName('card')
    layout = QtWidgets.QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 14)
    layout.setSpacing(10)
    t = QtWidgets.QLabel(title.upper())
    t.setObjectName('cardTitle')
    layout.addWidget(t)
    return frame, layout


def label(text, name='label'):
    lbl = QtWidgets.QLabel(text)
    lbl.setObjectName(name)
    return lbl


def button(text, name=None, action=None, tooltip=None):
    b = QtWidgets.QPushButton(text)
    if name:
        b.setObjectName(name)
    if action:
        b.clicked.connect(action)
    if tooltip:
        b.setToolTip(tooltip)
    b.setCursor(Qt.PointingHandCursor)
    return b


# =====================================================================
# MAIN WINDOW
# =====================================================================

class RobotGUI(QtWidgets.QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle('6-DOF Robot Arm - trajectory generation and execution')
        screen = QtWidgets.QApplication.primaryScreen().availableGeometry()
        w = min(1260, screen.width() - 60)
        h = min(780, screen.height() - 80)
        self.resize(w, h)
        center = screen.center()
        self.move(center.x() - w // 2, center.y() - h // 2)

        self.esp = ESP32()
        self.gazebo = GazeboClient()

        self.q_sim = np.zeros(6)             # posture of the simulated robot (DH, degrees)
        self.gripper_sim = 100.0             # closure of the simulated gripper (%)
        self.gripper_real = 100.0            # the ESP32 starts with the gripper closed
        self.q_real = np.zeros(6)
        self.animation = None
        self.robot_thread = None
        self.stop_robot = threading.Event()
        self.real_log = []
        self.t0_real = 0.0
        self.t_log = 0.0
        self.t_esp_prev = -1.0

        try:
            self.model = URDFModel(URDF_PATH)
        except (OSError, ValueError, KeyError) as e:
            self.model = None
            self._model_error = str(e)

        root = QtWidgets.QWidget()
        root.setObjectName('root')
        self.setCentralWidget(root)
        layout = QtWidgets.QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._side_bar())
        layout.addWidget(self._main_area(), 1)

        self.anim_timer = QtCore.QTimer(self)
        self.anim_timer.setInterval(30)
        self.anim_timer.timeout.connect(self._animation_step)
        self.esp_timer = QtCore.QTimer(self)
        self.esp_timer.setInterval(50)
        self.esp_timer.timeout.connect(self._poll_esp32)
        self.esp_timer.start()
        self.manual_timer = QtCore.QTimer(self)
        self.manual_timer.setInterval(50)
        self.manual_timer.timeout.connect(self._manual_step)
        self._load_points()

        self._draw_robot(self.q_sim, self.gripper_sim)
        self.log('Interface ready. Choose A, B, the method and the configuration, then press Simulate.')
        if self.model is None:
            self.log(f'Could not load the URDF ({self._model_error}). Showing the DH model only.', 'warn')

    # -----------------------------------------------------------------
    # Side bar: input data and actions
    # -----------------------------------------------------------------

    def _side_bar(self):
        container = QtWidgets.QFrame()
        container.setObjectName('sideBar')
        container.setFixedWidth(370)
        outer = QtWidgets.QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        content = QtWidgets.QWidget()
        content.setObjectName('sideContent')
        scroll.setWidget(content)
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(18, 18, 14, 18)
        layout.setSpacing(12)

        layout.addWidget(label('6-DOF Robot Arm', 'title'))
        layout.addWidget(label('Trajectory generation and execution', 'subtitle'))
        layout.addSpacing(4)

        # --- Points A and B
        frame, c = card('Points')
        self.fields = {}
        for pt, badge, (x, y, z, r, p, w) in [('A', 'badge', (280, -60, 200, 180, -75, 0)),
                                              ('B', 'badgeB', (280, 60, 200, 180, -75, 0))]:
            grid = QtWidgets.QGridLayout()
            grid.setHorizontalSpacing(6)
            grid.setVerticalSpacing(6)
            bdg = label(pt, badge)
            bdg.setFixedSize(22, 22)
            bdg.setAlignment(Qt.AlignCenter)
            grid.addWidget(bdg, 0, 0, 2, 1, Qt.AlignTop)
            for col, (key, val, pre, suf, lim) in enumerate([('x', x, 'X ', ' mm', 400), ('y', y, 'Y ', ' mm', 400),
                                                             ('z', z, 'Z ', ' mm', 500)], start=1):
                self.fields[pt + key] = Field(val, -lim, lim, 1, 5, pre, suf)
                grid.addWidget(self.fields[pt + key], 0, col)
            for col, (key, val, pre) in enumerate([('roll', r, 'R '), ('pitch', p, 'P '), ('yaw', w, 'Y ')],
                                                  start=1):
                self.fields[pt + key] = Field(val, -180, 180, 1, 5, pre, '°')
                grid.addWidget(self.fields[pt + key], 1, col)
            c.addLayout(grid)
        c.addWidget(label('Gripper orientation: R = Rz(yaw) Ry(pitch) Rx(roll)', 'note'))
        layout.addWidget(frame)

        # --- Trajectory
        frame, c = card('Trajectory')
        c.addWidget(label('Method'))
        self.seg_method = Segmented([('quadratic', 'Quadratic'), ('trapezoidal', 'Trapezoidal'),
                                     ('jacobian', 'Jacobian')], 'trapezoidal')
        c.addWidget(self.seg_method)
        c.addWidget(label('Configuration'))
        self.seg_elbow = Segmented([('up', 'Elbow up'), ('down', 'Elbow down')], 'up')
        c.addWidget(self.seg_elbow)


        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        self.fields['tf'] = Field(4.0, 0.1, 60, 2, 0.5, '', ' s')
        self.fields['frac'] = Field(0.25, 0.05, 0.5, 2, 0.05)
        self.fields['dt'] = Field(0.02, 0.005, 0.1, 3, 0.005, '', ' s')
        self.fields['vmax'] = Field(40, 1, trj.SAFE_MAX_VEL, 0, 5, '', ' °/s')
        self.fields['amax'] = Field(80, 1, trj.SAFE_MAX_ACC, 0, 10, '', ' °/s²')
        for row, (txt, key) in enumerate([('Total time tf', 'tf'), ('tc / tf (trapezoidal)', 'frac'),
                                          ('Sampling step', 'dt'), ('Maximum velocity', 'vmax'),
                                          ('Maximum acceleration', 'amax')]):
            grid.addWidget(label(txt), row, 0)
            grid.addWidget(self.fields[key], row, 1)
        c.addLayout(grid)
        c.addWidget(label(f'Safety limits: {trj.SAFE_MAX_VEL:.0f} °/s and '
                          f'{trj.SAFE_MAX_ACC:.0f} °/s² (cannot be exceeded)', 'note'))
        layout.addWidget(frame)

        # --- Simulation actions
        self.btn_simulate = button('Simulate A → B', 'primary', self.simulate)
        layout.addWidget(self.btn_simulate)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(button('Simulate task', action=self.simulate_task))
        row.addWidget(button('Compare methods', action=self.compare))
        row.addWidget(button('Stop', 'ghost', self.stop_simulation))
        layout.addLayout(row)

        # --- Gazebo
        frame, c = card('Gazebo')
        row = QtWidgets.QHBoxLayout()
        self.sw_gazebo = Switch('Send the simulation to Gazebo')
        self.sw_gazebo.toggled.connect(self._gazebo_toggled)
        row.addWidget(self.sw_gazebo)
        row.addStretch()
        c.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label('IP'))
        self.txt_ip = QtWidgets.QLineEdit('127.0.0.1')
        row.addWidget(self.txt_ip, 1)
        row.addWidget(label('Port'))
        self.udp_port = QtWidgets.QSpinBox()
        self.udp_port.setRange(1024, 65535)
        self.udp_port.setValue(5005)
        row.addWidget(self.udp_port)
        c.addLayout(row)
        layout.addWidget(frame)

        # --- Real robot
        frame, c = card('Real robot')
        row = QtWidgets.QHBoxLayout()
        self.combo_com = QtWidgets.QComboBox()
        row.addWidget(self.combo_com, 1)
        row.addWidget(button('↻', 'icon', self._scan_ports, 'Scan ports'))
        self.btn_connect = button('Connect', action=self.connect_esp)
        row.addWidget(self.btn_connect)
        c.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(label('Approach'))
        self.fields['approach'] = Field(50, 0, 150, 0, 5, '', ' mm')
        row.addWidget(self.fields['approach'])
        c.addLayout(row)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)
        self.robot_buttons = [
            button('Run A → B', 'primary', self.run_ab),
            button('Full task', action=self.run_task,
                   tooltip='Open, grasp at A, carry to B, release and return home'),
            button('Open gripper', action=lambda: self._run_steps([('GRIP', 0)], 'Open gripper')),
            button('Close gripper', action=lambda: self._run_steps([('GRIP', 100)], 'Close gripper')),
            button('Home', action=self.go_home),
        ]
        for i, b in enumerate(self.robot_buttons):
            grid.addWidget(b, i // 2, i % 2)
        c.addLayout(grid)

        # Cycle the gripper on arrival at B
        cycles_row = QtWidgets.QHBoxLayout()
        cycles_row.setSpacing(8)
        self.sw_cycle = Switch('Cycle gripper on arrival')
        self.spin_cycles = QtWidgets.QSpinBox()
        self.spin_cycles.setRange(1, 9)
        self.spin_cycles.setValue(2)
        self.spin_cycles.setFixedWidth(52)
        self.spin_cycles.setToolTip('Times the gripper opens and closes on arrival at B')
        self.spin_cycles.setEnabled(False)
        self.sw_cycle.toggled.connect(lambda v: self.spin_cycles.setEnabled(v))
        cycles_row.addWidget(self.sw_cycle)
        cycles_row.addStretch()
        cycles_row.addWidget(label('×'))
        cycles_row.addWidget(self.spin_cycles)
        c.addLayout(cycles_row)

        c.addWidget(label('Runs the method chosen under Trajectory.', 'note'))
        layout.addWidget(frame)

        # --- Move the robot and save points
        frame, c = card('Move and save points')
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        self.sliders = []
        self.slider_labels = []
        for j in range(MANUAL_JOINTS):
            slider = QtWidgets.QSlider(Qt.Horizontal)
            slider.setRange(-90, 90)
            slider.setValue(0)
            slider.valueChanged.connect(self._slider_moved)
            value = label('0°')
            value.setMinimumWidth(36)
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            grid.addWidget(label(f'J{j + 1}'), j, 0)
            grid.addWidget(slider, j, 1)
            grid.addWidget(value, j, 2)
            self.sliders.append(slider)
            self.slider_labels.append(value)
        c.addLayout(grid)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)
        self.manual_buttons = [button('Save as A', action=lambda: self._save_point('A')),
                               button('Save as B', action=lambda: self._save_point('B'))]
        grid.addWidget(self.manual_buttons[0], 0, 0)
        grid.addWidget(self.manual_buttons[1], 0, 1)
        grid.addWidget(button('Example points', 'ghost', self._load_example_points), 1, 0, 1, 2)
        c.addLayout(grid)
        c.addWidget(label('Bring the gripper to the object with the sliders and save. '
                          'The points are kept when the interface is closed.', 'note'))
        c.itemAt(c.count() - 1).widget().setWordWrap(True)
        layout.addWidget(frame)
        self.q_manual = np.zeros(6)
        self._enable_robot(False)
        self._scan_ports()
        layout.addStretch()

        # STOP stays fixed at the bottom, outside the scrolling area: always visible
        footer = QtWidgets.QFrame()
        footer.setObjectName('sideContent')
        fl = QtWidgets.QVBoxLayout(footer)
        fl.setContentsMargins(18, 10, 14, 14)
        fl.addWidget(button('STOP ROBOT', 'danger', self.stop, 'Stops the robot where it is, without releasing it'))
        outer.addWidget(footer)
        return container

    # -----------------------------------------------------------------
    # Main area: status, tabs and log
    # -----------------------------------------------------------------

    def _main_area(self):
        area = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(area)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)

        bar = QtWidgets.QHBoxLayout()
        self.lbl_status = label('Ready', 'title')
        self.lbl_status.setStyleSheet('font-size: 13pt;')
        bar.addWidget(self.lbl_status)
        bar.addStretch()
        self.pill_esp = pill('ESP32 disconnected')
        self.pill_gazebo = pill('Gazebo off')
        self.pill_model = pill('URDF model' if self.model else 'DH model only',
                               'ok' if self.model else 'warn')
        for p in (self.pill_model, self.pill_gazebo, self.pill_esp):
            bar.addWidget(p)
        layout.addLayout(bar)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._tab_3d(), '3D robot')
        self.tabs.addTab(self._tab_plots(), 'Position and velocity')
        self.tabs.addTab(self._tab_comparison(), 'Comparison')
        self.tabs.addTab(self._tab_real(), 'Real robot')
        layout.addWidget(self.tabs, 1)

        self.txt_log = QtWidgets.QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setFixedHeight(118)
        layout.addWidget(self.txt_log)
        return area

    def _tab_3d(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)

        bar = QtWidgets.QFrame()
        bar.setObjectName('viewBar')
        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(12, 6, 12, 6)
        self.sw_cad = Switch('CAD model')
        self.sw_cad.setChecked(self.model is not None)
        self.sw_cad.setEnabled(self.model is not None)
        self.sw_dh = Switch('DH skeleton')
        self.sw_dh.setChecked(self.model is None)
        self.sw_trace = Switch('Trajectory')
        self.sw_trace.setToolTip('Path of the grasp point according to the DH model')
        self.sw_trace.setChecked(True)
        for sw in (self.sw_cad, self.sw_dh, self.sw_trace):
            sw.toggled.connect(self._update_visibility)
            row.addWidget(sw)
            row.addSpacing(10)
        row.addStretch()
        self.lbl_clock = label('t = 0.00 s', 'clock')
        row.addWidget(self.lbl_clock)
        row.addSpacing(14)
        for txt, (dist, elev, azim) in [('Iso', (980, 22, -55)), ('Front', (950, 6, 0)),
                                        ('Side', (950, 6, -90)), ('Top', (1050, 89, -90))]:
            row.addWidget(button(txt, 'view', lambda _=False, a=(dist, elev, azim): self._set_camera(*a)))
        layout.addWidget(bar)

        self.view3d = gl.GLViewWidget()
        self.view3d.setBackgroundColor(QtGui.QColor(C['view3d']))
        layout.addWidget(self.view3d, 1)
        self._build_scene()

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(4)
        self.chips = []
        for j, name in enumerate(['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'Gripper']):
            chip = QtWidgets.QFrame()
            chip.setObjectName('chip')
            cc = QtWidgets.QVBoxLayout(chip)
            cc.setContentsMargins(8, 6, 8, 8)
            cc.setSpacing(4)
            head = QtWidgets.QHBoxLayout()
            n = label(name, 'chipName')
            if j < 6:
                n.setStyleSheet(f'color: {JOINT_COLOR[j]};')
            head.addWidget(n)
            head.addStretch()
            v = label('0.0°', 'chipValue')
            head.addWidget(v)
            cc.addLayout(head)
            joint_bar = QtWidgets.QProgressBar()
            joint_bar.setTextVisible(False)
            if j < 6:
                joint_bar.setRange(-900, 900)           # tenths of a servo degree, -90 to 90
                joint_bar.setStyleSheet(f'QProgressBar::chunk {{ background: {JOINT_COLOR[j]}; }}')
            else:
                joint_bar.setRange(0, 100)
            cc.addWidget(joint_bar)
            row.addWidget(chip)
            self.chips.append((v, joint_bar))
        layout.addLayout(row)
        return tab

    def _build_scene(self):
        v = self.view3d
        self._set_camera(980, 22, -55)

        floor = gl.GLGridItem()
        floor.setSize(900, 900)
        floor.setSpacing(50, 50)
        floor.setColor((255, 255, 255, 18))
        floor.translate(0, 0, self._floor_height())
        v.addItem(floor)

        axes = gl.GLAxisItem()
        axes.setSize(80, 80, 80)
        v.addItem(axes)

        self.cad_items = {}
        if self.model is not None:
            for name, tri in self.model.meshes.items():
                if name.startswith('Finger'):
                    color = (0.30, 0.55, 1.00, 1.0)
                elif name == 'base_link':
                    color = (0.30, 0.33, 0.39, 1.0)
                else:
                    color = (0.74, 0.77, 0.82, 1.0)
                md = gl.MeshData(vertexes=tri)
                item = gl.GLMeshItem(meshdata=md, smooth=False,
                                     shader='shaded', color=color, glOptions='opaque')
                v.addItem(item)
                self.cad_items[name] = item

        self.item_plan = gl.GLLinePlotItem(color=(1, 1, 1, 0.28), width=1.5, antialias=True)
        self.item_trace = gl.GLLinePlotItem(color=(0.30, 0.55, 1.0, 1.0), width=3.5, antialias=True)
        self.item_points = gl.GLScatterPlotItem(color=(0.96, 0.65, 0.14, 1.0), size=13, pxMode=True)
        self.item_dh = gl.GLLinePlotItem(color=(1.0, 0.80, 0.25, 1.0), width=3, antialias=True)
        self.item_dh_nodes = gl.GLScatterPlotItem(color=(1.0, 0.80, 0.25, 1.0), size=9, pxMode=True)
        self.item_grasp = gl.GLScatterPlotItem(color=(0.24, 0.84, 0.55, 1.0), size=10, pxMode=True)
        for item in (self.item_plan, self.item_trace, self.item_points, self.item_dh, self.item_dh_nodes,
                     self.item_grasp):
            item.setGLOptions('translucent')
            v.addItem(item)
        self._update_visibility()

    def _floor_height(self):
        if self.model is None:
            return 0.0
        T = self.model.transforms(np.zeros(6), 100)['base_link']
        P = self.model.meshes['base_link'].reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
        return float(P[:, 2].min())

    def _set_camera(self, distance, elevation, azimuth):
        self.view3d.setCameraPosition(distance=distance, elevation=elevation, azimuth=azimuth)
        self.view3d.opts['center'] = pg.Vector(80, 0, 190)
        self.view3d.update()

    def _update_visibility(self):
        for item in self.cad_items.values():
            item.setVisible(self.sw_cad.isChecked())
        self.item_dh.setVisible(self.sw_dh.isChecked())
        self.item_dh_nodes.setVisible(self.sw_dh.isChecked())
        self.item_grasp.setVisible(self.sw_dh.isChecked())
        self.item_plan.setVisible(self.sw_trace.isChecked())
        self.item_trace.setVisible(self.sw_trace.isChecked())

    def _qqd_grid(self, left_title='Joint position', right_title='Joint velocity'):
        """6 x 2 plots: position on the left, velocity on the right."""
        canvas = pg.GraphicsLayoutWidget()
        canvas.setMaximumHeight(360)
        canvas.setBackground(C['card'])
        canvas.ci.setContentsMargins(8, 8, 8, 8)
        canvas.ci.setSpacing(4)
        plots = []
        for j in range(6):
            row = []
            for col in range(2):
                g = canvas.addPlot(row=j, col=col)
                g.showGrid(x=True, y=True, alpha=0.12)
                g.getAxis('left').setWidth(52)
                g.setLabel('left', f'q{j + 1} (°)' if col == 0 else f'dq{j + 1} (°/s)',
                           color=JOINT_COLOR[j])
                if j == 0:
                    g.setTitle(left_title if col == 0 else right_title, color=C['text'], size='10pt')
                if j < 5:
                    g.getAxis('bottom').setStyle(showValues=False)
                else:
                    g.setLabel('bottom', 't (s)')
                if j > 0:
                    g.setXLink(plots[0][col])
                row.append(g)
            plots.append(row)
        return canvas, plots

    def _tab_plots(self):
        self.plot_canvas, self.plots = self._qqd_grid()
        self.curves_q, self.curves_qd = [], []
        for j in range(6):
            color = QtGui.QColor(JOINT_COLOR[j])
            fill = QtGui.QColor(color)
            fill.setAlpha(45)
            self.curves_q.append(self.plots[j][0].plot(pen=pg.mkPen(color, width=2.2)))
            self.curves_qd.append(self.plots[j][1].plot(pen=pg.mkPen(color, width=2.2),
                                                        fillLevel=0, brush=fill))
        return self._wrap_widget(self.plot_canvas)

    def _tab_comparison(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)

        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['Criterion'] + [METHOD_NAME[m] for m in trj.METHODS])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        head = self.table.horizontalHeader()
        head.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        head.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for i, m in enumerate(trj.METHODS, start=1):
            head.setSectionResizeMode(i, QtWidgets.QHeaderView.Fixed)
            self.table.setColumnWidth(i, 170)
        self.table.setFixedHeight(40 + 10 * 30 + 6)
        layout.addWidget(self.table)

        # Shared legend of the two plots
        layout.addWidget(label('&nbsp;&nbsp;&nbsp;'.join(
            f'<span style="color:{METHOD_COLOR[m]}">▬</span> {METHOD_NAME[m]}' for m in trj.METHODS)
            + f'&nbsp;&nbsp;&nbsp;<span style="color:{C["danger"]}">- -</span> maximum allowed velocity'))

        canvas = pg.GraphicsLayoutWidget()
        canvas.setBackground(C['card'])
        canvas.ci.setContentsMargins(10, 10, 10, 10)
        self.plot_line = canvas.addPlot(row=0, col=0, title='Distance from the grasp point to the line A-B')
        self.plot_line.setLabel('bottom', 't (s)')
        self.plot_line.setLabel('left', 'distance (mm)')
        self.plot_vel = canvas.addPlot(row=0, col=1, title='Largest joint velocity at each instant')
        self.plot_vel.setLabel('bottom', 't (s)')
        self.plot_vel.setLabel('left', 'max |dq| (°/s)')
        for g in (self.plot_line, self.plot_vel):
            g.showGrid(x=True, y=True, alpha=0.12)
        layout.addWidget(self._wrap_widget(canvas), 1)
        return tab

    def _tab_real(self):
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(8)
        text_row = QtWidgets.QHBoxLayout()
        self.lbl_real = label('Run a move on the real robot to see the commanded angle '
                              'against the angle measured by each potentiometer.', 'subtitle')
        text_row.addWidget(self.lbl_real, 1)
        text_row.addWidget(label('▬ commanded (ESP32 profile)&nbsp;&nbsp;&nbsp;'
                                 '<span style="color:#FFFFFF">●</span> measured (potentiometer)'))
        layout.addLayout(text_row)
        canvas, self.real_plots = self._qqd_grid()
        self.real_curves = []
        for j in range(6):
            row = []
            for col in range(2):
                g = self.real_plots[j][col]
                cmd = g.plot(pen=pg.mkPen(JOINT_COLOR[j], width=2.2))
                meas = g.plot(pen=None, symbol='o', symbolSize=4, symbolPen=None,
                              symbolBrush=pg.mkBrush(255, 255, 255, 150))
                row.append((cmd, meas))
            self.real_curves.append(row)
        layout.addWidget(self._wrap_widget(canvas), 1)
        return tab

    @staticmethod
    def _wrap_widget(widget):
        frame = QtWidgets.QFrame()
        frame.setObjectName('card')
        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(widget)
        return frame

    # -----------------------------------------------------------------
    # Utilities
    # -----------------------------------------------------------------

    def log(self, text, kind='info'):
        color = {'info': '#AEB7C6', 'warn': C['warn'], 'error': C['danger'], 'ok': C['ok'],
                 'title': C['accent2']}[kind]
        stamp = time.strftime('%H:%M:%S')
        self.txt_log.appendHtml(f'<span style="color:{C["dim"]}">{stamp}</span>&nbsp;&nbsp;'
                                f'<span style="color:{color}">{html.escape(text)}</span>')

    def status(self, text):
        self.lbl_status.setText(text)

    def _error(self, title, text):
        QtWidgets.QMessageBox.warning(self, title, text)

    def _read_inputs(self):
        d = {}
        for pt in 'AB':
            d['p' + pt] = np.array([self.fields[pt + k].value() for k in 'xyz'])
            d['R' + pt] = kin.rpy_to_matrix(*[self.fields[pt + k].value() for k in ('roll', 'pitch', 'yaw')])
        for k in ('tf', 'frac', 'dt', 'vmax', 'amax', 'approach'):
            d[k] = self.fields[k].value()
        d['method'] = self.seg_method.value()
        d['elbow'] = self.seg_elbow.value()
        return d

    # =================================================================
    # SIMULATION
    # =================================================================

    def simulate(self):
        if self.animation is not None:
            return
        d = self._read_inputs()
        try:
            go_to_A, main = tasks.plan_ab(d, self.q_sim)
        except ValueError as e:
            self._error('Cannot simulate', str(e))
            return
        self.log(f'Simulation {trj.METHODS[d["method"]]}, elbow {d["elbow"]}, tf = {main.tf:.2f} s', 'title')
        for w in main.warnings:
            self.log('Warning: ' + w, 'warn')
        total = trj.concatenate([go_to_A, main])
        self._mark_points([d['pA'], d['pB']], main.p)
        self._animate(total, np.full(len(total.t), self.gripper_sim), go_to_A.tf,
                      lambda: self._plot_simulation(main, d), f'Simulating {METHOD_NAME[d["method"]]}')

    def simulate_task(self):
        if self.animation is not None:
            return
        d = self._read_inputs()
        try:
            plan = tasks.plan_task(d, self.q_sim, d['method'], self.gripper_sim)
        except ValueError as e:
            self._error('Cannot simulate the task', str(e))
            return
        total = trj.concatenate([p[0] for p in plan])
        self.log(f'Task simulated with {trj.METHODS[d["method"]]}, duration {total.tf:.1f} s', 'title')
        for w in total.warnings:
            self.log('Warning: ' + w, 'warn')
        self._mark_points([d['pA'], d['pB']], total.p)
        self._animate(total, tasks.gripper_over_time(plan), 0.0,
                      lambda: self._plot_simulation(total, d, task=True), 'Simulating the task')

    def _animate(self, trajectory, gripper, trace_start, on_finish, text):
        if self.sw_gazebo.isChecked():
            try:
                urdf = np.array([kin.to_urdf(q, g) for q, g in zip(trajectory.q, gripper)])
                self.gazebo.play(trajectory.t, urdf, self.txt_ip.text(), self.udp_port.value())
                change_pill(self.pill_gazebo, 'Gazebo sending', 'active')
            except (OSError, ValueError) as e:
                self.log(f'Could not send to Gazebo: {e}', 'error')

        self.tabs.setCurrentIndex(0)
        self.btn_simulate.setEnabled(False)
        self.status(text)
        self.animation = {'traj': trajectory, 'gripper': gripper, 'start': time.perf_counter(),
                          'trace': trace_start, 'finish': on_finish}
        self.anim_timer.start()

    def _animation_step(self):
        a = self.animation
        if a is None:
            self.anim_timer.stop()
            return
        t = a['traj'].t
        elapsed = time.perf_counter() - a['start']
        i = min(int(np.searchsorted(t, elapsed)), len(t) - 1)
        self.q_sim = a['traj'].q[i]
        self.gripper_sim = float(a['gripper'][i])
        first = int(np.searchsorted(t, a['trace']))
        if i > first:
            self.item_trace.setData(pos=a['traj'].p[first:i + 1])
        self.lbl_clock.setText(f't = {min(elapsed, t[-1]):5.2f} s  /  {t[-1]:.2f} s')
        self._draw_robot(self.q_sim, self.gripper_sim)

        if elapsed >= t[-1]:
            self.anim_timer.stop()
            self.animation = None
            self.btn_simulate.setEnabled(True)
            self.status('Simulation finished')
            self._update_gazebo_pill()
            a['finish']()

    def stop_simulation(self):
        self.gazebo.stop()
        if self.animation is not None:
            self.anim_timer.stop()
            self.animation = None
            self.btn_simulate.setEnabled(True)
            self.status('Simulation stopped')
            self.log('Simulation stopped.', 'warn')
        self._update_gazebo_pill()

    def _gazebo_toggled(self):
        self._update_gazebo_pill()
        if self.sw_gazebo.isChecked():
            self.log(f'Gazebo enabled: sending to {self.txt_ip.text()}:{self.udp_port.value()}. '
                     'A ROS node listening on that UDP port is required.')

    def _update_gazebo_pill(self):
        if self.sw_gazebo.isChecked():
            change_pill(self.pill_gazebo, 'Gazebo active', 'ok')
        else:
            change_pill(self.pill_gazebo, 'Gazebo off', 'off')

    # =================================================================
    # 3D DRAWING
    # =================================================================

    def _draw_robot(self, q, gripper):
        if self.model is not None:
            T = self.model.transforms(q, gripper)
            for name, item in self.cad_items.items():
                item.setTransform(pg.Transform3D(*T[name].flatten()))

        O = np.array([Ti[:3, 3] for Ti in kin.frames(q)])
        self.item_dh.setData(pos=O)
        self.item_dh_nodes.setData(pos=O)
        self.item_grasp.setData(pos=O[-1:])

        for j, (value, bar) in enumerate(self.chips):
            if j < 6:
                value.setText(f'{q[j]:6.1f}°')
                bar.setValue(int(round(kin.SERVO_SIGN[j] * q[j] * 10)))
            else:
                value.setText(f'{gripper:3.0f} %')
                bar.setValue(int(round(gripper)))

    def _mark_points(self, points, path):
        self.item_points.setData(pos=np.array(points))
        self.item_plan.setData(pos=np.asarray(path))
        self.item_trace.setData(pos=np.zeros((0, 3)))

    # =================================================================
    # PLOTS
    # =================================================================

    def _plot_simulation(self, trajectory, d, task=False):
        for j in range(6):
            self.curves_q[j].setData(trajectory.t, trajectory.q[:, j])
            self.curves_qd[j].setData(trajectory.t, trajectory.qd[:, j])
        for row in self.plots:
            for g in row:
                g.enableAutoRange()
        name = 'full task' if task else METHOD_NAME[trajectory.method]
        self.plots[0][0].setTitle(f'Joint position · {name} · elbow {d["elbow"]}',
                                  color=C['text'], size='10pt')
        self.tabs.setCurrentIndex(1)

        text = (f'Max velocity {np.max(np.abs(trajectory.qd)):.1f} °/s, '
                f'max acceleration {np.max(np.abs(trajectory.qdd)):.1f} °/s²')
        if not task:                                  # the task ends at home, not at B
            text += f', final error {np.linalg.norm(trajectory.p[-1] - d["pB"]):.2f} mm'
        self.log(text, 'ok')

    def compare(self):
        d = self._read_inputs()
        try:
            qA, RA, qB, RB = trj.solve_endpoints(d['pA'], d['RA'], d['pB'], d['RB'], d['elbow'])
            res = {m: trj.plan(m, qA, d['pB'], RB, qB, d['tf'], d['frac'], d['dt'],
                               d['vmax'], d['amax']) for m in trj.METHODS}
        except ValueError as e:
            self._error('Cannot compare', str(e))
            return

        metr = {m: trj.metrics(res[m], d['pA'], d['pB']) for m in res}
        criteria = list(metr['quadratic'])
        self.table.setRowCount(len(criteria))
        for row, criterion in enumerate(criteria):
            item = QtWidgets.QTableWidgetItem(criterion)
            item.setForeground(QtGui.QColor(C['soft']))
            self.table.setItem(row, 0, item)
            for col, m in enumerate(trj.METHODS, start=1):
                x = metr[m][criterion]
                item = QtWidgets.QTableWidgetItem(f'{x:.2f}' if isinstance(x, float) else x)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, col, item)
        for col, m in enumerate(trj.METHODS, start=1):
            head = QtWidgets.QTableWidgetItem(METHOD_NAME[m])
            head.setForeground(QtGui.QColor(METHOD_COLOR[m]))
            self.table.setHorizontalHeaderItem(col, head)

        # Both joint-space methods follow the same path: the quadratic one is dashed so both are visible
        for g in (self.plot_line, self.plot_vel):
            g.clear()
        for m, t in res.items():
            line_style = Qt.DashLine if m == 'quadratic' else Qt.SolidLine
            self.plot_line.plot(t.t, trj.distance_to_line(t.p, d['pA'], d['pB']),
                                pen=pg.mkPen(METHOD_COLOR[m], width=2.5, style=line_style))
            self.plot_vel.plot(t.t, np.max(np.abs(t.qd), axis=1),
                               pen=pg.mkPen(METHOD_COLOR[m], width=2.5, style=line_style))
        self.plot_vel.addLine(y=d['vmax'], pen=pg.mkPen(C['danger'], width=1, style=Qt.DashLine))
        self.plot_vel.setYRange(0, d['vmax'] * 1.1)
        self.plot_line.enableAutoRange()
        self.tabs.setCurrentIndex(2)

        self.log(f'Comparison with elbow {d["elbow"]} and requested tf {d["tf"]:.2f} s', 'title')
        for m in res:
            for w in res[m].warnings:
                self.log(f'Warning ({METHOD_NAME[m]}): {w}', 'warn')

    # =================================================================
    # REAL ROBOT
    # =================================================================

    def _enable_robot(self, enabled):
        for b in self.robot_buttons + self.manual_buttons + self.sliders:
            b.setEnabled(enabled)

    def _scan_ports(self):
        current = self.combo_com.currentText()
        self.combo_com.clear()
        ports = ESP32.available_ports()
        self.combo_com.addItems(ports)
        if current in ports:
            self.combo_com.setCurrentText(current)

    def connect_esp(self):
        if self.esp.connected:
            self.esp.disconnect()
            self.btn_connect.setText('Connect')
            change_pill(self.pill_esp, 'ESP32 disconnected', 'off')
            self._enable_robot(False)
            self.log('ESP32 disconnected.')
            return
        port = self.combo_com.currentText()
        if not port:
            self._error('No port', 'Connect the ESP32 over USB and press ↻ to scan for the port.')
            return
        try:
            self.esp.connect(port)
        except Exception as e:                       # noqa: BLE001 (any serial port failure)
            self._error('Could not connect', str(e))
            return
        self.btn_connect.setText('Disconnect')
        change_pill(self.pill_esp, f'ESP32 {port}: starting', 'warn')
        self._enable_robot(True)
        self.log(f'Connected to {port}. The ESP32 restarts and goes slowly to home.')

    def _poll_esp32(self):
        """Processes what arrived from the ESP32 (every 50 ms, in the GUI thread)."""
        try:
            while True:
                msg = self.esp.queue.get_nowait()
                if msg[0] == 'R':
                    _, t_pc, t_esp, c, m = msg
                    self.q_real = kin.from_servo(c)
                    if (t_esp < 0 and self.robot_thread is None and not self.manual_timer.isActive()
                            and not any(b.isSliderDown() for b in self.sliders)):
                        self._sync_sliders()
                    if self.robot_thread is not None:
                        self.real_log.append((self._real_time(t_pc, t_esp), kin.from_servo(c), kin.from_servo(m)))
                        self._draw_robot(self.q_real, self.gripper_real)
                        self.lbl_clock.setText(f't = {t_pc - self.t0_real:5.2f} s  (real robot)')
                elif msg[0] == 'text':
                    kind = 'warn' if msg[1].startswith(('WARN', 'STOPPED')) else \
                        'error' if msg[1].startswith('ERROR') else 'info'
                    self.log('ESP32: ' + msg[1], kind)
                    if msg[1] == 'READY':
                        change_pill(self.pill_esp, f'ESP32 {self.combo_com.currentText()}', 'ok')
                elif msg[0] == 'error':
                    self.log(msg[1], 'error')
                    self.esp.disconnect()
                    self.btn_connect.setText('Connect')
                    change_pill(self.pill_esp, 'ESP32 disconnected', 'off')
                    self._enable_robot(False)
                elif msg[0] == 'real_done':
                    self._robot_finished(msg[1])
        except queue.Empty:
            pass

    # -----------------------------------------------------------------
    # Move the robot with the sliders and save points
    # -----------------------------------------------------------------

    def _sync_sliders(self):
        """Puts the sliders where the robot is, without sending any command."""
        self.manual_timer.stop()
        self.q_manual = np.array(self.q_real, dtype=float)
        for j, slider in enumerate(self.sliders):
            slider.blockSignals(True)
            slider.setValue(int(round(self.q_manual[j])))
            slider.blockSignals(False)
            self.slider_labels[j].setText(f'{slider.value()}°')

    def _slider_moved(self):
        for slider, lbl in zip(self.sliders, self.slider_labels):
            lbl.setText(f'{slider.value()}°')
        if self.esp.connected and self.robot_thread is None:
            self.manual_timer.start()

    def _manual_step(self):
        """Brings the robot towards the sliders at low speed, every 50 ms."""
        if not self.esp.connected or self.robot_thread is not None:
            self.manual_timer.stop()
            return
        target = self.q_manual.copy()
        target[:MANUAL_JOINTS] = [b.value() for b in self.sliders]
        step = MANUAL_SPEED * self.manual_timer.interval() / 1000.0
        self.q_manual += np.clip(target - self.q_manual, -step, step)
        s = kin.to_servo(self.q_manual)
        try:
            self.esp.send('P:' + ','.join(f'{x:.2f}' for x in s))
        except ConnectionError:
            self.manual_timer.stop()
            return
        self._draw_robot(self.q_manual, self.gripper_real)
        if np.all(np.abs(target - self.q_manual) < 1e-6):
            self.manual_timer.stop()

    def _set_point(self, pt, values):
        for key, v in zip(POINT_KEYS, values):
            self.fields[pt + key].setValue(float(v))

    def _save_point(self, pt):
        if self.manual_timer.isActive():
            self._error('Robot moving', 'Wait for the robot to reach the slider position.')
            return
        q = self.q_manual.copy()
        T = kin.forward(q)
        p, R = T[:3, 3], T[:3, :3]
        elbow = 'up' if q[2] >= 0 else 'down'
        self._set_point(pt, [*p, *kin.matrix_to_rpy(R)])
        other = 'B' if pt == 'A' else 'A'
        self.seg_elbow.set(elbow)
        self.log(f'Point {pt} saved: ({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) mm, elbow {elbow}.', 'ok')
        if self._elbow_of(other) not in (None, elbow):
            self.log(f'Warning: point {other} was saved with elbow {self._elbow_of(other)}. '
                     'Save both with the same configuration.', 'warn')
        self.saved_elbows[pt] = elbow
        self._write_points()

    def _elbow_of(self, pt):
        return self.saved_elbows.get(pt)

    def _write_points(self):
        data = {pt: {k: self.fields[pt + k].value() for k in POINT_KEYS} for pt in 'AB'}
        data['elbows'] = self.saved_elbows
        data['elbow'] = self.seg_elbow.value()
        try:
            POINTS_PATH.write_text(json.dumps(data, indent=2), encoding='utf8')
        except OSError as e:
            self.log(f'Could not save the points: {e}', 'error')

    def _load_points(self):
        self.saved_elbows = {}
        try:
            data = json.loads(POINTS_PATH.read_text(encoding='utf8'))
            for pt in 'AB':
                self._set_point(pt, [data[pt][k] for k in POINT_KEYS])
            self.seg_elbow.set(data.get('elbow', 'up'))
            self.saved_elbows = dict(data.get('elbows', {}))
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as e:
            self.log(f'Could not read the saved points: {e}', 'warn')

    def _load_example_points(self):
        for pt, values in EXAMPLE_POINTS.items():
            self._set_point(pt, values)
        self.seg_elbow.set('up')
        self.saved_elbows = {}
        POINTS_PATH.unlink(missing_ok=True)
        self.log('Example points restored.')

    def _real_time(self, t_pc, t_esp):
        """Time of each sample: while moving the ESP32 clock rules, because
        the arrival time at the PC jumps around and creates false velocity spikes."""
        if t_esp >= 0 and 0 <= self.t_esp_prev < t_esp:
            t = self.t_log + (t_esp - self.t_esp_prev) / 1000.0
        else:
            t = max(t_pc - self.t0_real, self.t_log + 0.001)
        self.t_esp_prev = t_esp
        self.t_log = t
        return t

    def _run_steps(self, steps, title):
        """Runs in a thread a list of ('MOVE', q_dh, tf, tc) and ('GRIP', closure)."""
        if not self.esp.connected:
            self._error('No robot', 'Connect the ESP32 first.')
            return
        if self.robot_thread is not None:
            self._error('Robot busy', 'Wait for the current move to finish.')
            return
        self.manual_timer.stop()
        self.stop_robot.clear()
        self.real_log = []
        self.t_log = 0.0
        self.t_esp_prev = -1.0
        self.t0_real = time.perf_counter()
        self.status(f'Real robot: {title}')
        change_pill(self.pill_esp, 'ESP32 running', 'active')
        self.log(f'Real robot: {title}', 'title')
        self.tabs.setCurrentIndex(0)
        self.robot_thread = threading.Thread(target=self._steps_thread, args=(steps, title), daemon=True)
        self.robot_thread.start()

    def _send_trajectory(self, t, q, period=0.04):
        """Sends the points of a quadratic or Jacobian segment to the ESP32 at their times."""
        start = time.perf_counter()
        next_time = 0.0
        for k, (ti, qi) in enumerate(zip(t, q)):
            if self.stop_robot.is_set():
                return
            if ti < next_time and k < len(t) - 1:
                continue
            wait = start + ti - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            s = kin.to_servo(qi)
            self.esp.send('P:' + ','.join(f'{x:.2f}' for x in s))
            next_time = ti + period
        time.sleep(2 * period)                        # time to reach the last point

    def _steps_thread(self, steps, title):
        try:
            # If the ESP32 is still going to home after power-up, wait
            limit = time.perf_counter() + 15
            while self.esp.moving and time.perf_counter() < limit and not self.stop_robot.is_set():
                time.sleep(0.05)

            for step in steps:
                if self.stop_robot.is_set():
                    break
                if step[0] == 'TRAJ':
                    self._send_trajectory(step[1], step[2])
                elif step[0] == 'MOVE':
                    _, q, tf, tc = step
                    s = kin.to_servo(q)
                    self.esp.arm_done.clear()
                    self.esp.send(f'MOVE:{tf:.3f},{tc:.3f},' + ','.join(f'{x:.2f}' for x in s))
                    if not self.esp.arm_done.wait(tf * 1.5 + 3):
                        self.esp.queue.put(('text', 'ERROR: no DONE:ARM reply, cancelled.'))
                        break
                else:
                    self.esp.gripper_done.clear()
                    self.esp.send(f'GRIP:{step[1]:.0f}')
                    self.gripper_real = float(step[1])
                    if not self.esp.gripper_done.wait(tasks.GRIPPER_TIME + 3):
                        self.esp.queue.put(('text', 'ERROR: no DONE:GRIP reply, cancelled.'))
                        break
        except ConnectionError as e:
            self.esp.queue.put(('text', f'ERROR: {e}'))
        self.esp.queue.put(('real_done', title))

    def _robot_finished(self, title):
        self.robot_thread = None
        self._sync_sliders()
        self.status(f'Real robot: {title} finished')
        if self.esp.connected:
            change_pill(self.pill_esp, f'ESP32 {self.combo_com.currentText()}', 'ok')
        if len(self.real_log) < 3:
            return
        t = np.array([r[0] for r in self.real_log])
        c = np.array([r[1] for r in self.real_log])
        m = np.array([r[2] for r in self.real_log])
        dc = np.gradient(c, t, axis=0)
        # 5-sample moving average (repeating the ends so no spikes appear at the edges)
        ms = np.apply_along_axis(
            lambda x: np.convolve(np.pad(x, 2, mode='edge'), np.ones(5) / 5, mode='valid'), 0, m)
        dm = np.gradient(ms, t, axis=0)
        for j in range(6):
            (cq, mq), (cd, md) = self.real_curves[j]
            cq.setData(t, c[:, j])
            mq.setData(t, m[:, j])
            cd.setData(t, dc[:, j])
            md.setData(t, dm[:, j])
        for row in self.real_plots:
            for g in row:
                g.enableAutoRange()
        err = np.max(np.abs(c - m), axis=0)
        summary = ', '.join(f'J{j + 1} {e:.1f}°' for j, e in enumerate(err))
        self.lbl_real.setText(f'{title}: maximum error between commanded and measured → {summary}')
        self.log('Max commanded-measured error: ' + summary, 'ok')
        final = np.abs(c[-5:] - m[-5:]).mean(axis=0)
        self.log('Error at the end: ' + ', '.join(f'J{j + 1} {e:.1f}°' for j, e in enumerate(final)), 'ok')
        self.tabs.setCurrentIndex(3)

    def run_ab(self):
        d = self._read_inputs()
        try:
            go_to_A, main = tasks.plan_ab(d, self.q_real)
        except ValueError as e:
            self._error('Cannot run', str(e))
            return
        for w in main.warnings:
            self.log('Warning: ' + w, 'warn')
        if tasks.out_of_limits([go_to_A, main]):
            self._error('Cannot run', 'The trajectory exceeds ±90° on some servo.')
            return
        self._mark_points([d['pA'], d['pB']], main.p)
        if self.sw_cycle.isChecked():
            # Grab-and-go: open gripper → go to A → close (grasp) → go to B → open (release)
            # Repeat N times; the B → A return uses a joint-space trapezoidal move
            n = self.spin_cycles.value()
            q_A = main.q[0]
            q_B = main.q[-1]
            steps = [('GRIP', 0), tasks.step_from_segment(go_to_A)]
            for i in range(n):
                steps.append(('GRIP', 100))                       # grasp at A
                steps.append(tasks.step_from_segment(main))       # A → B
                steps.append(('GRIP', 0))                         # release at B
                if i < n - 1:
                    back = tasks.segment('trapezoidal', q_B, None, None, q_A, 0.0, d)
                    steps.append(tasks.step_from_segment(back))   # B → A
        else:
            steps = [tasks.step_from_segment(go_to_A), tasks.step_from_segment(main)]
        self._run_steps(steps, f'A → B ({trj.METHODS[d["method"]]})')

    def run_task(self):
        d = self._read_inputs()
        try:
            plan = tasks.plan_task(d, self.q_real, d['method'], self.gripper_real)
        except ValueError as e:
            self._error('Cannot run the task', str(e))
            return
        if tasks.out_of_limits([p[0] for p in plan]):
            self._error('Cannot run the task', 'The trajectory exceeds ±90° on some servo.')
            return
        joined = trj.concatenate([p[0] for p in plan])
        for w in joined.warnings:
            self.log('Warning: ' + w, 'warn')
        self._mark_points([d['pA'], d['pB']], joined.p)
        self._run_steps(tasks.robot_steps(plan), f'carry object from A to B ({trj.METHODS[d["method"]]})')

    def go_home(self):
        t = tasks.segment('trapezoidal', self.q_real, None, None, np.zeros(6), 0, self._read_inputs())
        self._run_steps([tasks.step_from_segment(t)], 'Home')

    def stop(self):
        self.stop_robot.set()
        self.esp.arm_done.set()                       # releases the thread waiting for DONE
        self.esp.gripper_done.set()
        if self.esp.connected:
            try:
                self.esp.send('STOP')
            except ConnectionError:
                pass
        self.log('STOP sent.', 'warn')

    def closeEvent(self, event):
        self.anim_timer.stop()
        self.esp_timer.stop()
        self.gazebo.stop()
        self.stop_robot.set()
        self.esp.disconnect()
        super().closeEvent(event)


def main():
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle('Fusion')
    app.setPalette(dark_palette())
    app.setStyleSheet(STYLE)
    pg.setConfigOptions(antialias=True, background=C['card'], foreground=C['soft'])
    window = RobotGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
