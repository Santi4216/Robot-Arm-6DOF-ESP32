"""
urdf_model.py - 3D model of the robot from the URDF and its STL meshes

Uses the same URDF as Gazebo (model/urdf/robot_arm.urdf), so the GUI and
Gazebo show exactly the same robot.

  model = URDFModel(path)
  T = model.transforms(q_dh, closure)    # {link: 4x4 matrix in mm}
  model.meshes[link]                      # triangles (N, 3, 3) in mm

The CAD model is lowered so that the shoulder axis (J2) sits at height L1
of the DH model.
"""

import re
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import kinematics as kin

JOINT_NAMES = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6', 'G1', 'G2']


def read_stl(path):
    """Triangles of an STL (binary or ASCII) as an (N, 3, 3) array."""
    data = Path(path).read_bytes()
    if data[:5] == b'solid' and b'facet' in data[:512]:
        nums = re.findall(rb'vertex\s+(\S+)\s+(\S+)\s+(\S+)', data)
        v = np.array(nums, dtype=float)
    else:
        n = struct.unpack('<I', data[80:84])[0]
        rec = np.frombuffer(data, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', 9), ('a', '<u2')]),
                            count=n, offset=84)
        v = rec['v'].reshape(-1, 3).astype(float)
    return v.reshape(-1, 3, 3)


def _homogeneous(R=None, p=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


@dataclass
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray       # 4x4, translation in mm
    axis: np.ndarray


class URDFModel:

    def __init__(self, urdf_path):
        path = Path(urdf_path)
        mesh_dir = path.parent.parent / 'meshes'
        root = ET.parse(path).getroot()

        # Visual meshes (meters -> mm)
        self.meshes = {}
        for link in root.findall('link'):
            mesh = link.find('visual/geometry/mesh')
            if mesh is not None:
                file = mesh_dir / mesh.get('filename').split('/')[-1]
                self.meshes[link.get('name')] = read_stl(file) * 1000.0

        # Joints
        joints = []
        for j in root.findall('joint'):
            o = j.find('origin')
            xyz = np.array([float(x) for x in o.get('xyz', '0 0 0').split()]) * 1000.0
            rpy = [float(x) for x in o.get('rpy', '0 0 0').split()]
            R = kin.rot_z(rpy[2]) @ kin.rot_y(rpy[1]) @ kin.rot_x(rpy[0])
            axis = j.find('axis')
            k = np.array([float(x) for x in axis.get('xyz').split()]) if axis is not None else np.zeros(3)
            joints.append(Joint(j.get('name'), j.get('type'), j.find('parent').get('link'),
                                j.find('child').get('link'), _homogeneous(R, xyz),
                                k / np.linalg.norm(k) if np.any(k) else k))

        # Tree order: from the root towards the tips
        children = {}
        for u in joints:
            children.setdefault(u.parent, []).append(u)
        self.root = ({u.parent for u in joints} - {u.child for u in joints}).pop()
        self.order = []
        pending = [self.root]
        while pending:
            parent = pending.pop(0)
            for u in children.get(parent, []):
                self.order.append(u)
                pending.append(u.child)

        # Correction: shoulder (origin of L2) at height L1 of the DH model
        self.T0 = np.eye(4)
        shoulder_z = self.transforms(np.zeros(6), 100.0)['L2'][2, 3]
        self.T0 = _homogeneous(p=[0.0, 0.0, kin.L1 - shoulder_z])

    def transforms(self, q, closure):
        """Pose (4x4, mm) of each link for DH angles q (degrees) and gripper closure (%)."""
        values = dict(zip(JOINT_NAMES, kin.to_urdf(q, closure)))
        T = {self.root: self.T0}
        for u in self.order:
            Tu = T[u.parent] @ u.origin
            if u.kind in ('revolute', 'continuous'):
                Tu = Tu @ _homogeneous(kin.rotation_about_axis(u.axis, values.get(u.name, 0.0)))
            T[u.child] = Tu
        return T
