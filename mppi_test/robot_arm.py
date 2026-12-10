"""Import the local UR5 and Hand-E, and align their calibrated TCP by IK."""

from functools import lru_cache
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


WORKSPACE = Path(__file__).resolve().parent.parent
SOURCE = Path("mujoco_sim/models/ur5/scene.xml")
JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
TCP_SITE = "ur_tcp"
POSITION_TOLERANCE = 1e-8
ORIENTATION_TOLERANCE = 1e-7


def calibrated_tcp(settings):
    values = settings.get("tool0_to_tcp_m_rad")
    if values is None:
        values = json.loads((WORKSPACE / "ur.json").read_text(encoding="utf-8"))["expected_tcp_m_rad"]
    pose = np.asarray(values, dtype=float)
    if pose.shape != (6,) or not np.isfinite(pose).all():
        raise ValueError("UR TCP must contain three translations in m and a rotation vector in rad")
    return pose


def source_model():
    return ET.parse(WORKSPACE / SOURCE).getroot()


@lru_cache(maxsize=1)
def joint_speed_limits():
    urdf = ET.parse(WORKSPACE / SOURCE.with_name("ur5.urdf"))
    limits = tuple(float(urdf.find(f"./joint[@name='{name}']/limit").attrib["velocity"]) for name in JOINTS)
    if not np.isfinite(limits).all() or min(limits) <= 0:
        raise ValueError("URDF arm joint velocity limits must be finite and positive")
    return limits


@lru_cache(maxsize=1)
def mesh_assets():
    """Use a VFS so Python handles the Unicode workspace path on Windows."""
    return {path.name: path.read_bytes() for path in (WORKSPACE / SOURCE.parent / "assets").iterdir()
            if path.is_file() and path.name != "hole.stl"}


def add_arm(root, world, asset, settings, numbers, mesh_prefix):
    source = source_model()
    base = source.find("./worldbody/body[@name='base_link']")
    mesh_names = set()
    for body in base.iter("body"):
        for child in list(body):
            if child.tag in ("camera", "site"):
                body.remove(child)
        for geom in body.findall("geom"):
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
            if geom.get("mesh"):
                mesh_names.add(geom.get("mesh"))
    for mesh in source.findall("./asset/mesh"):
        if mesh.get("name") in mesh_names:
            mesh.set("file", f"{mesh_prefix}/{mesh.get('file')}")
            asset.append(mesh)
    offset = calibrated_tcp(settings)
    angle = np.linalg.norm(offset[3:])
    q = np.r_[np.cos(angle / 2), .5 * np.sinc(angle / (2 * np.pi)) * offset[3:]]
    tool = base.find(".//body[@name='tool0']")
    ET.SubElement(tool, "site", name=TCP_SITE, pos=numbers(offset[:3]), quat=numbers(q),
                  size=".00065", rgba="0 0 0 0")
    world.append(base)
    for name in ("equality", "actuator"):
        root.append(source.find(name))


class RobotArm:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site(TCP_SITE).id
        ids = np.array([model.joint(name).id for name in JOINTS])
        self.qpos = model.jnt_qposadr[ids]
        self.dofs = model.jnt_dofadr[ids]
        self.limits = model.jnt_range[ids].T.copy()
        key = source_model().find("./keyframe/key[@name='home']")
        self.home = np.fromstring(key.get("qpos"), sep=" ")[:len(JOINTS)]
        self.preferred_seed = np.pi * np.array([0., -.5, -.5, 1., .5, 0.])
        self.jacp = np.empty((3, model.nv))
        self.jacr = np.empty((3, model.nv))

    def initial_solution(self, position, quat):
        joints = self.solve(position, quat, self.preferred_seed, restart=True)
        if joints is None:
            return None
        # A synthetic start has no prior cable or turn history. Choose the
        # equivalent hinge representation nearest the center of its range.
        lower, upper = self.limits
        center = (lower + upper) / 2
        wrapped = joints - 2 * np.pi * np.round((joints - center) / (2 * np.pi))
        return np.where((wrapped >= lower) & (wrapped <= upper), wrapped, joints)

    def solve(self, position, quat, previous, restart=False):
        if not restart:
            return self._solve(position, quat, previous)
        # Use alternative shoulder, elbow and wrist configurations at initialization.
        seeds = [previous, self.home]
        for shoulder in (0., np.pi, -np.pi / 2, np.pi / 2):
            for elbow in (np.pi / 2, -np.pi / 2):
                for wrist in (-np.pi / 2, np.pi / 2):
                    seeds.append(np.array([shoulder, -np.pi / 2, elbow, -elbow, wrist, 0.]))
        for seed in seeds:
            result = self._solve(position, quat, seed)
            if result is not None:
                return result
        return None

    def _solve(self, position, quat, seed):
        data, model = self.data, self.model
        joints = np.clip(seed, *self.limits)
        target = data.site(self.site)
        actual = np.empty(4)
        relative = np.empty(4)
        error = np.empty(6)
        orientation_scale = .2
        damping = 1e-5 * np.eye(6)
        for _ in range(85):
            data.qpos[self.qpos] = joints
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            error[:3] = position - target.xpos
            mujoco.mju_mat2Quat(actual, target.xmat)
            actual[1:] *= -1
            mujoco.mju_mulQuat(relative, quat, actual)
            if relative[0] < 0:
                relative *= -1
            mujoco.mju_quat2Vel(error[3:], relative, 1.)
            if (np.linalg.norm(error[:3]) <= POSITION_TOLERANCE
                    and np.linalg.norm(error[3:]) <= ORIENTATION_TOLERANCE):
                return joints
            mujoco.mj_jacSite(model, data, self.jacp, self.jacr, self.site)
            jac = np.vstack((self.jacp[:, self.dofs], orientation_scale * self.jacr[:, self.dofs]))
            error[3:] *= orientation_scale
            step = jac.T @ np.linalg.solve(jac @ jac.T + damping, error)
            step *= min(1., .25 / max(np.max(np.abs(step)), 1e-12))
            updated = np.clip(joints + step, *self.limits)
            if np.max(np.abs(updated - joints)) < 1e-10:
                break
            joints = updated
        return None
