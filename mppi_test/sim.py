"""Configurable MuJoCo geometry scene and kinematic six-DOF TCP control.

Run ``python sim.py view``, ``python sim.py render``, or ``python sim.py check``.
This file contains scene/manual control; mppi.py provides the MPPI experiment.
"""

from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
import json
import os
from pathlib import Path
import struct
import time
import xml.etree.ElementTree as ET
import zlib

import mujoco
import numpy as np

try:
    from .collision import prepare_prisms, clear_of_prisms, minimum_prism_gap
    from . import robot_arm
except ImportError:
    from collision import prepare_prisms, clear_of_prisms, minimum_prism_gap
    import robot_arm

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config.json"


def vector(value, size, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must contain {size} finite numbers")
    return result.copy()


def quaternion(value):
    q = vector(value, 4, "quaternion (w x y z)")
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("quaternion must have nonzero norm")
    return q / norm


def rotation_matrix(q):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quaternion(q))
    return matrix.reshape(3, 3)


def angle_between(q1, q2):
    return float(2 * np.arccos(np.clip(abs(np.dot(q1, q2)), 0, 1)))


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config(config)
    return config


def validate_config(config):
    obj, obs, wall, target = (config[k] for k in ("object", "obstacle", "wall", "target"))
    for group, keys in ((obj, ("a", "c", "mass")),
                        (obs, ("length", "width", "band_width", "thickness")),
                        (wall, ("visual_width", "visual_height", "visual_thickness", "clearance"))):
        for key in keys:
            if not isinstance(group[key], (int, float)) or not np.isfinite(group[key]) or group[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
    b = obj.get("b", obj["a"])
    if not isinstance(b, (int, float)) or not np.isfinite(b) or b <= 0:
        raise ValueError("object.b must be finite and positive")
    if max(obj["a"], b) >= obj["c"]:
        raise ValueError("object dimensions must satisfy 0 < a, b < c")
    if obj.get("tcp_end", "positive_z") not in ("positive_z", "negative_z"):
        raise ValueError("object.tcp_end must be 'positive_z' or 'negative_z'")
    if obs["length"] <= obs["width"] / 2:
        raise ValueError("obstacle.length must exceed width / 2")
    if obs["band_width"] >= obs["width"] / 2:
        raise ValueError("obstacle.band_width must be less than width / 2")
    count = obs["arc_segments"]
    if isinstance(count, bool) or not isinstance(count, int) or not 8 <= count <= 512:
        raise ValueError("arc_segments must be an integer between 8 and 512")
    for value in (obs.get("center_x", wall["x"] - obs["length"] / 2),
                  obs["center_y"], obs["center_z"], wall["x"], wall.get("base_z", 0)):
        if not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError("obstacle center and wall.x must be finite")
    for pose in ((obj["initial_tcp_position"], obj["initial_tcp_quaternion"]),
                 (target["position"], target["quaternion"])):
        vector(pose[0], 3, "position")
        quaternion(pose[1])
    for name, group in (("object", obj), ("target", target)):
        for key, default in (("marker_radius", .001), ("frame_length", .006)):
            value = group.get(key, default)
            if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name}.{key} must be finite and positive")
    grippers = config.get("grippers", {})
    if grippers.get("enabled", False):
        if grippers.get("layout", "centered") not in ("fingertip", "centered"):
            raise ValueError("grippers.layout must be 'fingertip' or 'centered'")
        if not np.isfinite(grippers.get("gap", 0)) or grippers.get("gap", 0) < 0:
            raise ValueError("grippers.gap must be finite and nonnegative")
        for side in ("left", "right"):
            for key in ("face_width", "face_height", "thickness", "mass"):
                value = grippers[side][key]
                if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                    raise ValueError(f"grippers.{side}.{key} must be finite and positive")
    clearance = config.get("constraints", {}).get("object_obstacle_clearance", 0.)
    if not np.isfinite(clearance) or clearance < 0:
        raise ValueError("object_obstacle_clearance must be finite and nonnegative")


def numbers(values):
    return " ".join(f"{float(x):.12g}" for x in np.asarray(values).ravel())


def element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {key: str(value) for key, value in attrs.items()})


def add_frame(parent, prefix, length, alpha=1):
    """Sites are visual markers and never participate in collision detection."""
    for i, color in enumerate(((1, .15, .12), (.15, .8, .25), (.15, .4, 1))):
        endpoint = np.eye(3)[i] * length
        element(parent, "site", name=f"{prefix}_{'xyz'[i]}", type="capsule",
                fromto=numbers([0, 0, 0, *endpoint]), size=length * .035,
                rgba=numbers([*color, alpha]))


def object_center_offset_z(obj):
    """Signed box-center offset from the selected end-face TCP, in TCP coordinates."""
    sign = -1 if obj.get("tcp_end", "positive_z") == "positive_z" else 1
    return sign * obj["c"] / 2


def object_half_sizes(obj):
    """Box half lengths along TCP-local X/Y/Z; old configs default b to a."""
    return np.array([obj["a"], obj.get("b", obj["a"]), obj["c"]], dtype=float) / 2


def object_local_corners(obj):
    hx, hy, hz = object_half_sizes(obj)
    center_z = object_center_offset_z(obj)
    return np.array([[x, y, z] for z in (center_z - hz, center_z + hz)
                     for y in (-hy, hy) for x in (-hx, hx)])


def box_corners(center, half_sizes):
    hx, hy, hz = half_sizes
    return np.array([[x, y, z] for z in (-hz, hz) for y in (-hy, hy) for x in (-hx, hx)]) + center


def gripper_boxes(config):
    """Face width along local X, face height along Z, finger thickness along Y."""
    settings = config.get("grippers", {})
    if not settings.get("enabled", False):
        return []
    obj, result = config["object"], []
    for side, sign in (("left", 1), ("right", -1)):
        finger = settings[side]
        half = np.array([finger["face_width"], finger["thickness"], finger["face_height"]]) / 2
        object_z = object_center_offset_z(obj)
        # In fingertip layout the front faces meet z=0. Each jaw extends
        # away from the object along the opposite side of that plane.
        jaw_z = -np.copysign(half[2], object_z) if settings.get("layout") == "fingertip" else object_z
        center = np.array([0., sign * (obj.get("b", obj["a"]) / 2 + half[1] + settings.get("gap", 0)),
                           jaw_z])
        result.append((f"gripper_{side}", center, half, finger["mass"]))
    return result


def assembly_local_corners(config):
    return np.concatenate([object_local_corners(config["object"]),
                           *[box_corners(center, half) for _, center, half, _ in gripper_boxes(config)]])


def hard_object_obstacle(config):
    # Old experiment snapshots retain their original object-soft interpretation.
    return config.get("constraints", {}).get("object_obstacle_hard", False)


def obstacle_x_bounds(config):
    """Bounding-box X limits, with compatibility for old wall-attached configs."""
    obs = config["obstacle"]
    center_x = obs.get("center_x", config["wall"]["x"] - obs["length"] / 2)
    return center_x - obs["length"] / 2, center_x + obs["length"] / 2


def scene_bounds(config):
    """Visible workspace bounds for cameras, excluding the infinite wall/floor."""
    obj, obs, wall, target = (config[k] for k in ("object", "obstacle", "wall", "target"))
    left, right = obstacle_x_bounds(config)
    cy, cz = obs["center_y"], obs["center_z"]
    wall_base = wall.get("base_z", 0.)
    points = [
        [left, cy - obs["width"] / 2, cz - obs["thickness"] / 2],
        [right, cy + obs["width"] / 2, cz + obs["thickness"] / 2],
        [wall["x"], cy - wall["visual_width"] / 2, wall_base],
        [wall["x"] + wall["visual_thickness"], cy + wall["visual_width"] / 2, wall_base + wall["visual_height"]],
    ]
    corners = assembly_local_corners(config)
    for group, p, q in ((obj, obj["initial_tcp_position"], obj["initial_tcp_quaternion"]),
                        (target, target["position"], target["quaternion"])):
        position = np.asarray(p, dtype=float)
        matrix = rotation_matrix(q)
        points.extend(corners @ matrix.T + position)
        radius, length = group.get("marker_radius", .001), group.get("frame_length", .006)
        points.extend([position - radius, position + radius])
        endpoints = position + matrix.T * length
        points.extend(endpoints - length * .035)
        points.extend(endpoints + length * .035)
    points = np.asarray(points)
    return points.min(axis=0), points.max(axis=0)


def soft_polygons(config):
    """World XY convex polygons whose extrusion makes the U-shaped region."""
    obs = config["obstacle"]
    outer = obs["width"] / 2
    inner = outer - obs["band_width"]
    left, right = obstacle_x_bounds(config)
    cx, cy = left + outer, obs["center_y"]
    polygons = []
    for low, high in ((inner, outer), (-outer, -inner)):
        polygons.append(np.array([[cx, cy + low], [right, cy + low],
                                  [right, cy + high], [cx, cy + high]]))
    angles = np.linspace(np.pi / 2, 3 * np.pi / 2, obs["arc_segments"] + 1)
    for t0, t1 in zip(angles[:-1], angles[1:]):
        polygons.append(np.array([[cx + r * np.cos(t), cy + r * np.sin(t)]
                                  for r, t in ((inner, t0), (outer, t0), (outer, t1), (inner, t1))]))
    return polygons


def soft_prisms(config):
    obs = config["obstacle"]
    prisms = []
    for polygon in soft_polygons(config):
        vertices = np.array([[x, y, z] for z in (obs["center_z"] - obs["thickness"] / 2,
                                                obs["center_z"] + obs["thickness"] / 2)
                             for x, y in polygon])
        edges = np.vstack([np.column_stack([np.roll(polygon, -1, axis=0) - polygon, np.zeros(4)]),
                           [0., 0., 1.]])
        normals = np.vstack([np.cross(edges[:4], [0., 0., 1.]), [0., 0., 1.]])
        prisms.append((vertices, edges, normals))
    return prisms


def cap_mesh(obs):
    """Connected nonconvex visual surface, without translucent internal seams."""
    outer, inner = obs["width"] / 2, obs["width"] / 2 - obs["band_width"]
    vertices, faces = [], []
    for t in np.linspace(np.pi / 2, 3 * np.pi / 2, obs["arc_segments"] + 1):
        vertices.extend([[r * np.cos(t), r * np.sin(t), z]
                         for z in (-obs["thickness"] / 2, obs["thickness"] / 2) for r in (inner, outer)])

    def quad(a, b, c, d):
        faces.extend([(a, b, c), (a, c, d)])

    for i in range(obs["arc_segments"]):
        a, b = i * 4, (i + 1) * 4
        quad(a, b, b + 1, a + 1)  # bottom
        quad(a + 2, a + 3, b + 3, b + 2)  # top
        quad(a, a + 2, b + 2, b)  # inner curved surface
        quad(a + 1, b + 1, b + 3, a + 3)  # outer curved surface
    quad(0, 1, 3, 2)
    last = obs["arc_segments"] * 4
    quad(last, last + 2, last + 3, last + 1)
    return vertices, faces


def build_xml(config, directory=ROOT):
    """Build the same convex pieces for visualization and soft intersection queries."""
    validate_config(config)
    obj, obs, wall, target = (config[k] for k in ("object", "obstacle", "wall", "target"))
    robot = config.get("robot", {})
    radius = obs["width"] / 2
    inner_radius = radius - obs["band_width"]
    left, right = obstacle_x_bounds(config)
    cx = left + radius
    cy, cz = obs["center_y"], obs["center_z"]
    root = ET.Element("mujoco", model="six_dof_tcp_soft_u_region")
    element(root, "compiler", angle="radian", autolimits="true")
    option = element(root, "option", timestep="0.01", gravity="0 0 0", integrator="implicitfast")
    element(option, "flag", nativeccd="enable")
    lower, upper = scene_bounds(config)
    center = (lower + upper) / 2
    extent = max(float(np.linalg.norm(upper - lower)), 1e-4)
    element(root, "statistic", center=numbers(center), extent=extent)
    visual = element(root, "visual")
    element(visual, "global", offwidth="1600", offheight="1200", azimuth="90", elevation="-35")
    element(visual, "headlight", ambient=".35 .35 .35", diffuse=".55 .55 .55", specular="0 0 0")
    element(visual, "rgba", haze=".94 .96 .98 1")
    element(visual, "quality", offsamples="4")
    defaults = element(root, "default")
    element(defaults, "geom", friction=".6 .01 .001", solref=".002 1")
    asset = element(root, "asset")
    element(asset, "texture", type="skybox", builtin="gradient", width="512", height="3072",
            rgb1=".92 .95 .98", rgb2=".98 .99 1")
    element(asset, "texture", name="grid", type="2d", builtin="checker", width="512", height="512",
            rgb1=".93 .94 .95", rgb2=".90 .92 .94")
    element(asset, "material", name="floor_mat", texture="grid", texrepeat="8 8", reflectance="0", specular="0")
    world = element(root, "worldbody")
    element(world, "light", pos=numbers([cx, cy - .6, cz + 1.8]), dir="0 0 -1", diffuse=".8 .8 .8")
    element(world, "geom", name="floor_visual", type="plane", size="2 2 .02", material="floor_mat",
            contype="0", conaffinity="0")
    # A real infinite collision plane, with its normal facing world -X.
    wall_center_z = wall.get("base_z", 0.) + wall["visual_height"] / 2
    wall_body = element(world, "body", name="wall", pos=numbers([wall["x"], cy, wall_center_z]))
    element(wall_body, "geom", name="wall_collision", type="plane", quat=".707106781187 0 -.707106781187 0",
            size=numbers([wall["visual_height"] / 2, wall["visual_width"] / 2, .01]),
            rgba="0 0 0 0", contype="2", conaffinity="9", group="3")
    element(wall_body, "geom", name="wall_visual", type="box",
            pos=numbers([wall["visual_thickness"] / 2, 0, 0]),
            size=numbers([wall["visual_thickness"] / 2, wall["visual_width"] / 2, wall["visual_height"] / 2]),
            rgba=".28 .72 .26 .42", contype="0", conaffinity="0", group="2")
    region = element(world, "body", name="soft_region", pos=numbers([cx, cy, cz]))
    straight = right - cx
    for sign, name in ((1, "upper"), (-1, "lower")):
        element(region, "geom", name=f"soft_{name}", type="box",
                pos=numbers([straight / 2, sign * (radius + inner_radius) / 2, 0]),
                size=numbers([straight / 2, obs["band_width"] / 2, obs["thickness"] / 2]),
                rgba=".06 .46 .68 .40", contype="4" if hard_object_obstacle(config) else "0",
                conaffinity="1" if hard_object_obstacle(config) else "0", group="1")
    vertices, faces = cap_mesh(obs)
    element(asset, "mesh", name="soft_cap_surface", vertex=numbers(vertices),
            face=" ".join(str(index) for face in faces for index in face))
    # This concave mesh is visual-only. Intersection queries use convex prisms,
    # because MuJoCo collision meshes would replace this cap by its convex hull.
    element(region, "geom", name="soft_cap_visual", type="mesh", mesh="soft_cap_surface",
            rgba=".06 .46 .68 .40", contype="0", conaffinity="0", group="1")
    if hard_object_obstacle(config):
        for i, (vertices, _, _) in enumerate(soft_prisms(config)[2:]):
            name = f"obstacle_cap_collision_{i:03d}"
            element(asset, "mesh", name=name, vertex=numbers(vertices - [cx, cy, cz]))
            element(region, "geom", name=name, type="mesh", mesh=name, contype="4", conaffinity="1",
                    rgba="0 0 0 0", group="3")
    goal = element(world, "body", name="target", pos=numbers(target["position"]),
                   quat=numbers(quaternion(target["quaternion"])))
    element(goal, "site", name="target_tcp", type="sphere",
            size=target.get("marker_radius", .001), rgba="1 .08 .08 1")
    add_frame(goal, "target_frame", target.get("frame_length", .006), .65)
    body = element(world, "body", name="object", pos=numbers(obj["initial_tcp_position"]),
                   quat=numbers(quaternion(obj["initial_tcp_quaternion"])))
    element(body, "freejoint", name="tcp_free_joint")
    element(body, "geom", name="object_box", type="box", pos=numbers([0, 0, object_center_offset_z(obj)]),
            size=numbers(object_half_sizes(obj)), mass=obj["mass"],
            rgba=".96 .51 .10 1", contype="1", conaffinity="6")
    for name, center, half, mass in gripper_boxes(config):
        color = ".24 .32 .40 1" if name.endswith("left") else ".40 .49 .56 1"
        element(body, "geom", name=name, type="box", pos=numbers(center), size=numbers(half),
                mass=mass, rgba=color, contype="8", conaffinity="2",
                group="4" if robot.get("enabled") else "0")
    element(body, "site", name="tcp", type="sphere", size=obj.get("marker_radius", .001), rgba="1 .85 .12 1")
    add_frame(body, "tcp_frame", obj.get("frame_length", .006))
    if robot.get("enabled"):
        source_dir = robot_arm.WORKSPACE / robot_arm.SOURCE.parent
        mesh_prefix = Path(os.path.relpath(source_dir, Path(directory).resolve())).as_posix()
        robot_arm.add_arm(root, world, asset, robot, numbers, mesh_prefix)
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode") + "\n"


class TCPEnvironment:
    """Kinematic rigid box. Position is the end-face TCP, rotations are wxyz.

    set_tcp_pose checks the entire linear-translation/shortest-SLERP motion
    against the assembly/wall and, when enabled, object/obstacle hard constraints.
    Direct writes to data.qpos bypass this API and its hard-constraint guard.
    """

    def __init__(self, config=None):
        self.config = deepcopy(load_config() if config is None else config)
        robot = self.config.get("robot", {})
        has_robot = robot.get("enabled", False)
        if has_robot:
            robot["tool0_to_tcp_m_rad"] = robot_arm.calibrated_tcp(robot).tolist()
        self.xml = build_xml(self.config)
        # Reading XML through Python also works with Unicode Windows paths.
        self.model = mujoco.MjModel.from_xml_string(self.xml, assets=robot_arm.mesh_assets() if has_robot else None)
        self.data = mujoco.MjData(self.model)
        self.robot = robot_arm.RobotArm(self.model) if has_robot else None
        self.last_rejection = None
        self.object_geom = self.model.geom("object_box").id
        self.soft_geoms = [i for i in range(self.model.ngeom)
                           if mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i).startswith("soft_")]
        self.soft_prisms = soft_prisms(self.config)
        self._prepared_prisms = prepare_prisms(self.soft_prisms)
        obj = self.config["object"]
        self._center_offset_z = object_center_offset_z(obj)
        self._half_sizes = object_half_sizes(obj)
        self._local_corners = object_local_corners(obj)
        self._corner_radius = float(np.linalg.norm(self._local_corners, axis=1).max())
        self._assembly_corners = assembly_local_corners(self.config)
        self._wall_radius = float(np.linalg.norm(self._assembly_corners, axis=1).max())
        self.grippers = gripper_boxes(self.config)
        self.reset()
        goal = self.config["target"]
        if not self.wall_pose_is_valid(goal["position"], goal["quaternion"]):
            raise ValueError("target object/gripper pose would touch the hard wall or violate clearance")
        if not self.object_pose_is_valid(goal["position"], goal["quaternion"]):
            raise ValueError("target object pose would touch the hard obstacle region or violate clearance")

    @property
    def tcp_pose(self):
        return self.data.qpos[:3].copy(), self.data.qpos[3:7].copy()

    def _place(self, data, position, quat, *, arm_joints=None, restart=False):
        if self.robot is not None:
            if arm_joints is None:
                arm_joints = self.robot.solve(position, quat, data.qpos[self.robot.qpos], restart=restart)
            if arm_joints is None:
                return False
            data.qpos[self.robot.qpos] = arm_joints
        data.qpos[:3] = position
        data.qpos[3:7] = quat
        data.qvel[:] = 0
        mujoco.mj_forward(self.model, data)
        return True

    def robot_tcp_error(self):
        """Position (m) and orientation (rad) mismatch between the two TCP sites."""
        if self.robot is None:
            return None
        arm, obj = self.data.site(robot_arm.TCP_SITE), self.data.site("tcp")
        relative = arm.xmat.reshape(3, 3).T @ obj.xmat.reshape(3, 3)
        skew = relative - relative.T
        sine = np.linalg.norm([skew[2, 1], skew[0, 2], skew[1, 0]]) / 2
        return {"position_m": float(np.linalg.norm(arm.xpos - obj.xpos)),
                "orientation_rad": float(np.arctan2(sine, (np.trace(relative) - 1) / 2))}

    def reset(self, arm_joints=None):
        obj = self.config["object"]
        p = vector(obj["initial_tcp_position"], 3, "initial position")
        q = quaternion(obj["initial_tcp_quaternion"])
        if not self.wall_pose_is_valid(p, q):
            raise ValueError("initial object/gripper pose would touch the hard wall or violate clearance")
        if not self.object_pose_is_valid(p, q):
            raise ValueError("initial object pose would touch the hard obstacle region or violate clearance")
        if self.robot is not None and arm_joints is None:
            arm_joints = self.robot.initial_solution(p, q)
            if arm_joints is None:
                raise ValueError("UR IK failed to align with the initial object TCP pose")
        mujoco.mj_resetData(self.model, self.data)
        self._place(self.data, p, q, arm_joints=arm_joints)
        self.last_rejection = None

    def wall_clearance(self, position, quat):
        """Exact minimum assembly distance to the forbidden half-space x >= wall.x."""
        position = vector(position, 3, "TCP position")
        matrix = rotation_matrix(quat)
        maximum_x = position[0] + (self._assembly_corners @ matrix[0]).max()
        return float(self.config["wall"]["x"] - maximum_x)

    def wall_pose_is_valid(self, position, quat):
        return self.wall_clearance(position, quat) > self.config["wall"]["clearance"] + 1e-12

    def wall_path_is_valid(self, start_position, start_quat, end_position, end_quat):
        p0, p1 = (vector(p, 3, "TCP position") for p in (start_position, end_position))
        q0, q1 = quaternion(start_quat), quaternion(end_quat)
        if np.dot(q0, q1) < 0:
            q1 = -q1
        margin = self.config["wall"]["clearance"]

        def safe(a, qa, b, qb, depth):
            clearance = min(self.wall_clearance(a, qa), self.wall_clearance(b, qb))
            if clearance <= margin + 1e-12:
                return False
            angle = angle_between(qa, qb)
            # Every rotating corner stays within this sagitta of the endpoint
            # chord. Translation is linear, so the same bound certifies the sweep.
            sagitta = self._wall_radius * 2 * np.sin(angle / 4) ** 2
            if clearance > margin + sagitta + 1e-12:
                return True
            if depth >= 18:
                return False  # Conservatively refuse a sweep we could not certify.
            midpoint, qmid = (a + b) / 2, quaternion(qa + qb)
            return safe(a, qa, midpoint, qmid, depth + 1) and safe(midpoint, qmid, b, qb, depth + 1)

        return safe(p0, q0, p1, q1, 0)

    def object_pose_is_valid(self, position, quat, extra_clearance=0.):
        if not hard_object_obstacle(self.config):
            return True
        matrix = rotation_matrix(quat)
        center = np.asarray(position) + matrix[:, 2] * self._center_offset_z
        margin = self.config["constraints"].get("object_obstacle_clearance", 0.) + extra_clearance
        return bool(clear_of_prisms(center, matrix, self._half_sizes, self._prepared_prisms, margin))

    def object_path_is_valid(self, start_position, start_quat, end_position, end_quat):
        if not hard_object_obstacle(self.config):
            return True
        a, b = vector(start_position, 3, "position"), vector(end_position, 3, "position")
        qa, qb = quaternion(start_quat), quaternion(end_quat)
        if np.dot(qa, qb) < 0:
            qb = -qb
        if not self.object_pose_is_valid(a, qa) or not self.object_pose_is_valid(b, qb):
            return False

        def safe(p0, q0, p1, q1, depth):
            pm, qm = (p0 + p1) / 2, quaternion(q0 + q1)
            theta = angle_between(q0, q1)
            displacement = np.linalg.norm(p1 - p0) / 2 + 2 * self._corner_radius * np.sin(theta / 4)
            if self.object_pose_is_valid(pm, qm, displacement):
                return True
            if depth >= 12 or not self.object_pose_is_valid(pm, qm):
                return False
            return safe(p0, q0, pm, qm, depth + 1) and safe(pm, qm, p1, q1, depth + 1)

        return safe(a, qa, b, qb, 0)

    def motion_is_valid(self, p0, q0, p1, q1):
        return self.wall_path_is_valid(p0, q0, p1, q1) and self.object_path_is_valid(p0, q0, p1, q1)

    def set_tcp_pose(self, position, quat):
        """Apply a pose only when it preserves collision clearance and TCP alignment."""
        position, quat = vector(position, 3, "TCP position"), quaternion(quat)
        self.last_rejection = None
        if not self.motion_is_valid(*self.tcp_pose, position, quat):
            self.last_rejection = "hard_collision"
            return False
        if not self._place(self.data, position, quat):
            self.last_rejection = "robot_ik"
            return False
        return True

    def step_twist(self, twist, dt=0.05):
        """World-frame [vx, vy, vz, wx, wy, wz], in m/s and rad/s.

        This is a kinematic control interval, not force-driven mj_step dynamics.
        A rejected command keeps the pose and still advances the control clock.
        """
        twist = vector(twist, 6, "twist")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        p, q = self.tcp_pose
        angle = np.linalg.norm(twist[3:]) * dt
        delta = np.array([1., 0, 0, 0])
        if angle > 0:
            delta[0] = np.cos(angle / 2)
            delta[1:] = twist[3:] / np.linalg.norm(twist[3:]) * np.sin(angle / 2)
        next_q = np.empty(4)
        mujoco.mju_mulQuat(next_q, delta, q)
        # For > pi rotations preserve the actual action's path via subintervals.
        # On failure restore the whole control interval, rather than partially move.
        old_time, old_qpos = self.data.time, self.data.qpos.copy()
        accepted = True
        steps = max(1, int(np.ceil(angle / (np.pi / 2))))
        for i in range(1, steps + 1):
            fraction = i / steps
            if angle > 0:
                delta[0] = np.cos(angle * fraction / 2)
                delta[1:] = twist[3:] / np.linalg.norm(twist[3:]) * np.sin(angle * fraction / 2)
                mujoco.mju_mulQuat(next_q, delta, q)
            if not self.set_tcp_pose(p + twist[:3] * dt * fraction, next_q):
                accepted = False
                self.data.qpos[:] = old_qpos
                mujoco.mj_forward(self.model, self.data)
                break
        self.data.time = old_time + dt
        return {"accepted": accepted, "rejection_reason": self.last_rejection,
                **self.evaluate_pose(*self.tcp_pose)}

    def evaluate_pose(self, position, quat):
        """Read-only geometry metrics for a future planner, including infeasible poses.

        Soft metrics concern the grippers when present. Object/obstacle metrics
        are reported separately and enforce the configured hard constraint.
        """
        position, quat = vector(position, 3, "TCP position"), quaternion(quat)
        matrix = rotation_matrix(quat)
        object_center = position + matrix[:, 2] * self._center_offset_z
        object_gap = minimum_prism_gap(object_center, matrix, self._half_sizes, self._prepared_prisms)
        gripper_gaps = {name: minimum_prism_gap(position + matrix @ center, matrix, half, self._prepared_prisms)
                       for name, center, half, _ in self.grippers}
        legacy_soft = not self.grippers and not hard_object_obstacle(self.config)
        distance = min(gripper_gaps.values()) if gripper_gaps else (object_gap if legacy_soft else None)
        target = self.config["target"]
        clearance = self.wall_clearance(position, quat)
        return {
            "soft_intersection": distance is not None and distance <= 0,
            "soft_separating_axis_gap_m": distance,
            "soft_penetration_m": max(0., -distance) if distance is not None else 0.,
            "soft_penalty_body": "grippers" if self.grippers else ("object_legacy" if legacy_soft else "none"),
            "gripper_intersections": {name: bool(gap <= 0) for name, gap in gripper_gaps.items()},
            "object_obstacle_intersection": bool(object_gap <= 1e-10),
            "object_obstacle_gap_m": object_gap,
            "object_obstacle_valid": self.object_pose_is_valid(position, quat),
            "wall_clearance_m": clearance,
            "wall_valid": bool(clearance > self.config["wall"]["clearance"] + 1e-12),
            "target_position_error_m": float(np.linalg.norm(position - target["position"])),
            "target_orientation_error_rad": angle_between(quat, quaternion(target["quaternion"])),
        }


def configure_camera(camera, env, top=False, aspect_ratio=4 / 3, overview=False):
    lower, upper = scene_bounds(env.config)
    if overview and env.robot is not None:
        base = env.model.body("base_link").id
        links = env.data.xpos[base:]
        lower = np.minimum(lower, links.min(axis=0) - .10)
        upper = np.maximum(upper, links.max(axis=0) + .10)
    span = upper - lower
    radius = max(float(np.linalg.norm(span)) / 2, 1e-5)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.orthographic = int(top)
    # MuJoCo 3.3.7 takes free-camera projection from the model's global
    # settings. For orthographic projection fovy is a length, not an angle.
    env.model.vis.global_.orthographic = int(top)
    env.model.vis.global_.fovy = 1.25 * max(span[1], span[0] / aspect_ratio, 1e-5) if top else 45
    camera.lookat[:] = (lower + upper) / 2
    camera.distance = 1.15 * radius / np.sin(np.deg2rad(45) / 2)
    camera.azimuth = 135 if overview else 90
    camera.elevation = -90 if top else (-25 if overview else -32)


def write_png(path, pixels):
    """Save RGB rendering without adding an image-library dependency."""
    height, width, _ = pixels.shape

    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    raw = b"".join(b"\x00" + row.tobytes() for row in pixels.astype(np.uint8))
    content = b"\x89PNG\r\n\x1a\n"
    content += chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0))
    content += chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    Path(path).write_bytes(content)


def render(env, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    images = []
    with mujoco.Renderer(env.model, width=1200, height=900) as renderer:
        for top, name in ((False, "perspective.png"), (True, "top.png")):
            camera = mujoco.MjvCamera()
            configure_camera(camera, env, top)
            renderer.update_scene(env.data, camera=camera)
            if top:
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            image = renderer.render().copy()
            write_png(output / name, image)
            images.append(image)
        if env.robot is not None:
            configure_camera(camera, env, overview=True)
            renderer.update_scene(env.data, camera=camera)
            write_png(output / "robot_overview.png", renderer.render())
    write_png(output / "preview.png", np.concatenate(images, axis=1))
    print(f"Rendered perspective/top/preview PNGs to {output.resolve()}")


def view(env, seconds=None):
    from mujoco import viewer

    pending = deque()
    bindings = {
        "W": (0, 1), "S": (0, -1), "A": (1, 1), "D": (1, -1),
        "Q": (2, 1), "E": (2, -1), "I": (3, 1), "K": (3, -1),
        "J": (4, 1), "L": (4, -1), "U": (5, 1), "O": (5, -1),
    }
    print("TCP: W/S = +/-X, A/D = +/-Y, Q/E = +/-Z (10 mm/key)")
    print("World rotations: I/K = +/-RX, J/L = +/-RY, U/O = +/-RZ (5 deg/key)")
    print("R = reset, 1 = top view, 2 = close-up, 3 = robot overview, P = geometry metrics. ESC = close.")
    started = time.monotonic()
    with viewer.launch_passive(env.model, env.data, key_callback=pending.append,
                               show_left_ui=False, show_right_ui=False) as handle:
        with handle.lock():
            configure_camera(handle.cam, env, overview=env.robot is not None)
        while handle.is_running() and (seconds is None or time.monotonic() - started < seconds):
            with handle.lock():
                while pending:
                    keycode = pending.popleft()
                    key = chr(keycode).upper() if 0 <= keycode < 128 else ""
                    if key in bindings:
                        axis, sign = bindings[key]
                        action = np.zeros(6)
                        action[axis] = sign * (.01 if axis < 3 else np.deg2rad(5))
                        info = env.step_twist(action, dt=1)
                        if not info["accepted"]:
                            print(f"REJECTED: {info['rejection_reason']}")
                        elif info["soft_intersection"]:
                            print(f"SOFT overlap allowed: depth={info['soft_penetration_m']:.5f} m")
                    elif key == "R":
                        env.reset()
                    elif key in ("1", "2", "3"):
                        configure_camera(handle.cam, env, top=key == "1", overview=key == "3")
                    elif key == "P":
                        print(json.dumps(env.evaluate_pose(*env.tcp_pose), indent=2))
                # Keep this scene kinematic. No gravity, dynamics, or mouse-force stepping.
                mujoco.mj_forward(env.model, env.data)
            handle.sync()
            time.sleep(.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("view", "render", "check", "export"), nargs="?", default="view")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seconds", type=float, help="Optionally close the viewer after this many seconds")
    args = parser.parse_args()
    env = TCPEnvironment(load_config(args.config))
    if args.command == "view":
        view(env, args.seconds)
    elif args.command == "render":
        render(env, args.output or ROOT / "outputs")
    elif args.command == "export":
        output = args.output or ROOT / "scene.xml"
        xml = build_xml(env.config, output.parent)
        if env.robot is not None:
            root = ET.fromstring(xml)
            keys = element(root, "keyframe")
            ctrl = np.r_[env.data.qpos[env.robot.qpos], 0.]
            element(keys, "key", name="aligned_start", qpos=numbers(env.data.qpos), ctrl=numbers(ctrl))
            ET.indent(root, space="  ")
            xml = ET.tostring(root, encoding="unicode") + "\n"
        output.write_text(xml, encoding="utf-8")
        print(output.resolve())
    else:
        print(json.dumps({"mujoco": mujoco.__version__, "nq": env.model.nq, "nv": env.model.nv,
                          "robot_tcp_alignment": env.robot_tcp_error(),
                          "soft_convex_pieces": len(env.soft_prisms),
                          "initial": env.evaluate_pose(*env.tcp_pose),
                          "target": env.evaluate_pose(env.config["target"]["position"],
                                                      env.config["target"]["quaternion"])}, indent=2))


if __name__ == "__main__":
    main()
