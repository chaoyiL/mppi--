"""整机实验的固定坐标、相机与资产路径；全部使用米/弧度。

世界 ``world`` 与现有 ``mujoco_sim/models/ur5/scene.xml`` 一致：
- 机器人 ``base_link`` 原点在 ``(0, 0, 0.025) m``，相对世界绕 +Z 旋转 +45°；
- 台面顶面在 ``z=0.025 m``；
- 俯视相机固定在模块名义位置上方 0.353 m，光轴沿世界 -Z。

模块与孔位姿在本文档中统一用 **Base** 系表达；世界系仅用于 MuJoCo 场景摆放。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

PACKAGE_DIR = Path(__file__).resolve().parent
MUJOCO_SIM_DIR = PACKAGE_DIR.parent
ASSETS_DIR = PACKAGE_DIR / "assets"
SCENE_PATH = PACKAGE_DIR / "scene.xml"

TABLE_TOP_Z_M = 0.025
BASE_YAW_RAD = math.pi / 4

FRAME_WIDTH = 1200
FRAME_HEIGHT = 1200
FX_PX = 2800.0
CAMERA_HEIGHT_M = 0.353
FOVY_RAD = 2.0 * math.atan((FRAME_HEIGHT / 2.0) / FX_PX)

# 模块名义位置：Base (0, -0.30, 0) m，即世界约 (0.2121, -0.2121, 0.025) m。
# 0.30 m 处于 UR5 可达范围内，同时给夹爪、相机和孔位留出空间。
MODULE_NOMINAL_BASE_POS_M = np.array([0.0, -0.30, 0.0], dtype=np.float64)

# 顶面加载机柜：灰色柜体 + 3×4 矩阵接入口，端口开口朝 +Z（朝上）。
# 每个端口复用 assets/hole.stl（18.5×9.0×60 mm，局部开口 +Z），不再旋转；
# 端口从机柜顶面嵌入，向下伸入柜体 60 mm。
CABINET_BODY_NAME = "cad_cabinet"
CABINET_CENTER_X_M = 0.30
CABINET_FRONT_Y_M = -0.42
CABINET_BACK_Y_M = -0.52
CABINET_BOTTOM_Z_M = TABLE_TOP_Z_M
CABINET_TOP_Z_M = 0.185
CABINET_WIDTH_M = 0.18
CABINET_DEPTH_M = 0.10
CABINET_POSITION_WORLD_M = np.array(
    [CABINET_CENTER_X_M, (CABINET_FRONT_Y_M + CABINET_BACK_Y_M) / 2.0,
     CABINET_BOTTOM_Z_M], dtype=np.float64)
# 灰色顶面墙板：顶面比端口开口高 1.5 mm，端口嵌在板内。
CABINET_PANEL_THICKNESS_M = 0.003
CABINET_PANEL_TOP_Z_M = CABINET_TOP_Z_M
CABINET_PANEL_CENTER_Z_M = CABINET_PANEL_TOP_Z_M - CABINET_PANEL_THICKNESS_M / 2.0
CABINET_PORT_OPENING_Z_M = CABINET_PANEL_TOP_Z_M - 0.0015
CABINET_PORT_RECESS_M = CABINET_PANEL_TOP_Z_M - CABINET_PORT_OPENING_Z_M
CABINET_PORT_COLUMNS = 3
CABINET_PORT_ROWS = 4
CABINET_PORT_PITCH_X_M = 0.028
CABINET_PORT_PITCH_Y_M = 0.024
CABINET_PORT_CENTER_Y_M = (CABINET_FRONT_Y_M + CABINET_BACK_Y_M) / 2.0
CABINET_PORT_CENTER_X_M = CABINET_CENTER_X_M
# 端口局部 +Z 即世界 +Z（开口朝上），不需要旋转。
CABINET_PORT_QUAT = (1.0, 0.0, 0.0, 0.0)
CABINET_PORT_NAMES = tuple(
    f"cabinet_port_r{row}_c{col}"
    for row in range(CABINET_PORT_ROWS)
    for col in range(CABINET_PORT_COLUMNS)
)

def _transform(position, yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    transform = np.eye(4)
    transform[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    transform[:3, 3] = np.asarray(position, dtype=np.float64)
    return transform


# T_WORLD_BASE：把 Base 系坐标变换到 world。
T_WORLD_BASE = _transform((0.0, 0.0, TABLE_TOP_Z_M), BASE_YAW_RAD)

# 由 Base 名义位置反算世界位置，避免两处常数不一致。
MODULE_NOMINAL_WORLD_M = (T_WORLD_BASE @ np.array(
    [*MODULE_NOMINAL_BASE_POS_M, 1.0], dtype=np.float64))[:3]

# 相机视野中心对准模块本体中心。实测这比对准“本体+拉环整体中心”更稳：
# 后者让拉环完全进入视场，但 180° 端别歧义会把 135°/225° 的帧定反；
# 本体中心视场会裁掉拉环末端约 9 mm，但 8/8 个 yaw 都能定位。
# 完整模块 + 孔由 visualize.render_cell_overview() 的自由相机单独展示。
CAMERA_LOOKAT_BASE_M = MODULE_NOMINAL_BASE_POS_M.copy()
CAMERA_WORLD_XY_M = MODULE_NOMINAL_WORLD_M.copy()

# 相机固定在世界中，MuJoCo 相机坐标系（+Z 向后，向下看 -Z）。
T_WORLD_CAMERA = _transform(
    (CAMERA_WORLD_XY_M[0], CAMERA_WORLD_XY_M[1], TABLE_TOP_Z_M + CAMERA_HEIGHT_M),
    0.0,
)

# 标准光学坐标系（+Z 向前，+Y 向下）到 MuJoCo 相机坐标系的变换。
T_CAMERA_OPTICAL = np.diag([1.0, -1.0, -1.0, 1.0])

# RGBDFrame 使用的 T_base_camera：相机光学系 -> Base。
T_BASE_CAMERA = np.linalg.inv(T_WORLD_BASE) @ T_WORLD_CAMERA @ T_CAMERA_OPTICAL

# 名义模块在 Base 系中的位姿；随机化在此基础上叠加 yaw/xy。
T_BASE_PART_NOMINAL = np.eye(4)
T_BASE_PART_NOMINAL[:3, 3] = MODULE_NOMINAL_BASE_POS_M

# Hand-E 代理：TCP 在夹爪指尖边参考处，+Z 向下、+Y 指向本体侧。
HANDLE_OPEN_WIDTH_M = 0.046
HANDLE_FINGER_THICKNESS_M = 0.010
HANDLE_FINGER_LENGTH_M = 0.030
HANDLE_FINGER_DEPTH_M = 0.030
HANDLE_EDGE_OFFSET_M = 0.0078  # TCP -> 指边，沿 +Y 的反方向。
HANDLE_TCP_TOOL0_Z_M = 0.050  # 代理 TCP 到 tool0 的安装距离（tool0 在 TCP 上方）。

# 模块/孔/相机在场景中的固定名称，避免各模块各自拼字符串。
MODULE_BODY_NAME = "module"
TABLE_GEOM_NAME = "cad_cell_table"
CAMERA_NAME = "scan_camera"
TCP_SITE_NAME = "tcp_proxy"
FINGER_JOINTS = ("hande_finger_1", "hande_finger_2")
HOME_ARM_JOINTS = (0.0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0)

ARM_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
