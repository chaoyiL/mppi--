"""生成 ``mujoco_sim/cad_cell/scene.xml``：UR5 + Hand-E 代理 + 模块 + 台面/机柜 + 俯视相机。

生成方式
--------
以现有 :data:`mujoco_sim.models.ur5.scene.xml` 为唯一机器人来源，用
:mod:`xml.etree.ElementTree` 做结构修改，不手写整份 UR5 MJCF：

1. 删除 ``tool0`` 下的 ``robotiq``/``xense_1``/``xense_2`` 子树，保留 ``tool0``
   body 与 site；删除对应的 ``xense_opening`` 执行器和 ``xense_symmetry``
   equality；删除旧 ``hole`` 外观（由新机柜接入口矩阵取代）。
2. 保留 J1-J6 position 执行器、原 ``option``（timestep/integrator）、地面、
   底座台子、``tcp_actual`` mocap 和原有接触排除。
3. 在 ``tool0`` 下增加 ``hande_proxy`` 与两片平行指；增加 ``module``
   （freejoint）、``cad_cabinet``（3×4 接入口矩阵）、``cad_cell_table``
   和 ``scan_camera``。
4. 把所有 UR5 网格路径改写为从 ``cad_cell/scene.xml`` 可解析的
   ``../models/ur5/assets/...``，不复制、不覆盖 UR5 资产。
5. 重新编译模型并写出与 ``nq`` 匹配的 ``home`` keyframe，最后用
   :meth:`mujoco.MjModel.from_xml_path` 再加载一次做校验。
6. 显式压低光照：方向光 diffuse=0.4、specular=0，headlight
   ambient=0.3、diffuse=0.4、specular=0；避免浅色台面/本体过曝后
   green tab 的色边丢失。相机位置/朝向直接取 ``constants.T_WORLD_CAMERA``
   （缺省对准模块本体中心；完整单元总览由自由相机另做）。

坐标与单位
----------
全部使用米、弧度（MJCF ``compiler angle="radian"``）。世界系与现有 UR5 场景
一致：``base_link`` 在 ``(0, 0, 0.025) m``，绕 +Z 转 +45°；台面顶面
``z=0.025 m``。模块名义位姿为 ``T_WORLD_BASE @ T_BASE_PART_NOMINAL``，
即 part 系 x/y 轴与 Base 对齐、底面在台面上方。

Hand-E 代理几何/符号约定
------------------------
``hande_proxy`` body 挂在 ``tool0`` 下，沿 tool0 局部 +Z 平移
``HANDLE_TCP_TOOL0_Z_M=0.050 m``；body 原点即代理 TCP（site ``tcp_proxy``）。
TCP 局部 +Z 指向 tool0 外侧（名义姿态下向下），+Y 指向模块本体侧。两指：

- 闭合方向为 TCP 局部 X；指厚 10 mm（X）、宽 30 mm（Y）、长 30 mm（Z）。
- 指前缘在 ``y=-HANDLE_EDGE_OFFSET_M=-7.8 mm``，沿 +Y 延伸 30 mm；
  沿 Z 从 TCP 平面向上延伸 30 mm（``z∈[-30, 0] mm``），避免 TCP 位于
  模块顶面时指尖穿入台面。
- 全开时两指内表面 ``x=±23 mm``（开口 46 mm）；每指中心
  ``x=±28 mm``。``hande_finger_1`` 的 slide 轴为 body 局部 ``+X``，
  ``hande_finger_2`` 绕 Z 转 180° 后使用局部 ``-X``，因此两指 XML 轴相反；
  equality ``hande_symmetry`` 的 ``polycoef="0 -1 0 0 0"`` 强制
  ``q2=-q1``，执行器只驱动 ``q1``：``q1>0`` 时两指同时向内闭合。
- ``hande_opening`` 目标 0 为全开，0.014 m 时内表面 ``x=±9 mm``，夹住
  18 mm 宽的模块本体。

模块质量/惯量/摩擦假设
----------------------
模块本体 + 绿色 tab 为 18×78×10.5 mm 与 18×45×10.5 mm 两个 box（tab 在
part 系 ``y∈[-84, -39] mm``）。假设等效密度约 1290 kg/m³（工程塑料/金属
混合的粗略值），总质量 30 g；惯量按两个均匀 box 绕合成质心计算，质心
``(0, -22.5, 5.25) mm``，主惯量
``(3.8098e-5, 1.0856e-6, 3.8632e-5) kg·m²``。指块按 9 g、均匀 box 估算。
动摩擦系数取 1.0（指面/模块）和 0.8（台面/模块），``condim=4``（法向 +
两个切向 + 扭转），滑动/滚动摩擦系数 0.005/0.0001。这些是未经实测的
代理参数，只用于离线场景，不代表生产 Hand-E 或模块的真实动力学。

MuJoCo 相机 ``fovy`` 的单位是**度**（``mjModel.cam_fovy`` 也以度返回），
不受 ``compiler angle="radian"`` 影响；``constants.FOVY_RAD`` 是弧度，
写入 XML 时显式换算为度。相机位于 ``constants.T_WORLD_CAMERA``，光轴
沿世界 -Z，输出 1200×1200。
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from . import constants

SOURCE_SCENE_PATH = constants.MUJOCO_SIM_DIR / "models" / "ur5" / "scene.xml"

HOME_ARM_RAD = (0.0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0)

# 模块几何与质量假设（part 系：body bbox x/y 中心、底面 z=0）。
MODULE_BODY_SIZE_M = (0.018, 0.078, 0.0105)
MODULE_TAB_SIZE_M = (0.018, 0.045, 0.0105)
MODULE_BODY_CENTER_M = (0.0, 0.0, 0.00525)
MODULE_TAB_CENTER_M = (0.0, -0.0615, 0.00525)
MODULE_MASS_KG = 0.030

FINGER_MASS_KG = 0.009  # 10×30×30 mm 铝/塑料指块的粗略质量。
FINGER_FRICTION = "1.0 0.005 0.0001"
MODULE_FRICTION = "1.0 0.005 0.0001"
TABLE_FRICTION = "0.8 0.005 0.0001"

HAND_E_JOINT_RANGE_M = constants.HANDLE_OPEN_WIDTH_M / 2.0  # 0.023 m
HAND_E_ACTUATOR_KP = 1000.0
HAND_E_ACTUATOR_KV = 20.0
HAND_E_MAX_FORCE_N = 50.0

TABLE_HALF_SIZE_M = (0.5, 0.5)  # MJCF plane size 是半尺寸，即 1.0×1.0 m。
GEO_MARGIN_M = 0.0


def _numbers(values) -> str:
    """把数值序列写成 MuJoCo 可解析的空白分隔字符串。"""
    return " ".join(f"{float(value):.12g}" for value in values)


def _quat_from_matrix(rotation: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> MuJoCo ``(w, x, y, z)`` 单位四元数。"""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"期望 3×3 旋转矩阵，实际 {matrix.shape}")
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = np.array([
            0.25 * scale,
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
        ])
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        quat = np.array([
            (matrix[2, 1] - matrix[1, 2]) / scale,
            0.25 * scale,
            (matrix[0, 1] + matrix[1, 0]) / scale,
            (matrix[0, 2] + matrix[2, 0]) / scale,
        ])
    elif matrix[1, 1] > matrix[2, 2]:
        scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        quat = np.array([
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[0, 1] + matrix[1, 0]) / scale,
            0.25 * scale,
            (matrix[1, 2] + matrix[2, 1]) / scale,
        ])
    else:
        scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        quat = np.array([
            (matrix[1, 0] - matrix[0, 1]) / scale,
            (matrix[0, 2] + matrix[2, 0]) / scale,
            (matrix[1, 2] + matrix[2, 1]) / scale,
            0.25 * scale,
        ])
    return quat / np.linalg.norm(quat)


def _box_inertia(mass: float, size: tuple[float, float, float]) -> np.ndarray:
    """均匀 box 绕自身质心的主惯量；``size`` 为全尺寸（m）。"""
    x, y, z = (float(value) for value in size)
    return mass / 12.0 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])


def _module_inertial() -> tuple[np.ndarray, np.ndarray]:
    """两个均匀 box 的合成质心与绕质心的主惯量（part 系）。"""
    volumes = (
        MODULE_BODY_SIZE_M[0] * MODULE_BODY_SIZE_M[1] * MODULE_BODY_SIZE_M[2],
        MODULE_TAB_SIZE_M[0] * MODULE_TAB_SIZE_M[1] * MODULE_TAB_SIZE_M[2],
    )
    total_volume = sum(volumes)
    masses = [MODULE_MASS_KG * volume / total_volume for volume in volumes]
    centers = [np.array(MODULE_BODY_CENTER_M), np.array(MODULE_TAB_CENTER_M)]
    center = sum(mass * pos for mass, pos in zip(masses, centers)) / MODULE_MASS_KG
    inertia = np.zeros(3)
    for mass, pos, size in zip(masses, centers, (MODULE_BODY_SIZE_M, MODULE_TAB_SIZE_M)):
        offset = pos - center
        inertia += _box_inertia(mass, size)
        inertia[0] += mass * (offset[1] ** 2 + offset[2] ** 2)
        inertia[1] += mass * (offset[0] ** 2 + offset[2] ** 2)
        inertia[2] += mass * (offset[0] ** 2 + offset[1] ** 2)
    return center, inertia


def _find_body(root: ET.Element, name: str) -> ET.Element:
    for body in root.iter("body"):
        if body.get("name") == name:
            return body
    raise RuntimeError(f"源场景中缺少 body {name!r}")


def _remove_body(root: ET.Element, name: str) -> None:
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "body" and child.get("name") == name:
                parent.remove(child)
                return
    raise RuntimeError(f"源场景中缺少待删除的 body {name!r}")


def _rewrite_asset_paths(root: ET.Element) -> None:
    """把保留下来的资产路径改为相对目标 scene.xml 的路径。"""
    asset = root.find("asset")
    if asset is None:
        raise RuntimeError("源场景缺少 <asset>")
    target_dir = constants.SCENE_PATH.parent
    for mesh in asset.findall("mesh"):
        filename = mesh.get("file")
        if not filename:
            raise RuntimeError(f"mesh {mesh.get('name')!r} 缺少 file 属性")
        source = (SOURCE_SCENE_PATH.parent / filename).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"UR5 资产不存在：{source}")
        relative = os.path.relpath(source, target_dir).replace(os.sep, "/")
        mesh.set("file", relative)


def _prune_unused_meshes(root: ET.Element) -> None:
    """删除已无 geom 引用的 mesh，避免加载 Robotiq/XENSE/旧孔网格。"""
    used = {
        geom.get("mesh")
        for geom in root.iter("geom")
        if geom.get("mesh")
    }
    asset = root.find("asset")
    if asset is None:
        raise RuntimeError("源场景缺少 <asset>")
    for mesh in list(asset.findall("mesh")):
        if mesh.get("name") not in used:
            asset.remove(mesh)


def _add_assets(root: ET.Element) -> None:
    asset = root.find("asset")
    if asset is None:
        raise RuntimeError("源场景缺少 <asset>")
    for name, filename in (
        ("module_body_mesh", "assets/module_body.stl"),
        ("module_tab_mesh", "assets/module_tab.stl"),
        ("cabinet_port_mesh", "assets/hole.stl"),
    ):
        path = constants.SCENE_PATH.parent / filename
        if not path.is_file():
            raise FileNotFoundError(f"cad_cell 资产不存在：{path}")
        ET.SubElement(asset, "mesh", name=name, file=filename)

    materials = (
        ("table_material", "0.42 0.42 0.40 1"),
        ("module_body_material", "0.72 0.74 0.77 1"),
        ("module_tab_material", "0.22 0.66 0.22 1"),
        ("hole_material", "0.32 0.33 0.36 1"),
        ("cabinet_material", "0.48 0.50 0.53 1"),
        ("cabinet_inner_material", "0.02 0.02 0.025 1"),
        ("hande_material", "0.18 0.18 0.20 1"),
    )
    for name, rgba in materials:
        ET.SubElement(asset, "material", name=name, rgba=rgba)


def _add_hande(root: ET.Element) -> None:
    tool0 = _find_body(root, "tool0")
    proxy = ET.SubElement(
        tool0,
        "body",
        name="hande_proxy",
        pos=_numbers((0.0, 0.0, constants.HANDLE_TCP_TOOL0_Z_M)),
    )
    ET.SubElement(proxy, "site", name=constants.TCP_SITE_NAME, size="0.006", rgba="0.1 0.8 0.3 1")

    half_center = (
        constants.HANDLE_OPEN_WIDTH_M / 2.0
        + constants.HANDLE_FINGER_THICKNESS_M / 2.0
    )
    y_center = (
        -constants.HANDLE_EDGE_OFFSET_M
        + constants.HANDLE_FINGER_DEPTH_M / 2.0
    )
    z_center = -constants.HANDLE_FINGER_LENGTH_M / 2.0
    half_size = (
        constants.HANDLE_FINGER_THICKNESS_M / 2.0,
        constants.HANDLE_FINGER_DEPTH_M / 2.0,
        constants.HANDLE_FINGER_LENGTH_M / 2.0,
    )
    inertia = _box_inertia(FINGER_MASS_KG, (
        constants.HANDLE_FINGER_THICKNESS_M,
        constants.HANDLE_FINGER_DEPTH_M,
        constants.HANDLE_FINGER_LENGTH_M,
    ))

    # finger_2 的 body 绕 Z 转 180°，因此其局部 -X 指向 TCP +X；
    # 这样 q2=-q1 时 finger_2 也向 TCP 内部移动，同时两指局部的关节轴相反。
    fingers = (
        (1, -half_center, "1 0 0", None, f"0 {HAND_E_JOINT_RANGE_M:.12g}"),
        (2, half_center, "-1 0 0", "0 0 0 1", f"-{HAND_E_JOINT_RANGE_M:.12g} 0"),
    )
    for index, x_center, axis, quat, joint_range in fingers:
        body = ET.SubElement(
            proxy,
            "body",
            name=f"hande_finger_{index}",
            pos=_numbers((x_center, y_center, z_center)),
            **({"quat": quat} if quat is not None else {}),
        )
        ET.SubElement(
            body,
            "joint",
            name=f"hande_finger_{index}",
            type="slide",
            axis=axis,
            range=joint_range,
            damping="1",
            armature="0.01",
        )
        ET.SubElement(
            body,
            "inertial",
            pos="0 0 0",
            mass=_numbers((FINGER_MASS_KG,)),
            diaginertia=_numbers(inertia),
        )
        ET.SubElement(
            body,
            "geom",
            name=f"hande_finger_{index}_visual",
            type="box",
            size=_numbers(half_size),
            pos="0 0 0",
            material="hande_material",
            contype="0",
            conaffinity="0",
            group="2",
            density="0",
        )
        ET.SubElement(
            body,
            "geom",
            name=f"hande_finger_{index}_collision",
            type="box",
            size=_numbers(half_size),
            pos="0 0 0",
            contype="1",
            conaffinity="1",
            group="3",
            condim="4",
            friction=FINGER_FRICTION,
            solref="0.004 1",
            density="0",
        )

    equality = root.find("equality")
    if equality is None:
        equality = ET.Element("equality")
        # equality 必须位于 worldbody 之后；放在 actuator 之前保持 MJCF 常规顺序。
        actuator = root.find("actuator")
        if actuator is None:
            raise RuntimeError("源场景缺少 <actuator>")
        root.insert(list(root).index(actuator), equality)
    ET.SubElement(
        equality,
        "joint",
        joint1="hande_finger_1",
        joint2="hande_finger_2",
        polycoef="0 -1 0 0 0",
        name="hande_symmetry",
    )

    actuator = root.find("actuator")
    if actuator is None:
        raise RuntimeError("源场景缺少 <actuator>")
    ET.SubElement(
        actuator,
        "position",
        name="hande_opening",
        joint="hande_finger_1",
        kp=_numbers((HAND_E_ACTUATOR_KP,)),
        kv=_numbers((HAND_E_ACTUATOR_KV,)),
        ctrlrange=f"0 {HAND_E_JOINT_RANGE_M:.12g}",
        forcerange=f"-{HAND_E_MAX_FORCE_N:.12g} {HAND_E_MAX_FORCE_N:.12g}",
    )


def _add_world_objects(root: ET.Element) -> None:
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("源场景缺少 <worldbody>")

    # 台面：1×1 m 平面，顶面与机器人底座台子顶面共面于 z=0.025 m。
    # 台面保持组 0（相机/激光都可见）。
    ET.SubElement(
        worldbody,
        "geom",
        name=constants.TABLE_GEOM_NAME,
        type="plane",
        size=_numbers((*TABLE_HALF_SIZE_M, 0.01)),
        pos=_numbers((0.0, 0.0, constants.TABLE_TOP_Z_M)),
        material="table_material",
        contype="1",
        conaffinity="1",
        condim="4",
        friction=TABLE_FRICTION,
        margin=_numbers((GEO_MARGIN_M,)),
    )

    # 模块：part 系与 CAD 一致；名义位姿 T_WORLD_BASE @ T_BASE_PART_NOMINAL。
    module_rotation = constants.T_WORLD_BASE[:3, :3] @ constants.T_BASE_PART_NOMINAL[:3, :3]
    module_quat = _quat_from_matrix(module_rotation)
    module = ET.SubElement(
        worldbody,
        "body",
        name=constants.MODULE_BODY_NAME,
        pos=_numbers(constants.MODULE_NOMINAL_WORLD_M),
        quat=_numbers(module_quat),
    )
    ET.SubElement(module, "freejoint", name="module_free")
    center, inertia = _module_inertial()
    ET.SubElement(
        module,
        "inertial",
        pos=_numbers(center),
        mass=_numbers((MODULE_MASS_KG,)),
        diaginertia=_numbers(inertia),
    )
    ET.SubElement(
        module,
        "geom",
        name="module_body_visual",
        type="mesh",
        mesh="module_body_mesh",
        material="module_body_material",
        contype="0",
        conaffinity="0",
        group="0",
        density="0",
    )
    ET.SubElement(
        module,
        "geom",
        name="module_tab_visual",
        type="mesh",
        mesh="module_tab_mesh",
        material="module_tab_material",
        contype="0",
        conaffinity="0",
        group="0",
        density="0",
    )
    for name, size, pos in (
        ("module_body_collision", MODULE_BODY_SIZE_M, MODULE_BODY_CENTER_M),
        ("module_tab_collision", MODULE_TAB_SIZE_M, MODULE_TAB_CENTER_M),
    ):
        ET.SubElement(
            module,
            "geom",
            name=name,
            type="box",
            size=_numbers(tuple(value / 2.0 for value in size)),
            pos=_numbers(pos),
            contype="1",
            conaffinity="1",
            group="3",
            condim="4",
            friction=MODULE_FRICTION,
            density="0",
        )

    # 顶面加载机柜：灰色柜体 + 顶面墙板 + 3×4 接入口矩阵。
    # 端口开口朝 +Z（朝上），从顶面嵌入柜体；顶面墙板填充到端口边界。
    cabinet = ET.SubElement(
        worldbody,
        "body",
        name=constants.CABINET_BODY_NAME,
        pos=_numbers(constants.CABINET_POSITION_WORLD_M),
    )
    half_w = constants.CABINET_WIDTH_M / 2.0
    half_d = constants.CABINET_DEPTH_M / 2.0
    half_h = (constants.CABINET_TOP_Z_M - constants.CABINET_BOTTOM_Z_M) / 2.0
    wall_geoms = (
        ("cabinet_back", (half_w, 0.001, half_h), (0.0, -half_d + 0.001, half_h)),
        ("cabinet_front", (half_w, 0.001, half_h), (0.0, half_d - 0.001, half_h)),
        ("cabinet_left", (0.001, half_d, half_h), (-half_w + 0.001, 0.0, half_h)),
        ("cabinet_right", (0.001, half_d, half_h), (half_w - 0.001, 0.0, half_h)),
        ("cabinet_bottom", (half_w, half_d, 0.001), (0.0, 0.0, 0.001)),
    )
    for name, half_size, center in wall_geoms:
        ET.SubElement(
            cabinet,
            "geom",
            name=name,
            type="box",
            size=_numbers(half_size),
            pos=_numbers(center),
            material="cabinet_material",
            contype="0",
            conaffinity="0",
            group="0",
            density="0",
        )

    # 灰色顶面墙板：外框 + 横/纵筋，留出 12 个 18.5×9 mm 的矩形开口。
    panel_half = constants.CABINET_PANEL_THICKNESS_M / 2.0
    panel_z = (constants.CABINET_PANEL_CENTER_Z_M
               - constants.CABINET_POSITION_WORLD_M[2])
    port_half_x = 0.00925
    port_half_y = 0.0045
    port_xs = [(col - (constants.CABINET_PORT_COLUMNS - 1) / 2.0)
               * constants.CABINET_PORT_PITCH_X_M
               for col in range(constants.CABINET_PORT_COLUMNS)]
    port_ys = [(row - (constants.CABINET_PORT_ROWS - 1) / 2.0)
               * constants.CABINET_PORT_PITCH_Y_M
               for row in range(constants.CABINET_PORT_ROWS)]
    port_x0 = port_xs[0] - port_half_x
    port_x1 = port_xs[-1] + port_half_x
    port_y0 = port_ys[0] - port_half_y
    port_y1 = port_ys[-1] + port_half_y
    panel_geoms = [
        ("cabinet_top_back", (half_w, (port_y0 + half_d) / 2.0, panel_half),
         (0.0, (-half_d + port_y0) / 2.0, panel_z)),
        ("cabinet_top_front", (half_w, (half_d - port_y1) / 2.0, panel_half),
         (0.0, (port_y1 + half_d) / 2.0, panel_z)),
        ("cabinet_top_left", ((port_x0 + half_w) / 2.0, (port_y1 - port_y0) / 2.0,
                              panel_half),
         ((-half_w + port_x0) / 2.0, 0.0, panel_z)),
        ("cabinet_top_right", ((half_w - port_x1) / 2.0, (port_y1 - port_y0) / 2.0,
                               panel_half),
         ((port_x1 + half_w) / 2.0, 0.0, panel_z)),
    ]
    for row in range(1, constants.CABINET_PORT_ROWS):
        y0 = port_ys[row - 1] + port_half_y
        y1 = port_ys[row] - port_half_y
        panel_geoms.append((
            f"cabinet_top_row_{row - 1}",
            ((port_x1 - port_x0) / 2.0, (y1 - y0) / 2.0, panel_half),
            (0.0, (y0 + y1) / 2.0, panel_z),
        ))
    # 纵向筋按端口行拆段，避免与横向筋在行列交叉处重叠（重叠会在
    # 共面顶面上产生 z-fighting，显示成白色十字）。
    for col in range(1, constants.CABINET_PORT_COLUMNS):
        x0 = port_xs[col - 1] + port_half_x
        x1 = port_xs[col] - port_half_x
        for row in range(constants.CABINET_PORT_ROWS):
            y0 = port_ys[row] - port_half_y
            y1 = port_ys[row] + port_half_y
            panel_geoms.append((
                f"cabinet_top_col_{col - 1}_r{row}",
                ((x1 - x0) / 2.0, (y1 - y0) / 2.0, panel_half),
                ((x0 + x1) / 2.0, (y0 + y1) / 2.0, panel_z),
            ))
    for name, half_size, center in panel_geoms:
        ET.SubElement(
            cabinet,
            "geom",
            name=name,
            type="box",
            size=_numbers(half_size),
            pos=_numbers(center),
            material="cabinet_material",
            contype="0",
            conaffinity="0",
            group="0",
            density="0",
        )

    # 端口竖直嵌入顶面墙板：局部 +Z 就是世界 +Z，开口朝上。
    port_z = (constants.CABINET_PORT_OPENING_Z_M
              - constants.CABINET_POSITION_WORLD_M[2] - 0.060)
    for row in range(constants.CABINET_PORT_ROWS):
        for col in range(constants.CABINET_PORT_COLUMNS):
            ET.SubElement(
                cabinet,
                "geom",
                name=f"cabinet_port_r{row}_c{col}",
                type="mesh",
                mesh="cabinet_port_mesh",
                material="hole_material",
                pos=_numbers((port_xs[col], port_ys[row], port_z)),
                quat=_numbers(constants.CABINET_PORT_QUAT),
                contype="0",
                conaffinity="0",
                group="0",
                density="0",
            )

    # 固定俯视相机；MuJoCo camera fovy 单位为度，因此把常量弧度换算为度。
    camera_position = constants.T_WORLD_CAMERA[:3, 3]
    camera_quat = _quat_from_matrix(constants.T_WORLD_CAMERA[:3, :3])
    ET.SubElement(
        worldbody,
        "camera",
        name=constants.CAMERA_NAME,
        pos=_numbers(camera_position),
        quat=_numbers(camera_quat),
        fovy=_numbers((math.degrees(constants.FOVY_RAD),)),
    )


def _update_lighting(root: ET.Element) -> None:
    """降低默认光照，避免 1200×1200 渲染把浅色台面/本体打成纯白。

    这些值来自视觉冒烟：过曝会让绿色 tab 与灰色本体的色边不可分，CAD
    target 因此无法被定位。方向光与 headlight 都显式关闭镜面项。
    """
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("源场景缺少 <worldbody>")
    lights = worldbody.findall("light")
    if not lights:
        raise RuntimeError("源场景缺少 <light>")
    for light in lights:
        light.set("diffuse", "0.4 0.4 0.4")
        light.set("specular", "0 0 0")

    visual = root.find("visual")
    if visual is None:
        raise RuntimeError("源场景缺少 <visual>")
    headlight = visual.find("headlight")
    if headlight is None:
        raise RuntimeError("源场景缺少 <visual><headlight>")
    headlight.set("ambient", "0.3 0.3 0.3")
    headlight.set("diffuse", "0.4 0.4 0.4")
    headlight.set("specular", "0 0 0")


def _update_visual(root: ET.Element) -> None:
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_visual = visual.find("global")
    if global_visual is None:
        global_visual = ET.Element("global")
        visual.insert(0, global_visual)
    global_visual.set("offwidth", str(constants.FRAME_WIDTH))
    global_visual.set("offheight", str(constants.FRAME_HEIGHT))


def _strip_gripper_and_stale_parts(root: ET.Element) -> None:
    _remove_body(root, "robotiq")  # 同时移除其下的 xense_1/xense_2 子树。
    _remove_body(root, "hole")  # 旧的单孔外观由 3×4 接入口机柜取代。

    equality = root.find("equality")
    if equality is not None:
        for joint in list(equality.findall("joint")):
            names = {joint.get("joint1"), joint.get("joint2")}
            if names & {"xense_slide_1", "xense_slide_2"}:
                equality.remove(joint)

    actuator = root.find("actuator")
    if actuator is None:
        raise RuntimeError("源场景缺少 <actuator>")
    for child in list(actuator):
        if child.get("name") == "xense_opening" or child.get("joint") in {
            "xense_slide_1",
            "xense_slide_2",
        }:
            actuator.remove(child)

    for keyframe in list(root.findall("keyframe")):
        root.remove(keyframe)


def _compile_and_add_keyframe(root: ET.Element) -> mujoco.MjModel:
    """先编译确定 qpos 地址，再写入与 nq 匹配的 home keyframe。"""
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(constants.SCENE_PATH, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(constants.SCENE_PATH))

    qpos = np.array(model.qpos0, dtype=np.float64, copy=True)
    for index, joint_name in enumerate(constants.ARM_JOINTS):
        qpos[int(model.jnt_qposadr[model.joint(joint_name).id])] = HOME_ARM_RAD[index]
    control = np.zeros(model.nu, dtype=np.float64)
    for index, joint_name in enumerate(constants.ARM_JOINTS):
        actuator_id = model.actuator(f"J{index + 1}").id
        control[actuator_id] = HOME_ARM_RAD[index]
    control[model.actuator("hande_opening").id] = 0.0

    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(
        keyframe,
        "key",
        name="home",
        qpos=_numbers(qpos),
        ctrl=_numbers(control),
    )
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(constants.SCENE_PATH, encoding="utf-8", xml_declaration=True)
    return mujoco.MjModel.from_xml_path(str(constants.SCENE_PATH))


def _validate(model: mujoco.MjModel) -> None:
    expected_nq = len(constants.ARM_JOINTS) + len(constants.FINGER_JOINTS) + 7
    if model.nq != expected_nq:
        raise RuntimeError(f"场景 nq={model.nq}，期望 {expected_nq}（6 UR + 2 指 + 7 freejoint）")
    if model.nu != len(constants.ARM_JOINTS) + 1:
        raise RuntimeError(f"场景 nu={model.nu}，期望 7（J1-J6 + hande_opening）")
    if model.nkey != 1 or model.key_qpos.shape[1] != model.nq:
        raise RuntimeError("home keyframe 的 qpos 长度与 nq 不匹配")
    if model.key_ctrl.shape[1] != model.nu:
        raise RuntimeError("home keyframe 的 ctrl 长度与 nu 不匹配")
    for name in ("robotiq", "xense_1", "xense_2"):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) != -1:
            raise RuntimeError(f"场景仍包含已删除的 body {name!r}")
    for name in ("tool0", "hande_proxy", "hande_finger_1", "hande_finger_2",
                 constants.MODULE_BODY_NAME, constants.CABINET_BODY_NAME):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) == -1:
            raise RuntimeError(f"场景缺少 body {name!r}")
    for name in (constants.TCP_SITE_NAME, "tool0"):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) == -1:
            raise RuntimeError(f"场景缺少 site {name!r}")
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, constants.CAMERA_NAME) == -1:
        raise RuntimeError(f"场景缺少相机 {constants.CAMERA_NAME!r}")
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, constants.TABLE_GEOM_NAME) == -1:
        raise RuntimeError(f"场景缺少台面 {constants.TABLE_GEOM_NAME!r}")
    missing = [name for name in constants.CABINET_PORT_NAMES
               if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) == -1]
    if missing:
        raise RuntimeError(f"场景缺少接入口 geom：{missing}")


def build() -> Path:
    """生成、编译并写入 ``cad_cell/scene.xml``，返回输出路径。"""
    if not SOURCE_SCENE_PATH.is_file():
        raise FileNotFoundError(f"UR5 源场景不存在：{SOURCE_SCENE_PATH}")
    tree = ET.parse(SOURCE_SCENE_PATH)
    root = tree.getroot()
    root.set("model", "cad_cell")
    compiler = root.find("compiler")
    if compiler is None:
        raise RuntimeError("源场景缺少 <compiler>")
    compiler.set("angle", "radian")  # 原场景即 radian；显式保留，避免继承默认度。

    _strip_gripper_and_stale_parts(root)
    _prune_unused_meshes(root)
    _rewrite_asset_paths(root)
    _add_assets(root)
    _add_hande(root)
    _add_world_objects(root)
    _update_lighting(root)
    _update_visual(root)

    model = _compile_and_add_keyframe(root)
    _validate(model)
    return constants.SCENE_PATH


if __name__ == "__main__":
    print(build())
