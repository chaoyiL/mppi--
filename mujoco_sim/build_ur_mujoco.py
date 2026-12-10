"""从固定的 UR5 参数和网格生成 models/ur5/ur5.urdf 与 scene.xml。"""

import argparse
import math
from pathlib import Path
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh
import yaml

from ur_control import RobotConfig


REVISION = "39242984dc8d1fff9584c922c17c69c58df3591d"
SOURCE = f"https://raw.githubusercontent.com/UniversalRobots/Universal_Robots_ROS2_Description/{REVISION}/"
ROOT = Path(__file__).resolve().parent / "models"
DESTINATION = ROOT / "ur5"
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/local/ur.json"
PARTS = ("shoulder", "upper_arm", "forearm", "wrist_1", "wrist_2", "wrist_3")
JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
HOME = (0, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0)
PLATFORM_SIZE_M = (0.25, 0.25, 0.025)
BASE_YAW_RAD = math.pi / 4  # 相对固定台子绕 +Z 旋转，俯视逆时针 +45°。
# HOLE 原点在世界坐标系中的位置，单位 m。
HOLE_POSITION_WORLD_M = (12 * 25 / 1000, -18 * 25 / 1000, 0)
HOLE_ROLL_RAD = math.pi  # 绕 HOLE 自身原点的局部 +X 轴旋转 180°。
HOLE_LOCAL_Z_RAD = math.pi  # 在上述姿态上，再绕旋转后的局部 +Z 轴旋转 180°。
XENSE_OFFSET_Y_M = 0.0248
XENSE_OFFSET_Z_M = 0.17455
# T_SHELL_SURFACE：坐标轴同向，接触面原点在外壳坐标系中的平移，单位 m。
TACT_SURFACE_OFFSET_M = (0, 0.00120, -0.01752)
# 触觉相机位于凝胶接触面后方，朝两指之间观察。正交 fovy 单位为 m。
TACTILE_CAMERA_DISTANCE_M = 0.010
TACTILE_CAMERA_FOVY_M = 0.02914
# 仅供预览模型编译的均匀包围盒近似；不是传感器实测质量/惯量。
XENSE_PREVIEW_MASS_KG = 0.1


class ModelLoader(yaml.SafeLoader):
    pass


ModelLoader.add_constructor("!degrees", lambda loader, node: math.radians(float(loader.construct_scalar(node))))


def numbers(values):
    return " ".join(f"{float(v):.12g}" for v in values)


def download(relative):
    path = ROOT / "ur_official" / relative
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE + relative, timeout=60) as response:
            data = response.read()
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(path)
    return path


def read_config(name):
    return yaml.load(download(f"config/ur5/{name}.yaml").read_text(), Loader=ModelLoader)


def write_xml(root, path):
    ET.indent(root, space="  ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def origin(parent, xyz=(0, 0, 0), rpy=(0, 0, 0)):
    ET.SubElement(parent, "origin", xyz=numbers(xyz), rpy=numbers(rpy))


def fixed_joint(robot, name, parent, child, xyz=(0, 0, 0), rpy=(0, 0, 0)):
    link = ET.SubElement(robot, "link", name=child)
    joint = ET.SubElement(robot, "joint", name=name, type="fixed")
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    origin(joint, xyz=xyz, rpy=rpy)
    return link


def build(ur_config: RobotConfig):
    """生成模型；夹爪安装角取 UR 期望 TCP 的 rz（rad），要求 rx=ry=0。"""
    tcp = ur_config.expected_tcp_m_rad
    if tcp is None:
        raise ValueError("生成夹爪模型需要 UR 配置提供 expected_tcp_m_rad")
    if tcp[3] != 0 or tcp[4] != 0:
        raise ValueError("夹爪安装仅支持绕 Z 轴旋转，expected_tcp_m_rad 的 rx、ry 必须为 0")
    gripper_yaw_rad = tcp[5]
    destination = DESTINATION
    assets = destination / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    # 源 STL 已使用米；保留其原点和坐标轴，不做居中、缩放或姿态修正。
    # STL 面数超过 MuJoCo 解码上限，转成 OBJ 保留完整几何。
    gripper = trimesh.load_mesh(ROOT / "gripper/ROBOTIQ.STL")
    (assets / "robotiq.obj").write_text(
        trimesh.exchange.obj.export_obj(gripper, include_color=False, include_texture=False))
    xense_path = ROOT / "gripper/XENSE.STL"
    xense = trimesh.load_mesh(xense_path)
    (assets / "xense.stl").write_bytes(xense_path.read_bytes())
    for filename in ("XENSE_SHELL.STL", "TACT_SURFACE.STL"):
        (assets / filename.lower()).write_bytes((ROOT / "gripper" / filename).read_bytes())
    # HOLE 同样使用米制坐标，保留 STL 原点和朝向。
    (assets / "hole.stl").write_bytes((ROOT / "HOLE.STL").read_bytes())
    # 参数固定读取 models/ur_official/config/ur5/ 下的四个 YAML 文件。
    download("LICENSE")
    kinematics = read_config("default_kinematics")["kinematics"]
    physical = read_config("physical_parameters")
    visuals = read_config("visual_parameters")["mesh_files"]
    limits = read_config("joint_limits")["joint_limits"]

    robot = ET.Element("robot", name="ur5")
    extension = ET.SubElement(robot, "mujoco")
    ET.SubElement(extension, "compiler", discardvisual="false", fusestatic="false", strippath="false")
    offsets = physical["offsets"]
    inertia = physical["inertia_parameters"]

    # 台子固定于世界；只改变机器人安装位姿，Base 仍是机器人局部参考坐标系。
    ET.SubElement(robot, "link", name="world")
    platform_link = fixed_joint(robot, "world_platform", "world", "base_platform",
                                xyz=(0, 0, PLATFORM_SIZE_M[2] / 2))
    platform = ET.SubElement(platform_link, "visual", name="base_platform_visual")
    origin(platform)
    geometry = ET.SubElement(platform, "geometry")
    ET.SubElement(geometry, "box", size=numbers(PLATFORM_SIZE_M))
    material = ET.SubElement(platform, "material", name="base_platform_material")
    ET.SubElement(material, "color", rgba="0.55 0.58 0.62 1")
    base_link = fixed_joint(robot, "world_base", "world", "base_link",
                            xyz=(0, 0, PLATFORM_SIZE_M[2]), rpy=(0, 0, BASE_YAW_RAD))
    # 追加的局部轴旋转右乘：R_WORLD_HOLE = R_x @ R_z，安装平移不参与旋转。
    hole_rotation = (trimesh.transformations.rotation_matrix(HOLE_ROLL_RAD, (1, 0, 0))
                     @ trimesh.transformations.rotation_matrix(HOLE_LOCAL_Z_RAD, (0, 0, 1)))
    # URDF rpy 使用固定 XYZ 欧拉角，需由组合后的旋转矩阵转换。
    hole_rpy = trimesh.transformations.euler_from_matrix(hole_rotation, axes="sxyz")
    hole_link = fixed_joint(robot, "world_hole", "world", "hole",
                            xyz=HOLE_POSITION_WORLD_M, rpy=hole_rpy)
    # 固定外观模型；不以凸包封住 STL 的孔，也不添加运动自由度。
    hole_visual = ET.SubElement(hole_link, "visual", name="hole_visual")
    origin(hole_visual)
    geometry = ET.SubElement(hole_visual, "geometry")
    ET.SubElement(geometry, "mesh", filename="assets/hole.stl", scale="1 1 1")
    material = ET.SubElement(hole_visual, "material", name="hole_material")
    ET.SubElement(material, "color", rgba="0.65 0.65 0.68 1")

    for part in ("base",) + PARTS:
        link = base_link if part == "base" else ET.SubElement(robot, "link", name=part + "_link")
        if part in ("base", "shoulder"):
            xyz, rpy = (0, 0, 0), (0, 0, math.pi)
        elif part in ("upper_arm", "forearm"):
            offset = offsets["shoulder_offset" if part == "upper_arm" else "elbow_offset"]
            xyz, rpy = (0, 0, offset), (math.pi / 2, 0, -math.pi / 2)
        else:
            raw = visuals[part].get("visual_offset_xyz")
            xyz = tuple(map(float, raw.split())) if raw else (0, 0, visuals[part]["visual_offset"])
            rpy = (0, 0, 0) if part == "wrist_2" else (math.pi / 2, 0, 0)

        # DAE 场景变换烘焙进 OBJ，保留各材质分块的颜色。
        scene = trimesh.load_scene(download(visuals[part]["visual"]["mesh"]["path"]))
        for index, node in enumerate(scene.graph.nodes_geometry):
            transform, geometry_name = scene.graph[node]
            mesh = scene.geometry[geometry_name].copy()
            material = getattr(mesh.visual, "material", None)
            diffuse = getattr(material, "baseColorFactor", None)
            if diffuse is None:
                diffuse = getattr(material, "diffuse", np.array([180, 185, 190, 255]))
            color = np.asarray(diffuse, dtype=float) / 255
            mesh.apply_transform(transform)
            filename = f"{part}_{index}.obj"
            # 颜色由 URDF 材质承载，不生成 MTL 或纹理依赖。
            (assets / filename).write_text(trimesh.exchange.obj.export_obj(mesh, include_color=False, include_texture=False))
            visual = ET.SubElement(link, "visual", name=f"{part}_visual_{index}")
            origin(visual, xyz, rpy)
            geometry = ET.SubElement(visual, "geometry")
            ET.SubElement(geometry, "mesh", filename=f"assets/{filename}")
            mat = ET.SubElement(visual, "material", name=f"{part}_material_{index}")
            ET.SubElement(mat, "color", rgba=numbers(color))

        source_mesh = download(visuals[part]["collision"]["mesh"]["path"])
        collision_file = f"{part}_collision.stl"
        (assets / collision_file).write_bytes(source_mesh.read_bytes())
        collision = ET.SubElement(link, "collision", name=part + "_collision")
        origin(collision, xyz, rpy)
        geometry = ET.SubElement(collision, "geometry")
        ET.SubElement(geometry, "mesh", filename=f"assets/{collision_file}")

        if part != "base":
            inertial = ET.SubElement(link, "inertial")
            ET.SubElement(inertial, "mass", value=str(inertia[part + "_mass"]))
            cog = inertia["center_of_mass"][part + "_cog"]
            rotation = inertia["rotation"][part]
            origin(inertial, [cog[k] for k in ("x", "y", "z")],
                   [rotation[k] for k in ("roll", "pitch", "yaw")])
            ET.SubElement(inertial, "inertia", **{k: str(v) for k, v in inertia["tensor"][part].items()})

    # base_link 坐标轴对齐 UR 控制器 Base；不加入 ROS base_link 的额外 pi 旋转。
    parent = "base_link"
    for part, joint_name in zip(PARTS, JOINTS):
        child = part + "_link"
        joint = ET.SubElement(robot, "joint", name=joint_name, type="revolute")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        k = kinematics[part]
        origin(joint, [k[a] for a in ("x", "y", "z")], [k[a] for a in ("roll", "pitch", "yaw")])
        ET.SubElement(joint, "axis", xyz="0 0 1")
        limit = limits[joint_name]
        ET.SubElement(joint, "limit", lower=str(limit["min_position"]), upper=str(limit["max_position"]),
                      effort=str(limit["max_effort"]), velocity=str(limit["max_velocity"]))
        parent = child
    # 末端装配入口：夹爪原点与 tool0 重合，Z 轴安装角取 UR 配置的 TCP rz。
    # fixed_joint 的 xyz 使用米，rpy 使用弧度欧拉角。
    fixed_joint(robot, "wrist_3_flange", parent, "flange", rpy=(0, -math.pi / 2, -math.pi / 2))
    fixed_joint(robot, "flange_tool0", "flange", "tool0", rpy=(math.pi / 2, 0, math.pi / 2))
    gripper_link = fixed_joint(robot, "tool0_robotiq", "tool0", "robotiq", rpy=(0, 0, gripper_yaw_rad))
    # 整体夹爪仅用于外观显示，不添加开合自由度、碰撞体或未经测量的惯性参数。
    gripper_visual = ET.SubElement(gripper_link, "visual", name="robotiq_visual")
    origin(gripper_visual)
    geometry = ET.SubElement(gripper_visual, "geometry")
    ET.SubElement(geometry, "mesh", filename="assets/robotiq.obj", scale="1 1 1")
    material = ET.SubElement(gripper_visual, "material", name="robotiq_material")
    ET.SubElement(material, "color", rgba="0.25 0.25 0.25 1")
    for index, sign in ((1, 1), (2, -1)):
        name = f"xense_{index}"
        link = ET.SubElement(robot, "link", name=name)
        sensor_visual = ET.SubElement(link, "visual", name=f"{name}_visual")
        # STL 感测面朝 +Y；将 +Y 侧绕自身 Z 轴转 pi，使两侧感测面相向。
        # 只旋转网格与惯性，不改变滑动连杆坐标轴及 q2=-q1 的含义。
        sensor_rpy = (0, 0, math.pi if index == 1 else 0)
        origin(sensor_visual, rpy=sensor_rpy)
        geometry = ET.SubElement(sensor_visual, "geometry")
        ET.SubElement(geometry, "mesh", filename="assets/xense.stl", scale="1 1 1")
        material = ET.SubElement(sensor_visual, "material", name=f"{name}_material")
        ET.SubElement(material, "color", rgba="0.15 0.35 0.65 1")
        # 外壳沿用传感器局部姿态；MuJoCo 使用独立外壳网格的凸包进行碰撞计算。
        collision = ET.SubElement(link, "collision", name=f"{name}_collision")
        origin(collision, rpy=sensor_rpy)
        geometry = ET.SubElement(collision, "geometry")
        ET.SubElement(geometry, "mesh", filename="assets/xense_shell.stl", scale="1 1 1")
        surface_pos = np.array(TACT_SURFACE_OFFSET_M)
        if index == 1:
            surface_pos[:2] *= -1
        surface = ET.SubElement(link, "collision", name=f"{name}_surface_collision")
        origin(surface, xyz=surface_pos, rpy=sensor_rpy)
        geometry = ET.SubElement(surface, "geometry")
        ET.SubElement(geometry, "mesh", filename="assets/tact_surface.stl", scale="1 1 1")
        # MuJoCo 的运动连杆必须有正质量/惯量；当前仅做运动学预览。
        inertial = ET.SubElement(link, "inertial")
        center = xense.bounds.mean(axis=0)
        if index == 1:
            center[:2] *= -1
        origin(inertial, xyz=center, rpy=sensor_rpy)
        ET.SubElement(inertial, "mass", value=str(XENSE_PREVIEW_MASS_KG))
        dx, dy, dz = xense.extents
        scale = XENSE_PREVIEW_MASS_KG / 12
        ET.SubElement(inertial, "inertia", ixx=str(scale * (dy**2 + dz**2)),
                      iyy=str(scale * (dx**2 + dz**2)), izz=str(scale * (dx**2 + dy**2)),
                      ixy="0", ixz="0", iyz="0")
        joint = ET.SubElement(robot, "joint", name=f"xense_slide_{index}", type="prismatic")
        ET.SubElement(joint, "parent", link="robotiq")
        ET.SubElement(joint, "child", link=name)
        origin(joint, xyz=(0, sign * XENSE_OFFSET_Y_M, XENSE_OFFSET_Z_M))
        ET.SubElement(joint, "axis", xyz="0 1 0")
        # 按要求不设置行程限位；q2 = -q1，两个滑动连杆坐标系均与 robotiq 同向。
        if index == 2:
            ET.SubElement(joint, "mimic", joint="xense_slide_1", multiplier="-1", offset="0")
    urdf_path = destination / "ur5.urdf"
    write_xml(robot, urdf_path)

    compiled = mujoco.MjModel.from_xml_path(str(urdf_path))
    xml_path = destination / "scene.xml"
    mujoco.mj_saveLastXML(str(xml_path), compiled)
    scene = ET.parse(xml_path).getroot()
    # 当前 MuJoCo 将 URDF mimic 导出为一个 joint equality。
    coupling = scene.find("equality/joint[@joint1='xense_slide_2']")
    if coupling is None or coupling.get("joint2") != "xense_slide_1":
        raise RuntimeError("MuJoCo 未导出 XENSE mimic 约束，请使用支持 URDF mimic 的版本（已验证 3.13.0）")
    coupling.set("name", "xense_symmetry")
    ET.SubElement(scene, "option", timestep="0.002", integrator="implicitfast")
    ET.SubElement(scene, "statistic", center="0 0 0.45", extent="1.5")
    visual = ET.SubElement(scene, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="960", azimuth="135", elevation="-25")
    # 默认 znear=0.01 会在 extent=1.5 m 的主场景中裁掉 10 mm 处的触觉表面。
    ET.SubElement(visual, "map", znear="0.001")
    ET.SubElement(visual, "headlight", ambient="0.35 0.35 0.35", diffuse="0.65 0.65 0.65")
    asset = scene.find("asset")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", width="512", height="512",
                  rgb1="0.22 0.26 0.30", rgb2="0.30 0.34 0.38")
    ET.SubElement(asset, "material", name="floor_material", texture="grid", texrepeat="6 6", texuniform="true")
    world = scene.find("worldbody")
    ET.SubElement(world, "light", pos="0 -1 3", dir="0 0 -1", directional="true")
    ET.SubElement(world, "geom", name="floor", type="plane", size="2 2 0.1", pos="0 0 -0.002", material="floor_material")
    tool0 = world.find(".//body[@name='tool0']")
    ET.SubElement(tool0, "site", name="tool0", size="0.009", rgba="0.1 0.8 0.3 1")
    for index, sign in ((1, 1), (2, -1)):
        sensor = world.find(f".//body[@name='xense_{index}']")
        if sensor is None:
            raise RuntimeError(f"生成的场景缺少 xense_{index} body")
        surface_pos = np.array(TACT_SURFACE_OFFSET_M)
        if index == 1:
            surface_pos[:2] *= -1
        # MuJoCo 相机沿局部 -Z 观察。+Y 侧朝 -Y，-Y 侧朝 +Y。
        camera_pos = surface_pos.copy()
        camera_pos[1] += sign * TACTILE_CAMERA_DISTANCE_M
        half_angle = -sign * math.pi / 4
        ET.SubElement(
            sensor,
            "camera",
            name=f"xense_camera_{index}",
            pos=numbers(camera_pos),
            quat=numbers((math.cos(half_angle), math.sin(half_angle), 0, 0)),
            projection="orthographic",
            fovy=str(TACTILE_CAMERA_FOVY_M),
        )
    # 运行入口通过 RTDE 更新实际 TCP。
    measured = ET.SubElement(world, "body", name="tcp_actual", mocap="true", pos="0 0 -10")
    ET.SubElement(measured, "site", name="tcp_actual", size="0.011", rgba="1 0.55 0.1 1")
    for geom in world.iter("geom"):
        if "collision" in geom.get("name", ""):
            geom.set("group", "3")
        elif geom.get("name") == "hole_visual":
            # 外部工件保留在组 0，供触觉相机观察。
            geom.set("group", "0")
        elif "visual" in geom.get("name", ""):
            geom.set("group", "2")
    for joint in world.iter("joint"):
        joint.set("damping", "1")
        joint.set("armature", "0.01")
    for body in world.iter("body"):
        if body.find("joint") is not None:
            body.set("gravcomp", "1")
    contact = ET.SubElement(scene, "contact")
    chain = ("base_link",) + tuple(part + "_link" for part in PARTS)
    for parent, child in zip(chain, chain[1:]):
        ET.SubElement(contact, "exclude", body1=parent, body2=child)
    actuator = ET.SubElement(scene, "actuator")
    for index, joint_name in enumerate(JOINTS):
        limit = limits[joint_name]
        ET.SubElement(actuator, "position", name=f"J{index + 1}", joint=joint_name,
                      kp="2000" if index < 3 else "500", kv="200" if index < 3 else "40",
                      ctrlrange=numbers([limit["min_position"], limit["max_position"]]),
                      forcerange=numbers([-limit["max_effort"], limit["max_effort"]]))
    # 两侧只提供一个控制入口，目标为第一侧相对初始位置的位移（米）。
    ET.SubElement(actuator, "position", name="xense_opening", joint="xense_slide_1", kp="1000", kv="20")
    keyframe = ET.SubElement(scene, "keyframe")
    ET.SubElement(keyframe, "key", name="home", qpos=numbers((*HOME, 0, 0)), ctrl=numbers((*HOME, 0)))
    write_xml(scene, xml_path)
    # 再次加载，确保导出的场景及所有相对资源路径可用。
    mujoco.MjModel.from_xml_path(str(xml_path))
    (destination / "SOURCE.txt").write_text(
        f"机械臂来源：Universal Robots 官方模型\n固定版本：{REVISION}\n机型：ur5\n"
        "运动学：../ur_official/config/ur5/default_kinematics.yaml\n"
        "base_link 保持 UR 控制器 Base 定义，在世界中平移 (0, 0, 0.025) m，绕 +Z 旋转 +45°（俯视逆时针）；tool0 为零偏置 TCP。\n"
        "底座台子独立固定于世界、方向不变，尺寸 0.25×0.25×0.025 m，底面世界 z=0，顶面 z=0.025；地面保持 z=-0.002 m。\n"
        f"孔模型来源：../HOLE.STL，单位米；世界坐标位置 {HOLE_POSITION_WORLD_M} m，先绕自身局部 +X 轴旋转 {math.degrees(HOLE_ROLL_RAD):g}°，再绕旋转后的局部 +Z 轴旋转 {math.degrees(HOLE_LOCAL_Z_RAD):g}°；仅作固定外观。\n"
        f"夹爪来源：用户提供的 ../gripper/ROBOTIQ.STL，单位米；安装原点与 tool0 重合，绕其 Z 轴旋转 {math.degrees(gripper_yaw_rad):+g}°，取自 UR 配置的 expected_tcp_m_rad[5]。\n"
        "夹爪转为 assets/robotiq.obj，仅用作外观，不缩放或重新居中。\n"
        "传感器来源：用户提供的 ../gripper/XENSE.STL，单位米；两个实例共用 assets/xense.stl。\n"
        "外壳碰撞来源：../gripper/XENSE_SHELL.STL；接触面碰撞来源：../gripper/TACT_SURFACE.STL；网格单位米。\n"
        f"T_SHELL_SURFACE：无旋转，平移 {TACT_SURFACE_OFFSET_M} m；两侧安装同时旋转接触面姿态与偏移。\n"
        "外壳与接触面作为同一 link 的独立凸包碰撞体，主 MuJoCo 物理中保持刚性。\n"
        f"两个正交触觉相机位于接触面后 {TACTILE_CAMERA_DISTANCE_M} m，fovy={TACTILE_CAMERA_FOVY_M} m，随 XENSE link 运动并朝向两指间隙。\n"
        "XENSE 相对 robotiq：平移 (0, ±0.0248, 0.17455) m；滑动连杆坐标轴同向。\n"
        "+Y 侧 xense_1 网格绕自身原点的 Z 轴旋转 pi，-Y 侧 xense_2 网格不旋转，感测面相向。\n"
        "两个 Y 向滑动关节由 mimic/equality 约束 q2=-q1，无行程限位，只有一个独立开合量。\n"
        "XENSE 质量采用 0.1 kg、惯量采用均匀包围盒近似，仅用于预览，未标定动力学。\n"
        "URDF/MJCF 转换、场景和 PD 执行器由本地脚本生成。\n"
        "机械臂资源许可证：../ur_official/LICENSE；不涵盖用户提供的夹爪网格。\n", encoding="utf-8")
    print(xml_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="UR 配置，默认 configs/local/ur.json；读取期望 TCP 的 Z 轴旋转")
    args = parser.parse_args(argv)
    build(RobotConfig.from_file(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
