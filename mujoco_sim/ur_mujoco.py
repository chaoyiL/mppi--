"""MuJoCo UR5/Hand-E 只读跟随，并在独立窗口对照实物与仿真 XENSE 触觉。"""

import argparse
from contextlib import ExitStack
from pathlib import Path
import time
import sys

import mujoco
# Xensim 依赖的 py-imgui-redux 会将 imgui.glfw 注册为顶层 glfw。
# 必须先加载 viewer，否则 MuJoCo 会把 imgui.glfw 误当成 PyGLFW。
from mujoco import viewer as mj_viewer
import numpy as np

from ur_control import RobotConfig
from hande_control import HandEWidthCalibration
from hande_control.state_file import HANDE_STATE_PATH, read_state as read_hande_state_file


JOINTS = ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint")
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/local/ur.json"


def pose_quaternion(pose):
    vector = np.asarray(pose[3:])
    angle = np.linalg.norm(vector)
    quat = np.array([1.0, 0.0, 0.0, 0.0])
    if angle > 1e-12:
        mujoco.mju_axisAngle2Quat(quat, vector / angle, angle)
    return quat


def set_xense_displacement(model, data, displacement_m):
    """设置唯一开合量（米，正值向外），精确同步两侧；随后需调用 mj_forward。"""
    if not np.isfinite(displacement_m):
        raise ValueError("XENSE 位移必须为有限数值（米）")
    for index, sign in ((1, 1), (2, -1)):
        joint = model.joint(f"xense_slide_{index}")
        data.qpos[joint.qposadr[0]] = sign * displacement_m
        data.qvel[joint.dofadr[0]] = 0
    data.ctrl[model.actuator("xense_opening").id] = displacement_m


def set_xense_width(model, data, width_m, open_width_m, closed_width_m=0):
    """按标定开度比例显示：全开为模型初始 ±Y，全闭为 Y=0；宽度单位米。"""
    if any(not np.isfinite(value) or value < 0 for value in (width_m, open_width_m, closed_width_m)):
        raise ValueError('夹爪宽度与标定宽度必须为有限非负数（米）')
    if open_width_m <= closed_width_m:
        raise ValueError('全开标定宽度必须大于全闭标定宽度')
    half_open_m = model.body('xense_1').pos[1]
    displacement = half_open_m * (width_m - open_width_m) / (open_width_m - closed_width_m)
    set_xense_displacement(model, data, displacement)


def set_actual_state(model, data, receive, addresses, mocap_id):
    """跟随实机关节及 Base 系 TCP（m/旋转向量 rad），通过 T_WORLD_BASE 转为显示位姿。"""
    data.qpos[addresses] = receive.getActualQ()
    data.qvel[:] = 0
    pose = receive.getActualTCPPose()
    # base_link 直接固定于 world；安装变换同时作用于 TCP 的位置和姿态。
    base = model.body('base_link')
    mujoco.mju_rotVecQuat(data.mocap_pos[mocap_id], np.asarray(pose[:3]), base.quat)
    data.mocap_pos[mocap_id] += base.pos
    mujoco.mju_mulQuat(data.mocap_quat[mocap_id], base.quat, pose_quaternion(pose))
    # mj_forward 不会将任意 qpos 投影到 equality；显示模式显式保持 q2=-q1。
    set_xense_displacement(model, data, data.qpos[model.joint("xense_slide_1").qposadr[0]])
    mujoco.mj_forward(model, data)


def create_tactile_view(model, sensor_model, *, real_enabled, serials, reader_python,
                        tactile_hz, infer_mode):
    """延迟加载 Xensim，并按需启动独立的 Xense 实物采集进程。"""
    try:
        from mujoco_sim.tactile import TactileView
        return TactileView(
            model,
            sensor_model=sensor_model,
            real_enabled=real_enabled,
            serials=serials,
            reader_python=reader_python,
            tactile_hz=tactile_hz,
            infer_mode=infer_mode,
        )
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "触觉视图需要 CPython 3.11 的 xense-sim 环境；"
            "请先执行 `conda activate xense-sim`，或用 --no-tactile 关闭触觉。") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="默认 configs/local/ur.json")
    parser.add_argument("--ip", help="覆盖配置中的机器人 IP")
    parser.add_argument("--headless", action="store_true", help="无窗口读取实机状态")
    parser.add_argument("--seconds", type=float, default=5, help="无窗口运行秒数，默认 5")
    parser.add_argument(
        "--tactile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="在独立窗口显示两路实物与 Xensim 触觉观测（默认开启，无窗口模式忽略）",
    )
    parser.add_argument("--tactile-hz", type=float, default=10,
                        help="触觉深度与图像更新频率，默认 10 Hz")
    parser.add_argument("--tactile-model", choices=("fem",), default="fem",
                        help="完整指标显示固定使用 Xensim FEM 模型")
    parser.add_argument(
        "--real-tactile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="读取两只 Xense 实物传感器并显示在仿真上方（默认开启）",
    )
    parser.add_argument("--xense-serials", nargs=2, metavar=("SENSOR_1", "SENSOR_2"),
                        help="两只实物传感器的显示顺序；省略时按相机编号自动排序")
    parser.add_argument("--xense-python", type=Path,
                        help="可导入 xensesdk 的 Python 3.12 解释器；也可设置 XENSE_PYTHON")
    parser.add_argument("--xense-infer-mode", choices=("fast", "normal"), default="fast",
                        help="实物 SDK 推理模式，默认 fast")
    parser.add_argument("--xense-displacement-mm", type=float,
                        help="显式使用固定显示位移（mm）；默认从固定共享文件读取 Hand-E")
    parser.add_argument('--hande-open-width-mm', type=float, default=50, help='全开标定宽度，默认标称 50 mm')
    parser.add_argument('--hande-closed-width-mm', type=float, default=0, help='全闭标定宽度，默认 0 mm')
    parser.add_argument('--hande-open-raw', type=int, default=0, help='全开实测位置标定值，默认 0')
    parser.add_argument('--hande-closed-raw', type=int, default=255, help='全闭实测位置标定值，默认 255')
    parser.add_argument('--hande-max-age-s', type=float, default=0.5, help='夹爪观测有效期，默认 0.5 s')
    args = parser.parse_args(argv)
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds 必须为有限正数")
    if args.xense_displacement_mm is not None and not np.isfinite(args.xense_displacement_mm):
        parser.error("--xense-displacement-mm 必须为有限数值")
    if not np.isfinite(args.hande_max_age_s) or args.hande_max_age_s <= 0:
        parser.error('--hande-max-age-s 必须为有限正数')
    if not np.isfinite(args.tactile_hz) or args.tactile_hz <= 0:
        parser.error('--tactile-hz 必须为有限正数')
    tactile = None
    try:
        calibration = HandEWidthCalibration(args.hande_open_width_mm / 1000, args.hande_closed_width_mm / 1000,
                                            args.hande_open_raw, args.hande_closed_raw)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        config = RobotConfig.from_file(args.config)
        ip = args.ip or config.host
        receive_frequency = config.receive_frequency_hz
        path = Path(__file__).resolve().parent / "models/ur5/scene.xml"
        model = mujoco.MjModel.from_xml_path(str(path))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        if args.xense_displacement_mm is not None:
            set_xense_displacement(model, data, args.xense_displacement_mm / 1000)
        addresses = np.array([model.joint(name).qposadr[0] for name in JOINTS])
        mocap_id = model.body("tcp_actual").mocapid[0]
        if args.tactile and not args.headless:
            tactile = create_tactile_view(
                model,
                args.tactile_model,
                real_enabled=args.real_tactile,
                serials=args.xense_serials,
                reader_python=args.xense_python,
                tactile_hz=args.tactile_hz,
                infer_mode=args.xense_infer_mode,
            )
        from rtde_receive import RTDEReceiveInterface
        with ExitStack() as connections:
            print(f"正在只读连接机器人 {ip} …", flush=True)
            receive = RTDEReceiveInterface(ip, receive_frequency)
            connections.callback(receive.disconnect)
            gripper_state = None
            width = None

            def update():
                nonlocal gripper_state, width
                if not receive.isConnected():
                    raise RuntimeError("机器人 RTDE 连接已断开")
                if args.xense_displacement_mm is None:
                    gripper_state = read_hande_state_file(HANDE_STATE_PATH, args.hande_max_age_s)
                if gripper_state is not None:
                    age = time.monotonic() - gripper_state.host_monotonic_s
                    if not np.isfinite(age) or not 0 <= age <= args.hande_max_age_s:
                        raise TimeoutError(f'夹爪观测过期或时钟不符：年龄 {age:.3f} s')
                    width = calibration.width_m(gripper_state)
                    set_xense_width(model, data, width, calibration.open_width_m, calibration.closed_width_m)
                set_actual_state(model, data, receive, addresses, mocap_id)

            update()
            if args.headless:
                deadline = time.monotonic() + args.seconds
                while time.monotonic() < deadline:
                    start = time.monotonic()
                    update()
                    time.sleep(max(0, 1 / receive_frequency - (time.monotonic() - start)))
                print("关节角 [deg]:", np.round(np.degrees(data.qpos[addresses]), 3).tolist())
                if width is not None:
                    print(f'Hand-E 宽度 [mm，编码器换算]: {width * 1000:.3f}；'
                          f'实际位置 raw: {gripper_state.position_raw}')
            else:
                with mj_viewer.launch_passive(model, data, show_right_ui=False) as viewer:
                    # launch_passive 返回表示 MuJoCo 窗口已经打开；此刻通知实物 SDK，
                    # 由 calibrateSensor() 后的下一帧建立 Difference 等输出的参考状态。
                    if tactile is not None:
                        tactile.calibrate()
                        tactile.update(data)
                    viewer.cam.lookat[:] = [0, 0, 0.45]
                    viewer.cam.distance = 1.8
                    viewer.cam.azimuth = 135
                    viewer.cam.elevation = -25
                    viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
                    mode = ('固定显示位移' if args.xense_displacement_mm is not None else
                            f'共享观测 {HANDE_STATE_PATH} 的实际编码器位置换算')
                    tactile_status = (f'独立窗口上方为两路 Xense 实物、下方为 Xensim {args.tactile_model}'
                                      if tactile is not None and args.real_tactile else
                                      f'独立窗口仅显示两路 Xensim {args.tactile_model}'
                                      if tactile is not None else '触觉视图已关闭')
                    print(f"实机跟随：绿色为零偏置，橙色为实机当前 TCP；"
                          f"夹爪采用{mode}；{tactile_status}")
                    if tactile is not None:
                        tactile.show()
                    next_tactile_update = time.monotonic() + 1 / args.tactile_hz
                    while viewer.is_running():
                        start = time.monotonic()
                        tactile_due = tactile is not None and start >= next_tactile_update
                        with viewer.lock():
                            update()
                            if tactile_due:
                                tactile.update(data)
                                next_tactile_update = start + 1 / args.tactile_hz
                        if tactile_due:
                            tactile.show()
                        viewer.sync()
                        time.sleep(max(0, 1 / receive_frequency - (time.monotonic() - start)))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"实机跟随失败：{exc}", file=sys.stderr)
        return 1
    finally:
        if tactile is not None:
            tactile.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
