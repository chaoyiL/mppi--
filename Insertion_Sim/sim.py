"""Load the engineering insertion fixture, exercise its actuators, or sample RGB-D."""
import argparse
from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().with_name("scene.xml")
WRIST_CAMERAS = ("sl_sensor", "sl_sensor_orthogonal")


def reset(model, data, *, plug_offset_xy=(0.0, 0.0), plug_yaw_offset_deg=0.0):
    """Return to the pre-scan start, optionally shifting the plug in world XY/yaw."""
    delta = np.asarray(plug_offset_xy, dtype=float)
    if delta.shape != (2,) or not np.isfinite(delta).all() or not np.isfinite(plug_yaw_offset_deg):
        raise ValueError("Expected a finite XY offset (m) and yaw offset (degrees).")
    mujoco.mj_resetDataKeyframe(model, data, model.key("experiment_start").id)
    pose = data.joint("free_plug_joint").qpos
    pose[:2] += delta
    yaw_quat = np.empty(4)
    mujoco.mju_axisAngle2Quat(yaw_quat, np.array([0., 0., 1.]), np.deg2rad(plug_yaw_offset_deg))
    mujoco.mju_mulQuat(pose[3:], yaw_quat, pose[3:].copy())
    mujoco.mj_forward(model, data)


def load_scene(path=SCENE):
    """Load the packaged scene, including from Unicode paths on Windows."""
    path = Path(path).resolve()
    # MuJoCo 3.3.x uses narrow filesystem paths on Windows. Python can read
    # Unicode paths, so supply the XML and packaged assets through its VFS.
    assets = {
        asset.relative_to(path.parent).as_posix(): asset.read_bytes()
        for asset in (path.parent / "assets").rglob("*")
        if asset.is_file()
    }
    model = mujoco.MjModel.from_xml_string(path.read_text(encoding="utf-8"), assets=assets)
    data = mujoco.MjData(model)
    reset(model, data)
    return model, data


def capture_rgbd(model, data, renderer):
    """Sample both wrist cameras at the same simulation time, without stepping."""
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    observation = {"time_s": np.array(data.time)}
    w, h = renderer.width, renderer.height
    for name in WRIST_CAMERAS:
        renderer.disable_depth_rendering()
        renderer.update_scene(data, camera=name)
        observation[name + "_rgb"] = renderer.render().copy()
        renderer.enable_depth_rendering()
        observation[name + "_depth_m"] = renderer.render().copy()
        focal = h / (2 * np.tan(np.deg2rad(model.camera(name).fovy[0]) / 2))
        observation[name + "_K"] = np.array([
            [focal, 0, (w - 1) / 2],
            [0, focal, (h - 1) / 2],
            [0, 0, 1],
        ])
        camera = data.camera(name)
        transform = np.eye(4)
        transform[:3, :3] = camera.xmat.reshape(3, 3) @ np.diag([1., -1., -1.])
        transform[:3, 3] = camera.xpos
        observation[name + "_T_world_camera"] = transform
    renderer.disable_depth_rendering()
    return observation


def check(model, data):
    """Hold the arm, rotate wrist 3 and move the empty fingers above the table."""
    mujoco.mj_step(model, data, nstep=150)
    wrist = data.actuator("wrist_3").ctrl
    wrist[0] += 0.05
    slider_target = 0.012
    data.actuator("gripper").ctrl[0] = slider_target
    mujoco.mj_step(model, data, nstep=250)
    mujoco.mj_forward(model, data)
    wrist_error = abs(data.joint("wrist_3_joint").qpos[0] - wrist[0])
    sliders = [data.joint(name).qpos[0] for name in ("Slider_1", "Slider_2")]
    support_pair = {model.geom(name).id for name in ("free_plug_surface", "inspection_table_top")}
    supported = any({c.geom1, c.geom2} == support_pair for c in data.contact)
    if (not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all()
            or wrist_error > 0.002 or max(abs(q - slider_target) for q in sliders) > 0.0005
            or not supported):
        raise RuntimeError(f"Check failed: wrist error={wrist_error}, sliders={sliders}, support={supported}")
    print(f"OK  t={data.time:.3f} s  wrist error={wrist_error:.6f} rad  "
          f"sliders={sliders[0]:.5f}/{sliders[1]:.5f} m  plug/table contact={supported}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Run the headless actuator and contact check.")
    commands.add_parser("view", help="Open the native interactive MuJoCo viewer.")
    capture = commands.add_parser("capture", help="Save synchronized wrist RGB-D and calibration.")
    capture.add_argument("output", type=Path, help="Output .npz file.")
    args = parser.parse_args()
    if args.command == "view":
        from mujoco import viewer
        viewer.launch(loader=load_scene)
        return
    model, data = load_scene()
    if args.command == "check":
        check(model, data)
    else:
        with mujoco.Renderer(model, height=512, width=512) as renderer:
            observation = capture_rgbd(model, data, renderer)
        with args.output.open("wb") as stream:
            np.savez_compressed(stream, **observation)
        print(args.output.resolve())


if __name__ == "__main__":
    main()
