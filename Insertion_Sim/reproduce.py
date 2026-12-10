"""Verify the packaged scene and save reproducible physics/RGB-D evidence."""
import argparse
import contextlib
import hashlib
import io
import json
import platform
import struct
import sys
import time
import zlib
from pathlib import Path

import mujoco
import numpy as np

from sim import SCENE, WRIST_CAMERAS, capture_rgbd, check, load_scene, reset


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save_png(path, rgb):
    """Write an RGB PNG using only the standard library and NumPy."""
    height, width, _ = rgb.shape

    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xffffffff))

    scanlines = b"".join(b"\0" + row.tobytes() for row in rgb)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b""))


def verify_reset(model, data):
    reset(model, data)
    baseline = data.qpos.copy()
    baseline_ctrl = data.ctrl.copy()
    initial_position = data.joint("free_plug_joint").qpos[:3].copy()
    initial_rotation = data.body("free_plug").xmat.reshape(3, 3).copy()
    for _ in range(2):
        reset(model, data, plug_offset_xy=(0.02, -0.01), plug_yaw_offset_deg=30)
        np.testing.assert_allclose(data.joint("free_plug_joint").qpos[:3],
                                   initial_position + [0.02, -0.01, 0], atol=1e-12)
        angle = np.deg2rad(30)
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        np.testing.assert_allclose(data.body("free_plug").xmat.reshape(3, 3),
                                   rotation @ initial_rotation, atol=1e-12)
        mujoco.mj_step(model, data, nstep=10)
    reset(model, data)
    np.testing.assert_array_equal(data.qpos, baseline)
    np.testing.assert_array_equal(data.ctrl, baseline_ctrl)
    require(data.time == 0 and not np.any(data.qvel), "Reset left dynamic state behind")
    for kwargs in ({"plug_offset_xy": (0, np.nan)}, {"plug_offset_xy": (0,)},
                   {"plug_yaw_offset_deg": np.inf}):
        try:
            reset(model, data, **kwargs)
        except ValueError:
            pass
        else:
            raise RuntimeError(f"Reset accepted invalid input: {kwargs}")
        np.testing.assert_array_equal(data.qpos, baseline)
    return {"repeated_offsets_do_not_accumulate": True,
            "world_yaw_verified": True, "invalid_inputs_rejected": 3}


def verify_physics(model, data):
    states = []
    logs = []
    for _ in range(3):
        reset(model, data)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            check(model, data)
        logs.append(log.getvalue().strip())
        states.append(data.qpos.copy())
    for state in states[1:]:
        np.testing.assert_allclose(state, states[0], rtol=0, atol=1e-12)
    errors = {model.actuator(i).name:
              float(abs(data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]]
                        - data.ctrl[i])) for i in range(model.nu)}
    require(max(errors.values()) < 0.002, "Unexpected actuator tracking error")
    mujoco.mj_step(model, data, nstep=4600)
    mujoco.mj_forward(model, data)
    require(abs(data.time - 10) < 1e-9, "Simulation clock did not reach 10 seconds")
    require(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all(),
            "Non-finite physics state")
    require(not any(w.number for w in data.warning), "MuJoCo reported a physics warning")
    force = np.zeros(6)
    support_force = 0.0
    support_pair = {model.geom(name).id for name in
                    ("inspection_table_top", "free_plug_surface")}
    for i, contact in enumerate(data.contact):
        if {contact.geom1, contact.geom2} == support_pair:
            mujoco.mj_contactForce(model, data, i, force)
            support_force += force[0]
    weight = model.body("free_plug").mass[0] * np.linalg.norm(model.opt.gravity)
    require(abs(support_force - weight) < 0.01, "Table support does not balance plug weight")
    return {"check_log": logs[0], "deterministic_runs": len(states),
            "actuator_abs_errors_at_0_8s": errors, "hold_time_s": float(data.time),
            "maximum_abs_velocity_at_10s": float(np.max(np.abs(data.qvel))),
            "plug_support_force_N": support_force, "plug_weight_N": float(weight),
            "warning_counts": [int(w.number) for w in data.warning]}


def verify_socket(model, data):
    reset(model, data)
    port = data.site("socket_port")
    rotation = port.xmat.reshape(3, 3).copy()
    origin = port.xpos.copy()
    pose = data.joint("free_plug_joint").qpos
    half_length = model.geom("free_plug_surface").size[2]
    pose[:3] = origin + rotation @ np.array([0, 0, 0.015 - half_length])
    mujoco.mju_mat2Quat(pose[3:], rotation.ravel())
    mujoco.mj_forward(model, data)
    local_tip = rotation.T @ (data.site("free_plug_tip").xpos - origin)
    np.testing.assert_allclose(local_tip, [0, 0, 0.015], atol=1e-12)
    plug_id = model.geom("free_plug_surface").id
    wall_ids = {model.geom(f"socket_wall_{i}").id for i in range(5)}

    def touching_walls():
        return sorted({model.geom(g).name for c in data.contact
                       if plug_id in (c.geom1, c.geom2)
                       for g in (c.geom1, c.geom2) if g in wall_ids})

    centered = touching_walls()
    require(not centered, "Centered plug unexpectedly touches a socket wall")
    pose[:3] += rotation[:, 0] * 0.001
    mujoco.mj_forward(model, data)
    shifted = touching_walls()
    require(shifted == ["socket_wall_1"], "Offset plug did not contact the expected wall")
    return {"static_geometry_only": True, "tip_in_port_m": local_tip.tolist(),
            "centered_wall_contacts": centered, "offset_x_m": 0.001,
            "offset_wall_contacts": shifted}


def verify_rendering(model, data, output):
    reset(model, data)
    before = (data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(), data.time)
    with mujoco.Renderer(model, height=512, width=512) as renderer:
        observation = capture_rgbd(model, data, renderer)
        save_png(output / "wrist_rgb.png", np.concatenate(
            [observation[name + "_rgb"] for name in WRIST_CAMERAS], axis=1))
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [0.16, 0.13, 0.23]
        camera.distance, camera.azimuth, camera.elevation = 1.25, 135, -25
        renderer.update_scene(data, camera=camera)
        save_png(output / "scene.png", renderer.render())
    for actual, expected in zip((data.qpos, data.qvel, data.ctrl, data.time), before):
        np.testing.assert_array_equal(actual, expected)
    require(float(observation["time_s"]) == 0.0, "Capture advanced the simulation")
    stats = {}
    for name in WRIST_CAMERAS:
        rgb, depth = observation[name + "_rgb"], observation[name + "_depth_m"]
        require(rgb.shape == (512, 512, 3) and rgb.dtype == np.uint8, "Invalid RGB format")
        require(depth.shape == (512, 512) and depth.dtype == np.float32, "Invalid depth format")
        require(np.isfinite(depth).all() and (depth > 0).all(), "Invalid depth values")
        require(float(rgb.std()) > 1, "Rendered image is blank")
        transform = observation[name + "_T_world_camera"]
        rotation = transform[:3, :3]
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=1e-12)
        stats[name] = {"rgb_shape": list(rgb.shape), "depth_range_m":
                       [float(depth.min()), float(depth.max())],
                       "K": observation[name + "_K"].tolist()}
    np.savez_compressed(output / "wrist.npz", **observation)
    # A second, non-square render after motion checks both reusable capture and
    # the resolution dependence of calibration, without changing the capture time.
    mujoco.mj_step(model, data, nstep=250)
    with mujoco.Renderer(model, height=240, width=320) as renderer:
        moved = capture_rgbd(model, data, renderer)
    require(abs(float(moved["time_s"]) - 0.5) < 1e-12, "Wrong moving-frame timestamp")
    for name in WRIST_CAMERAS:
        calibration = moved[name + "_K"]
        np.testing.assert_allclose(calibration[:2, 2], [159.5, 119.5], atol=1e-12)
        np.testing.assert_allclose(calibration[0, 0],
                                   observation[name + "_K"][0, 0] * 240 / 512)
        require(moved[name + "_rgb"].shape == (240, 320, 3), "Wrong non-square image size")
        expected_rotation = data.camera(name).xmat.reshape(3, 3) @ np.diag([1, -1, -1])
        np.testing.assert_allclose(moved[name + "_T_world_camera"][:3, :3], expected_rotation)
        np.testing.assert_allclose(moved[name + "_T_world_camera"][:3, 3], data.camera(name).xpos)
    return {"status": "passed", "time_s": 0.0, "capture_preserved_state": True,
            "non_square_capture_time_s": float(moved["time_s"]), "cameras": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("outputs"))
    parser.add_argument("--skip-render", action="store_true", help="Verify physics without OpenGL.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"
    report = {"status": "running", "environment": {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "mujoco": mujoco.__version__, "numpy": np.__version__},
        "scene_sha256": hashlib.sha256(SCENE.read_bytes()).hexdigest(), "checks": {}}
    started = time.perf_counter()
    try:
        model, data = load_scene()
        report["model"] = {name: int(getattr(model, name)) for name in
                           ("nq", "nv", "nu", "nbody", "ngeom", "nmesh", "ncam", "nsensor")}
        report["model"]["timestep_s"] = float(model.opt.timestep)
        for name, function in (("reset", verify_reset), ("physics", verify_physics),
                               ("socket_geometry", verify_socket)):
            report["checks"][name] = function(model, data)
            print(f"PASS {name}")
        report["checks"]["rendering"] = ({"status": "skipped"} if args.skip_render
                                           else verify_rendering(model, data, args.output))
        print("SKIP rendering" if args.skip_render else "PASS rendering")
        report["status"] = "passed_physics_only" if args.skip_render else "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["elapsed_wall_s"] = time.perf_counter() - started
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Report: {report_path.resolve()}")


if __name__ == "__main__":
    main()
