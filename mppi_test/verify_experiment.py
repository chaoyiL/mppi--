"""Audit saved trajectories, independently replaying kinematics with MuJoCo."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

try:
    from .sim import TCPEnvironment, load_config
    from .mppi import DEFAULT_OUTPUT, execution_block_size, twist_is_settled
    from .planning_geometry import integrate
    from .robot_arm import JOINTS, joint_speed_limits
except ImportError:
    from sim import TCPEnvironment, load_config
    from mppi import DEFAULT_OUTPUT, execution_block_size, twist_is_settled
    from planning_geometry import integrate
    from robot_arm import JOINTS, joint_speed_limits


def verify_joint_path(env, positions, quats, controls, dt, joint_path, joint_times, ik_report):
    assert env.robot is not None and ik_report["joint_names"] == list(JOINTS)
    substeps = ik_report["substeps"]
    sample_dt = dt / substeps
    assert 0 < sample_dt <= .02 + 1e-12
    assert joint_path.shape == (len(controls) * substeps + 1, len(JOINTS))
    assert np.isfinite(joint_path).all()
    np.testing.assert_allclose(joint_times, np.arange(len(joint_path)) * sample_dt, rtol=0, atol=1e-12)
    np.testing.assert_allclose(joint_path[0], env.data.qpos[env.robot.qpos], rtol=0, atol=1e-10)
    lower, upper = env.robot.limits
    assert np.all((joint_path >= lower - 1e-10) & (joint_path <= upper + 1e-10))
    limits = np.asarray(joint_speed_limits())
    max_speed = (np.abs(np.diff(joint_path, axis=0)) / sample_dt).max(axis=0)
    assert np.all(max_speed <= limits + 1e-7)
    np.testing.assert_allclose(ik_report["sample_dt_s"], sample_dt)
    np.testing.assert_allclose(ik_report["joint_speed_limits_rad_s"], limits)
    np.testing.assert_allclose(ik_report["max_joint_speed_rad_s"], max_speed)

    offsets = np.arange(1, substeps + 1)[None, :, None] * sample_dt
    p, q = integrate(positions[:-1, None], quats[:-1, None], controls[:, None], offsets)
    p = np.vstack((positions[0], p.reshape(-1, 3)))
    q = np.vstack((quats[0], q.reshape(-1, 4)))
    max_position, max_orientation = 0., 0.
    for position, quat, joints in zip(p, q, joint_path):
        # Use saved joint angles directly so the audit cannot hide a branch jump by re-solving IK.
        env._place(env.data, position, quat, arm_joints=joints)
        alignment = env.robot_tcp_error()
        max_position = max(max_position, alignment["position_m"])
        max_orientation = max(max_orientation, alignment["orientation_rad"])
    assert max_position <= 1.1e-8 and max_orientation <= 1.1e-7
    return {"samples": len(joint_path), "sample_dt_s": sample_dt, "max_position_m": max_position,
            "max_orientation_rad": max_orientation, "max_joint_speed_rad_s": max_speed.tolist()}


def verify_directory(root):
    verified = []
    for path in sorted(Path(root).glob("seed_*/trajectory.npz")):
        config = load_config(path.parent / "scene_config.json")
        settings = json.loads((path.parent / "planner_config.json").read_text(encoding="utf-8"))
        report = json.loads((path.parent / "report.json").read_text(encoding="utf-8"))
        env = TCPEnvironment(config)
        with np.load(path) as saved:
            positions, quats, controls, times, volumes = (saved[k] for k in (
                "positions", "quaternions", "controls", "times", "exact_overlap_m3"))
            plan_starts = saved["plan_start_steps"] if "plan_start_steps" in saved else None
            joint_path = saved["ik_joint_positions_rad"] if "ik_joint_positions_rad" in saved else None
            joint_times = saved["ik_times"] if joint_path is not None else None
        assert len(positions) == len(quats) == len(times) == len(controls) + 1
        assert len(controls) == report["steps"]
        if plan_starts is not None:
            block_size = execution_block_size(settings)
            expected_starts = np.arange(0, len(controls), block_size)
            if report["termination"] == "no_feasible_plan":
                expected_starts = np.r_[expected_starts, len(controls)]
            np.testing.assert_array_equal(plan_starts, expected_starts)
            np.testing.assert_array_equal(report["plan_start_steps"], plan_starts)
            assert report["planning_calls"] == len(plan_starts)
            assert report["execution_steps_per_plan"] == block_size
            if report["termination"] not in {"viewer_closed", "hard_constraint_rejected", "robot_ik_rejected"}:
                assert len(controls) % block_size == 0
            log = json.loads((path.parent / "optimizer_log.json").read_text(encoding="utf-8"))
            np.testing.assert_array_equal([i for i, row in enumerate(log) if row["replanned"]],
                                          plan_starts[plan_starts < len(controls)])
        assert all(np.isfinite(values).all() for values in (positions, quats, controls, times, volumes))
        np.testing.assert_allclose(np.linalg.norm(quats, axis=1), 1, atol=1e-12)
        np.testing.assert_allclose(np.diff(times), settings["dt"], atol=1e-12)
        np.testing.assert_allclose(np.diff(positions, axis=0), controls[:, :3] * settings["dt"], atol=1e-12)
        for i, action in enumerate(controls):
            omega = action[3:]
            angle = np.linalg.norm(omega) * settings["dt"]
            delta, expected = np.array([1., 0, 0, 0]), np.empty(4)
            if angle > 0:
                mujoco.mju_axisAngle2Quat(delta, omega / np.linalg.norm(omega), angle)
            mujoco.mju_mulQuat(expected, delta, quats[i])
            assert abs(expected @ quats[i + 1]) > 1 - 1e-12
            assert env.motion_is_valid(positions[i], quats[i], positions[i + 1], quats[i + 1])
        ik_report = report.get("continuous_ik")
        assert (ik_report is None) == (joint_path is None)
        ik_verification = (verify_joint_path(env, positions, quats, controls, settings["dt"],
                                             joint_path, joint_times, ik_report)
                           if ik_report is not None else None)
        max_arm_position, max_arm_orientation = 0., 0.
        for index, (p, q) in enumerate(zip(positions, quats)):
            joints = joint_path[index * ik_report["substeps"]] if ik_report is not None else None
            assert env._place(env.data, p, q, arm_joints=joints)
            if env.robot is not None:
                alignment = env.robot_tcp_error()
                max_arm_position = max(max_arm_position, alignment["position_m"])
                max_arm_orientation = max(max_arm_orientation, alignment["orientation_rad"])
            for name in ("object_box", *(name for name, *_ in env.grippers)):
                geom = env.data.geom(name)
                maximum_x = geom.xpos[0] + np.abs(geom.xmat.reshape(3, 3)[0]) @ env.model.geom(name).size
                assert config["wall"]["x"] - maximum_x > config["wall"]["clearance"]
            assert env.object_pose_is_valid(p, q)
        assert max_arm_position <= 1.1e-8 and max_arm_orientation <= 1.1e-7
        difference = np.diff(np.vstack([np.zeros((1, 6)), controls]), axis=0) / settings["dt"]
        for sl, velocity, acceleration in ((slice(0, 3), "max_linear_speed", "max_linear_acceleration"),
                                          (slice(3, 6), "max_angular_speed", "max_angular_acceleration")):
            assert np.linalg.norm(controls[:, sl], axis=1).max(initial=0) <= settings[velocity] + 1e-10
            if not report["emergency_holds"]:
                assert np.linalg.norm(difference[:, sl], axis=1).max(initial=0) <= settings[acceleration] + 1e-10
        fixed_endpoints = report.get("method") == "fixed_endpoint_trajectory_optimization"
        if fixed_endpoints:
            start_p, start_q = env.config["object"]["initial_tcp_position"], env.config["object"]["initial_tcp_quaternion"]
            end_p, end_q = env.config["target"]["position"], env.config["target"]["quaternion"]
            for p, q, expected_p, expected_q in ((positions[0], quats[0], start_p, start_q),
                                                 (positions[-1], quats[-1], end_p, end_q)):
                np.testing.assert_allclose(p, expected_p, rtol=0, atol=1e-10)
                expected_q = np.asarray(expected_q) / np.linalg.norm(expected_q)
                np.testing.assert_allclose(q, np.copysign(1., q @ expected_q) * expected_q, rtol=0, atol=1e-10)
            np.testing.assert_allclose(controls[[0, 1, -2, -1]], 0, atol=1e-10)
            assert report["planning_calls"] == 1 and plan_starts is None
            assert "goal_pose" not in settings["weights"]
            assert report["final_cost"] <= report["initial_cost"]
        obj = config["object"]
        soft_volume = sum(np.prod(2 * half) for _, _, half, _ in env.grippers)
        if not env.grippers and not config.get("constraints", {}).get("object_obstacle_hard"):
            soft_volume = obj["a"] * obj.get("b", obj["a"]) * obj["c"]
        assert volumes.min(initial=0) >= -1e-15 and volumes.max(initial=0) <= soft_volume + 1e-15
        position_error = np.linalg.norm(positions[-1] - config["target"]["position"])
        target_q = np.asarray(config["target"]["quaternion"])
        target_q /= np.linalg.norm(target_q)
        angle_error = np.rad2deg(2 * np.arccos(np.clip(abs(quats[-1] @ target_q), 0, 1)))
        finished_block = (plan_starts is None or (len(controls) % execution_block_size(settings) == 0
                          and report["termination"] not in {"hard_constraint_rejected", "robot_ik_rejected"}))
        success = (finished_block and position_error <= settings["position_tolerance"]
                   and angle_error <= settings["orientation_tolerance_deg"]
                   and twist_is_settled(controls[-2:], settings))
        assert success == report["success"]
        verified.append({"seed": report["seed"], "success": bool(success), "states": len(positions),
                         "kinematics_consistent": True, "continuous_wall_checks_passed": True,
                         "continuous_object_obstacle_checks_passed": True if config.get("constraints", {}).get("object_obstacle_hard") else None,
                         "position_error_mm": float(position_error * 1000), "orientation_error_deg": float(angle_error),
                         "planning_cadence_verified": plan_starts is not None,
                         "fixed_endpoints_verified": fixed_endpoints,
                         "continuous_ik": ik_verification,
                         "robot_tcp_alignment": ({"max_position_m": max_arm_position,
                                                  "max_orientation_rad": max_arm_orientation}
                                                 if env.robot is not None else None)})
    if not verified:
        raise ValueError(f"No saved trajectories found under {root}")
    result = {"episodes_verified": len(verified), "all_checks_passed": True, "reports": verified}
    (Path(root) / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Verified {len(verified)} saved trajectories: kinematics, hard constraints, limits, and endpoints")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT_OUTPUT)
    verify_directory(parser.parse_args().directory)
