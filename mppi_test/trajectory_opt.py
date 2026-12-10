"""Optimize a whole TCP trajectory between two fixed poses, then execute it once."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np

if __package__:
    from .mppi import ROOT, guide_waypoints, jerk_statistics, load_settings, randomize_initial_state
    from .planning_geometry import VolumeGeometry, integrate, orientation_error, quat_multiply, rotation_vector_quat
    from .robot_arm import JOINTS, joint_speed_limits
    from .sim import TCPEnvironment, load_config, quaternion
else:
    from mppi import ROOT, guide_waypoints, jerk_statistics, load_settings, randomize_initial_state
    from planning_geometry import VolumeGeometry, integrate, orientation_error, quat_multiply, rotation_vector_quat
    from robot_arm import JOINTS, joint_speed_limits
    from sim import TCPEnvironment, load_config, quaternion


REST_STEPS = 2
MODE_COUNT = 6
IK_MAX_SAMPLE_DT = .02


@dataclass
class Trajectory:
    positions: np.ndarray
    quats: np.ndarray
    cost: np.ndarray
    joints: np.ndarray | None


class ContinuousIK:
    def __init__(self, arm, initial_joints, dt):
        self.arm = arm
        self.initial_joints = np.asarray(initial_joints).copy()
        self.substeps = int(np.ceil(dt / IK_MAX_SAMPLE_DT))
        self.dt = dt / self.substeps
        self.speed_limits = np.array(joint_speed_limits())
        self.checks = 0
        self.rejections = {"no_solution": 0, "joint_speed": 0}

    def trace(self, positions, quats):
        """Continue on the initial IK branch at control knots and between them."""
        self.checks += 1
        fractions = np.arange(1, self.substeps + 1)[None, :, None] / self.substeps
        p, q = interpolate_pose(positions[:-1, None], quats[:-1, None],
                                positions[1:, None], quats[1:, None], fractions)
        previous = self.initial_joints
        joints = [previous]
        max_change = self.speed_limits * self.dt + 1e-10
        for target_p, target_q in zip(p.reshape(-1, 3), q.reshape(-1, 4)):
            result = self.arm.solve(target_p, target_q, previous)
            if result is None:
                self.rejections["no_solution"] += 1
                return None
            # Raw joint angles preserve the actual motion even across a 2*pi representation change.
            if np.any(np.abs(result - previous) > max_change):
                self.rejections["joint_speed"] += 1
                return None
            joints.append(result)
            previous = result
        return np.asarray(joints)


def feasible_candidate(p, q, cost, ik):
    if not np.isfinite(cost).all():
        return None
    joints = ik.trace(p, q) if ik is not None else None
    if ik is not None and joints is None:
        return None
    return Trajectory(p, q, cost, joints)


def interpolate_pose(p0, q0, p1, q1, fraction):
    p = p0 + fraction * (p1 - p0)
    q = quat_multiply(rotation_vector_quat(fraction * orientation_error(q0, q1)), q0)
    return p, q / np.linalg.norm(q, axis=-1, keepdims=True)


def quintic_progress(u):
    u = np.clip(u, 0., 1.)
    return u ** 3 * (10 + u * (-15 + 6 * u))


def time_path(positions, quats, cfg):
    """Use one start-to-stop speed profile along a geometric pose path."""
    speed_limits = np.repeat([cfg["max_linear_speed"], cfg["max_angular_speed"]], 3)
    accel_limits = np.repeat([cfg["max_linear_acceleration"], cfg["max_angular_acceleration"]], 3)
    increments = np.linalg.norm(twists_from_poses(positions, quats, 1.) / speed_limits, axis=1)
    distance = np.r_[0., np.cumsum(increments)]
    dt = cfg["dt"]
    steps = max(1, int(np.ceil(1.95 * distance[-1] / dt)))
    for _ in range(5):
        traveled = distance[-1] * quintic_progress(np.linspace(0., 1., steps + 1))
        indices = np.interp(traveled, distance, np.arange(len(positions)))
        left = np.minimum(indices.astype(int), len(positions) - 2)
        p, q = interpolate_pose(positions[left], quats[left], positions[left + 1], quats[left + 1],
                                (indices - left)[:, None])
        p[[0, -1]], q[[0, -1]] = positions[[0, -1]], quats[[0, -1]]
        p = np.vstack([np.repeat(p[:1], REST_STEPS, axis=0), p, np.repeat(p[-1:], REST_STEPS, axis=0)])
        q = np.vstack([np.repeat(q[:1], REST_STEPS, axis=0), q, np.repeat(q[-1:], REST_STEPS, axis=0)])
        twists = twists_from_poses(p, q, dt)
        changes = np.diff(twists, axis=0, prepend=0.) / dt
        velocity = (twists / speed_limits).reshape(-1, 2, 3)
        acceleration = (changes / accel_limits).reshape(-1, 2, 3)
        stretch = max(np.linalg.norm(velocity, axis=-1).max(),
                      np.sqrt(np.linalg.norm(acceleration, axis=-1).max()))
        if stretch <= 1.:
            break
        steps = int(np.ceil(1.05 * stretch * steps))
    return p, q


def lifted_paths(geometry, positions, quats, progress):
    """Build detours over the blocked interval while preserving straight XY progress."""
    valid = geometry.motion_valid(positions[:-1], quats[:-1], positions[1:], quats[1:])
    blocked = np.flatnonzero(~valid)
    if not len(blocked):
        return []
    before = progress[blocked[0], 0]
    after = 1 - progress[blocked[-1] + 1, 0]
    rise = np.maximum(.06, [before * .6, before, before + .15])
    fall = np.maximum(.06, [after * .6, after, after + .15])
    obs = geometry.config["obstacle"]
    top = obs["center_z"] + obs["thickness"] / 2
    max_lift = max(0., top + geometry.radius + .002 - positions[[0, -1], 2].min())
    rise, fall, height = np.meshgrid(rise, fall, np.linspace(0., 1.1 * max_lift, 12), indexing="ij")
    lift = (quintic_progress(progress / rise.ravel()[:, None, None])
            * quintic_progress((1 - progress) / fall.ravel()[:, None, None])
            * height.ravel()[:, None, None])
    paths = positions[None] + lift * np.array([0., 0., 1.])
    lengths = np.linalg.norm(np.diff(paths, axis=1), axis=-1).sum(axis=1)
    # Try aligning before the final approach, still along the shortest rotation.
    rotation = orientation_error(quats[0], quats[-1])
    orientations = [quats]
    if np.linalg.norm(rotation) > 1e-12:
        for timing in (quintic_progress(progress / .65), quintic_progress((progress - .18) / .62)):
            oriented = quat_multiply(rotation_vector_quat(timing * rotation), quats[0])
            oriented /= np.linalg.norm(oriented, axis=-1, keepdims=True)
            oriented[[0, -1]] = quats[[0, -1]]
            orientations.append(oriented)

    candidates = []
    for oriented in orientations:
        batched = np.broadcast_to(oriented, paths.shape[:-1] + (4,))
        feasible = geometry.motion_valid(paths[:, :-1], batched[:, :-1],
                                         paths[:, 1:], batched[:, 1:]).all(axis=1)
        candidates.extend((lengths[i], paths[i], oriented) for i in np.flatnonzero(feasible))
    return sorted(candidates, key=lambda candidate: candidate[0])


def seed_trajectory(env, geometry, cfg, goal, ik=None):
    progress = np.linspace(0., 1., 101)[:, None]
    start = env.tcp_pose
    straight_p, straight_q = interpolate_pose(*start, *goal, progress)
    straight_p[[0, -1]], straight_q[[0, -1]] = [start[0], goal[0]], [start[1], goal[1]]
    for strategy, paths in (
            ("straight", [(0., straight_p, straight_q)]),
            ("local_avoidance", None)):
        if paths is None:
            paths = lifted_paths(geometry, straight_p, straight_q, progress)
        for _, path_p, path_q in paths:
            p, q = time_path(path_p, path_q, cfg)
            score = evaluate_trajectories(geometry, cfg, p[None], q[None])[0]
            candidate = feasible_candidate(p, q, score, ik)
            if candidate is not None:
                return candidate, strategy

    p, q = waypoint_fallback(env, geometry, cfg, goal)
    score = evaluate_trajectories(geometry, cfg, p[None], q[None])[0]
    candidate = feasible_candidate(p, q, score, ik)
    if candidate is None:
        detail = f"; IK checks={ik.checks}, rejections={ik.rejections}" if ik is not None else ""
        raise RuntimeError(f"No seed satisfies the speed, acceleration, swept collision and IK constraints{detail}")
    return candidate, "waypoint_fallback"


def waypoint_fallback(env, geometry, cfg, goal):
    start = env.tcp_pose
    waypoints = [start, *guide_waypoints(env, geometry, *start, *goal)]
    positions = [np.repeat(start[0][None], REST_STEPS + 1, axis=0)]
    quats = [np.repeat(start[1][None], REST_STEPS + 1, axis=0)]
    for (p0, q0), (p1, q1) in zip(waypoints, waypoints[1:]):
        if not env.motion_is_valid(p0, q0, p1, q1):
            raise RuntimeError("Could not construct a collision-free guide between the fixed poses")
        distance = np.linalg.norm(p1 - p0)
        angle = np.linalg.norm(orientation_error(q0, q1))
        if max(distance, angle) < 1e-14:
            continue
        # The quintic easing has peak normalized speed 1.875 and acceleration 5.774.
        duration = max(1.875 * distance / cfg["max_linear_speed"],
                       1.875 * angle / cfg["max_angular_speed"],
                       np.sqrt(5.8 * distance / cfg["max_linear_acceleration"]),
                       np.sqrt(5.8 * angle / cfg["max_angular_acceleration"]))
        steps = int(np.ceil(1.1 * duration / cfg["dt"]))
        u = np.arange(1, steps + 1)[:, None] / steps
        p, q = interpolate_pose(p0, q0, p1, q1, quintic_progress(u))
        p[-1], q[-1] = p1, q1
        positions.append(p)
        quats.append(q)
    positions.append(np.repeat(goal[0][None], REST_STEPS, axis=0))
    quats.append(np.repeat(goal[1][None], REST_STEPS, axis=0))
    return np.concatenate(positions), np.concatenate(quats)


def twists_from_poses(positions, quats, dt):
    return np.concatenate((np.diff(positions, axis=-2),
                           orientation_error(quats[..., :-1, :], quats[..., 1:, :])), axis=-1) / dt


def evaluate_trajectories(geometry, cfg, positions, quats):
    dt, weights = cfg["dt"], cfg["weights"]
    controls = twists_from_poses(positions, quats, dt)
    changes = np.diff(controls, axis=1, prepend=0.)
    linear_speed = np.linalg.norm(controls[..., :3], axis=-1)
    angular_speed = np.linalg.norm(controls[..., 3:], axis=-1)
    valid = ((linear_speed.max(axis=1) <= cfg["max_linear_speed"])
             & (angular_speed.max(axis=1) <= cfg["max_angular_speed"])
             & (np.linalg.norm(changes[..., :3], axis=-1).max(axis=1)
                <= cfg["max_linear_acceleration"] * dt)
             & (np.linalg.norm(changes[..., 3:], axis=-1).max(axis=1)
                <= cfg["max_angular_acceleration"] * dt))
    p0, p1 = positions[:, :-1], positions[:, 1:]
    q0, q1 = quats[:, :-1], quats[:, 1:]
    valid[valid] = geometry.motion_valid(p0[valid], q0[valid], p1[valid], q1[valid]).all(axis=1)
    costs = np.full((len(positions), len(weights)), np.inf)
    indices = np.flatnonzero(valid)
    if not len(indices):
        return costs
    smoothness = "control_jerk" if "control_jerk" in weights else "control_change"
    path_speed = linear_speed + .0075 * angular_speed
    costs[indices, 1] = weights["path_length"] * dt / .04 * path_speed[indices].sum(axis=1)
    if smoothness == "control_jerk":
        scale = np.repeat([cfg["max_linear_acceleration"], cfg["max_angular_acceleration"]], 3) * dt
        smooth = np.diff(changes[indices], axis=1, prepend=0.) / scale
    else:
        scale = np.repeat([cfg["max_linear_speed"], cfg["max_angular_speed"]], 3)
        smooth = changes[indices] / scale
    costs[indices, 2] = weights[smoothness] * np.sum(smooth ** 2, axis=(1, 2))
    floor = cfg.get("gripper_contact_floor_mm3", 0.) * 1e-9
    mid_p, mid_q = integrate(p0[indices], q0[indices], controls[indices], dt / 2)
    # Bound the number of obstacle quadrature points allocated together.
    steps = controls.shape[1]
    group_size = max(1, 512 // steps)
    for first in range(0, len(indices), group_size):
        group = slice(first, first + group_size)
        rows = indices[group]
        fraction = (geometry.gripper_soft_fraction(mid_p[group], mid_q[group], floor)
                    + geometry.gripper_soft_fraction(p1[rows], q1[rows], floor)) / 2
        costs[rows, 0] = weights["overlap_volume_fraction"] * dt * fraction.sum(axis=1)
    return costs


def resample(positions, quats, steps):
    """Change the number of intervals at fixed dt, preserving both rest sections."""
    old = len(positions) - 1 - 2 * REST_STEPS
    new = steps - 2 * REST_STEPS
    indices = np.linspace(0, old, new + 1)
    left = np.minimum(indices.astype(int), old - 1) + REST_STEPS
    p, q = interpolate_pose(positions[left], quats[left], positions[left + 1], quats[left + 1],
                            (indices + REST_STEPS - left)[:, None])
    p[0], q[0] = positions[0], quats[0]
    p[-1], q[-1] = positions[-1], quats[-1]
    return (np.vstack([positions[:REST_STEPS], p, positions[-REST_STEPS:]]),
            np.vstack([quats[:REST_STEPS], q, quats[-REST_STEPS:]]))


def perturb(positions, quats, rng, samples, strength):
    u = np.linspace(0, 1, len(positions) - 2 * REST_STEPS)
    modes = np.arange(1, MODE_COUNT + 1)
    basis = np.sin(np.pi * u[:, None] * modes) * np.sin(np.pi * u[:, None]) ** 2 / modes
    coeffs = rng.normal(size=(samples, MODE_COUNT, 6)) * strength * np.array([.005] * 3 + [.18] * 3)
    delta = basis @ coeffs
    # Also try shortening the translational detour with the orientation fixed.
    pulls = np.array([.05, .15, .35])
    count = samples + len(pulls)
    p = np.broadcast_to(positions, (count, *positions.shape)).copy()
    q = np.broadcast_to(quats, (count, *quats.shape)).copy()
    interior = slice(REST_STEPS + 1, -REST_STEPS - 1)
    delta = delta[:, 1:-1]
    p[:samples, interior] += delta[..., :3]
    rotated = quat_multiply(rotation_vector_quat(delta[..., 3:]), q[:samples, interior])
    q[:samples, interior] = rotated / np.linalg.norm(rotated, axis=-1, keepdims=True)
    direction = positions[-1] - positions[0]
    offset = positions[interior] - positions[0]
    projection = np.clip(offset @ direction / max(direction @ direction, 1e-24), 0, 1)
    p[samples:, interior] -= pulls[:, None, None] * (offset - projection[:, None] * direction)
    return p, q


def optimize(env, geometry, cfg, goal, rng, rounds, samples):
    ik = ContinuousIK(env.robot, env.data.qpos[env.robot.qpos], cfg["dt"]) if env.robot is not None else None
    initial, strategy = seed_trajectory(env, geometry, cfg, goal, ik)
    best = initial
    initial_steps = len(initial.positions) - 1
    max_steps = int(np.ceil(initial_steps * 1.5))
    evaluated = 1
    for round_index in range(rounds):
        steps = len(best.positions) - 1
        if steps <= 2 * REST_STEPS:
            break
        strength = 0.2 ** (round_index / max(1, rounds - 1))
        candidates_p, candidates_q = perturb(best.positions, best.quats, rng, samples, strength)
        scores = evaluate_trajectories(geometry, cfg, candidates_p, candidates_q)
        evaluated += len(scores)
        totals = scores.sum(axis=1)
        # The minimum-cost feasible candidate is unchanged if IK checks run in score order.
        for index in np.argsort(totals, kind="stable"):
            if totals[index] >= best.cost.sum():
                break
            candidate = feasible_candidate(candidates_p[index], candidates_q[index], scores[index], ik)
            if candidate is not None:
                best = candidate
                break
        # Test shorter and longer execution times; retain only constraint-feasible improvements.
        for candidate_steps in sorted({round(steps * factor) for factor in (.9, .96, 1.08)}):
            if candidate_steps == steps or not 2 * REST_STEPS < candidate_steps <= max_steps:
                continue
            rp, rq = resample(best.positions, best.quats, candidate_steps)
            rs = evaluate_trajectories(geometry, cfg, rp[None], rq[None])[0]
            evaluated += 1
            if rs.sum() < best.cost.sum():
                candidate = feasible_candidate(rp, rq, rs, ik)
                if candidate is not None:
                    best = candidate
    return best, initial, strategy, evaluated, ik


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_episode(scene, cfg, output, seed, rounds, samples, randomize):
    env = TCPEnvironment(scene)
    goal = np.asarray(env.config["target"]["position"]), quaternion(env.config["target"]["quaternion"])
    rng = np.random.default_rng(seed)
    if randomize:
        randomization = randomize_initial_state(env, cfg, rng)
    else:
        randomization = {
            "attempts": 0, "translation_offset_m": [0., 0., 0.],
            "orientation_error_deg": float(np.rad2deg(np.linalg.norm(orientation_error(env.tcp_pose[1], goal[1])))),
        }
    geometry = VolumeGeometry(env.config, cfg["volume_grid"], cfg["volume_smoothing"])
    started = time.perf_counter()
    best, initial, strategy, evaluated, ik = optimize(env, geometry, cfg, goal, rng, rounds, samples)
    p, q, cost = best.positions, best.quats, best.cost
    initial_cost = initial.cost
    initial_path = np.linalg.norm(np.diff(initial.positions, axis=0), axis=1).sum()
    planning_seconds = time.perf_counter() - started
    actions = twists_from_poses(p, q, cfg["dt"])
    positions, quats = [], []
    substeps = ik.substeps if ik is not None else 1
    executed_joints = [ik.initial_joints] if ik is not None else []
    for step, action in enumerate(actions):
        current_p, current_q = env.tcp_pose
        positions.append(current_p)
        quats.append(current_q)
        for _ in range(substeps):
            info = env.step_twist(action, cfg["dt"] / substeps)
            if not info["accepted"]:
                raise RuntimeError(f"MuJoCo rejected trajectory step {step + 1}: {info['rejection_reason']}")
            if ik is not None:
                executed_joints.append(env.data.qpos[env.robot.qpos].copy())
    ik_samples = {}
    ik_report = None
    if ik is not None:
        joint_path = np.asarray(executed_joints)
        if not np.allclose(joint_path, best.joints, rtol=0, atol=1e-6):
            raise RuntimeError("Execution diverged from the planned continuous IK branch")
        speeds = np.abs(np.diff(joint_path, axis=0)) / ik.dt
        if np.any(speeds > ik.speed_limits + 1e-7):
            raise RuntimeError("Executed joint speeds exceeded the URDF limits")
        ik_samples = {"ik_joint_positions_rad": joint_path,
                      "ik_times": np.arange(len(joint_path)) * ik.dt}
        ik_report = {
            "joint_names": list(JOINTS), "substeps": ik.substeps, "sample_dt_s": ik.dt,
            "candidates_checked": ik.checks, "candidates_rejected": ik.rejections,
            "joint_speed_limits_rad_s": ik.speed_limits.tolist(),
            "max_joint_speed_rad_s": speeds.max(axis=0).tolist(),
        }
    final_p, final_q = env.tcp_pose
    positions, quats = np.asarray([*positions, final_p]), np.asarray([*quats, final_q])
    if (np.linalg.norm(positions - p, axis=1).max() > 1e-10
            or np.linalg.norm(orientation_error(quats, q), axis=1).max() > 1e-10):
        raise RuntimeError("Executed poses differ from the optimized trajectory")
    # Compare the actual execution with the requested target, including quaternion sign equivalence.
    position_error = np.linalg.norm(final_p - goal[0])
    angle_error = np.linalg.norm(orientation_error(final_q, goal[1]))
    if position_error > 1e-10 or angle_error > 1e-10:
        raise RuntimeError("Execution did not reach the fixed terminal pose")
    volumes = np.array([geometry.exact_overlap_volume(pos, quat) for pos, quat in zip(positions, quats)])
    clearance = geometry.wall_clearance(positions, quats)
    linear_speed = np.linalg.norm(actions[:, :3], axis=1)
    angular_speed = np.linalg.norm(actions[:, 3:], axis=1)
    names = ["overlap_volume_fraction", "path_length",
             "control_jerk" if "control_jerk" in cfg["weights"] else "control_change"]
    report = {
        "seed": seed, "success": True, "termination": "fixed_goal_reached",
        "method": "fixed_endpoint_trajectory_optimization", "planning_calls": 1,
        "steps": len(actions), "simulated_seconds": len(actions) * cfg["dt"],
        "initial_trajectory_steps": len(initial.positions) - 1, "candidates_evaluated": evaluated,
        "initial_trajectory_strategy": strategy,
        "initial_trajectory_path_mm": float(initial_path * 1000),
        "straight_line_mm": float(np.linalg.norm(positions[-1] - positions[0]) * 1000),
        "planning_seconds": planning_seconds, "randomized_start": randomize,
        "randomization": randomization, "emergency_holds": 0,
        "position_error_mm": float(position_error * 1000),
        "orientation_error_deg": float(np.rad2deg(angle_error)),
        "path_length_mm": float(linear_speed.sum() * cfg["dt"] * 1000),
        "angular_path_deg": float(np.rad2deg(angular_speed.sum() * cfg["dt"])),
        "max_linear_speed_m_s": float(linear_speed.max()),
        "max_angular_speed_rad_s": float(angular_speed.max()),
        "max_overlap_mm3": float(volumes.max() * 1e9),
        "min_state_wall_clearance_mm": float(clearance.min() * 1000),
        "initial_cost": float(initial_cost.sum()), "final_cost": float(cost.sum()),
        "initial_cost_components": dict(zip(names, initial_cost.tolist())),
        "cost_components": dict(zip(names, cost.tolist())),
        "continuous_ik": ik_report,
        **jerk_statistics(actions, cfg["dt"]),
    }
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "scene_config.json", env.config)
    save_json(output / "planner_config.json", {**cfg, "rounds": rounds, "samples_per_round": samples})
    save_json(output / "report.json", report)
    np.savez_compressed(output / "trajectory.npz", positions=positions, quaternions=quats, controls=actions,
                        times=np.arange(len(positions)) * cfg["dt"], exact_overlap_m3=volumes,
                        wall_clearance_m=clearance, **ik_samples)
    print(f"seed={seed} start={strategy} steps={len(actions)} cost={initial_cost.sum():.4f} -> {cost.sum():.4f} "
          f"path={report['path_length_mm']:.1f} mm planning={planning_seconds:.2f} s", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--planner-config", type=Path, default=ROOT / "mppi_config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "trajectory_opt_straight_seed")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--randomize", action="store_true", help="Fix a sampled six-DOF start per episode")
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--max-linear-speed", type=float, help="TCP linear speed limit in m/s")
    parser.add_argument("--max-angular-speed", type=float, help="TCP angular speed limit in rad/s")
    args = parser.parse_args()
    if min(args.episodes, args.rounds, args.samples) < 1 or args.seed < 0:
        parser.error("episodes, rounds and samples must be positive and seed nonnegative")
    cfg = load_settings(args.planner_config)
    for key in ("max_linear_speed", "max_angular_speed"):
        value = getattr(args, key)
        if value is not None:
            if not np.isfinite(value) or value <= 0:
                parser.error(f"{key} must be finite and positive")
            cfg[key] = value
    if cfg["max_angular_speed"] * cfg["dt"] >= np.pi:
        parser.error("max_angular_speed * dt must be < pi")
    del cfg["weights"]["goal_pose"]
    keys = ("dt", "max_linear_speed", "max_angular_speed", "max_linear_acceleration", "max_angular_acceleration",
            "position_tolerance", "orientation_tolerance_deg", "settle_linear_speed", "settle_angular_speed",
            "volume_grid", "volume_smoothing", "gripper_contact_floor_mm3", "randomization", "weights")
    cfg = {key: cfg[key] for key in keys if key in cfg}
    scene = load_config(args.config)
    reports = [run_episode(scene, cfg, args.output / f"seed_{seed:04d}", seed, args.rounds, args.samples,
                           args.randomize) for seed in range(args.seed, args.seed + args.episodes)]
    save_json(args.output / "summary.json", {"episodes": len(reports), "reports": reports})


if __name__ == "__main__":
    main()
