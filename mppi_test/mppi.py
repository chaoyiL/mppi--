"""MPPI experiment: six-DOF TCP motion, soft overlap volume, and a hard wall.

python mppi.py run --episodes 5
python mppi.py view --seed 7
python mppi.py replay outputs/mppi_block36_batch10/seed_0002/trajectory.npz
"""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
import time

import mujoco
import numpy as np

try:
    from .sim import (TCPEnvironment, load_config, configure_camera, write_png, quaternion,
                      scene_bounds, obstacle_x_bounds, hard_object_obstacle)
    from .planning_geometry import VolumeGeometry, integrate, orientation_error, quat_multiply, rotation_vector_quat, rotation_matrices
except ImportError:
    from sim import (TCPEnvironment, load_config, configure_camera, write_png, quaternion,
                     scene_bounds, obstacle_x_bounds, hard_object_obstacle)
    from planning_geometry import VolumeGeometry, integrate, orientation_error, quat_multiply, rotation_vector_quat, rotation_matrices

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "outputs" / "mppi_fingertips"


def execution_block_size(settings):
    size = settings.get("execution_steps", 1)  # Earlier experiment snapshots used one step.
    if type(size) is not int or not 1 <= size <= settings["horizon"]:
        raise ValueError("execution_steps must be an integer between 1 and horizon")
    return size


def load_settings(path=ROOT / "mppi_config.json"):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("samples", "horizon", "iterations", "max_steps"):
        if not isinstance(cfg[key], int) or cfg[key] < (4 if key == "samples" else 1):
            raise ValueError(f"{key} must be a positive integer (samples >= 4)")
    execution_block_size(cfg)
    for key in ("dt", "temperature", "linear_noise_std", "angular_noise_std", "max_linear_speed",
                "max_angular_speed", "max_linear_acceleration", "max_angular_acceleration", "position_tolerance",
                "orientation_tolerance_deg"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("settle_linear_speed", "settle_angular_speed"):
        if key in cfg and (not np.isfinite(cfg[key]) or cfg[key] <= 0):
            raise ValueError(f"{key} must be finite and positive")
    if not 0 <= cfg["noise_correlation"] < 1:
        raise ValueError("noise_correlation must be in [0,1)")
    if not 0 <= cfg.get("guide_blend", .12) <= 1:
        raise ValueError("guide_blend must be in [0,1]")
    if cfg["dt"] * cfg["max_angular_speed"] >= np.pi:
        raise ValueError("max_angular_speed * dt must be < pi for unambiguous swept rotations")
    if not np.isfinite(cfg["volume_smoothing"]) or cfg["volume_smoothing"] < 0:
        raise ValueError("volume_smoothing must be finite and nonnegative")
    contact_floor = cfg.get("gripper_contact_floor_mm3", 0.)
    if not np.isfinite(contact_floor) or contact_floor < 0:
        raise ValueError("gripper_contact_floor_mm3 must be finite and nonnegative")
    if len(cfg["volume_grid"]) != 3 or any(not isinstance(n, int) or n < 2 for n in cfg["volume_grid"]):
        raise ValueError("volume_grid must have three integers >= 2")
    shared_weights = {"goal_pose", "overlap_volume_fraction", "path_length"}
    if set(cfg["weights"]) not in (shared_weights | {"control_jerk"}, shared_weights | {"control_change"}):
        raise ValueError("Expected three shared weights and one smoothness weight. See mppi_config.json.")
    if any(not np.isfinite(v) or v < 0 for v in cfg["weights"].values()):
        raise ValueError("weights must be finite and nonnegative")
    return cfg


def limit_norm(values, maximum):
    return values * np.minimum(1., maximum / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-15))


def limit_action(action, previous, settings):
    result = action.copy()
    for sl, velocity, acceleration in ((slice(0, 3), "max_linear_speed", "max_linear_acceleration"),
                                       (slice(3, 6), "max_angular_speed", "max_angular_acceleration")):
        result[..., sl] = limit_norm(result[..., sl], settings[velocity])
        result[..., sl] = previous[..., sl] + limit_norm(result[..., sl] - previous[..., sl],
                                                        settings[acceleration] * settings["dt"])
    return result


def twist_is_settled(actions, settings):
    """Require both of the last two actions to be slow before stopping playback."""
    return bool(np.all(np.linalg.norm(actions[..., :3], axis=-1) <= settings.get("settle_linear_speed", np.inf))
                and np.all(np.linalg.norm(actions[..., 3:], axis=-1) <= settings.get("settle_angular_speed", np.inf)))


def jerk_statistics(actions, dt):
    """Finite-difference jerk of the executed twist, including the start and stop."""
    rest = np.zeros((2, 6))
    jerk = np.diff(np.vstack([rest, actions, rest]), n=2, axis=0) / dt ** 2
    statistics = {}
    for name, axes, unit in (("linear", slice(0, 3), "m_s3"), ("angular", slice(3, 6), "rad_s3")):
        magnitudes = np.linalg.norm(jerk[:, axes], axis=1)
        statistics[f"max_{name}_jerk_{unit}"] = float(magnitudes.max())
        statistics[f"rms_{name}_jerk_{unit}"] = float(np.sqrt(np.mean(magnitudes ** 2)))
    return statistics


def randomize_initial_state(env, settings, rng):
    obj, randomization = env.config["object"], settings["randomization"]
    original = np.asarray(obj["initial_tcp_position"])
    half_range = np.asarray(randomization["position_half_range"], dtype=float)
    if half_range.shape != (3,) or not np.isfinite(half_range).all() or np.any(half_range <= 0):
        raise ValueError("position_half_range must contain three positive distances")
    if not randomization.get("uniform_so3", True):
        raise ValueError("This experiment requires full six-DOF initialization (uniform_so3=true)")
    for attempt in range(10000):
        p = original + rng.uniform(-half_range, half_range)
        q = quaternion(rng.normal(size=4))  # Haar-uniform SO(3), not just random yaw.
        corners = env._assembly_corners @ rotation_matrices(q).T + p
        if (env.wall_pose_is_valid(p, q) and env.object_pose_is_valid(p,q)
                and corners[:, 2].min() >= randomization.get("spawn_min_z", .001)):
            arm_joints = None
            if env.robot is not None:
                arm_joints = env.robot.initial_solution(p, q)
                if arm_joints is None:
                    continue
            obj["initial_tcp_position"], obj["initial_tcp_quaternion"] = p.tolist(), q.tolist()
            env.reset(arm_joints=arm_joints)
            return {"translation_offset_m": (p - original).tolist(), "attempts": attempt + 1,
                    "orientation_error_deg": float(np.rad2deg(np.linalg.norm(orientation_error(q, np.asarray(env.config['target']['quaternion'])))))}
    raise RuntimeError("Cannot sample a collision-free and reachable initial TCP pose")


def guide_waypoints(env, geometry, p, q, goal_p, goal_q):
    goal = (goal_p, goal_q)
    if not geometry.hard_obstacle or env.motion_is_valid(p, q, *goal):
        return [goal]
    obs = env.config["obstacle"]
    top = obs["center_z"] + obs["thickness"] / 2
    lift_z = max(p[2], goal_p[2], top + geometry.radius + .002)
    # Lift outside the material, align above the corridor, then lower.
    retreat = p.copy()
    retreat[0] = min(p[0], obstacle_x_bounds(env.config)[0] - geometry.radius - .002)
    for staging in (p, retreat):
        lifted, over_goal = staging.copy(), goal_p.copy()
        lifted[2] = over_goal[2] = lift_z
        align_at_lift = [(lifted, goal_q), (over_goal, goal_q), goal]
        for lift_then_align in (False, True):
            lift = [(lifted, q)] if lift_then_align else []
            route = [(staging, q), *lift, *align_at_lift]
            if all(env.motion_is_valid(*a, *b) for a, b in zip([(p, q), *route[:-1]], route)):
                return route
    return [goal]


class MPPIController:
    def __init__(self, env, settings, seed=7):
        self.env, self.settings = env, deepcopy(settings)
        self.rng = np.random.default_rng(seed)
        self.geometry = VolumeGeometry(env.config, settings["volume_grid"], settings["volume_smoothing"])
        self.goal_p = np.asarray(env.config["target"]["position"])
        self.goal_q = np.asarray(env.config["target"]["quaternion"])
        self.goal_q /= np.linalg.norm(self.goal_q)
        self.previous_action = np.zeros(6)
        self.penultimate_action = np.zeros(6)
        self.nominal = None
        self.sigma = np.r_[[settings["linear_noise_std"]] * 3, [settings["angular_noise_std"]] * 3]
        self.scale = np.r_[[settings["max_linear_speed"]] * 3, [settings["max_angular_speed"]] * 3]
        self.acceleration_scale = np.repeat([settings["max_linear_acceleration"],
                                             settings["max_angular_acceleration"]], 3) * settings["dt"]
        self.last_info = {}
        self.hard_obstacle = hard_object_obstacle(env.config)

    def guide_waypoints(self, p, q):
        return guide_waypoints(self.env, self.geometry, p, q, self.goal_p, self.goal_q)

    def guide(self, p, q):
        """Build a direct or lifted guide to seed candidate control sequences."""
        actions, previous = [], self.previous_action.copy()
        waypoints = self.guide_waypoints(p, q)
        index = 0
        for _ in range(self.settings["horizon"]):
            while index < len(waypoints) - 1:
                target_p, target_q = waypoints[index]
                if np.linalg.norm(target_p - p) > .0007 or np.linalg.norm(orientation_error(q, target_q)) > .025:
                    break
                index += 1
            target_p, target_q = waypoints[index]
            gain = 6 if self.hard_obstacle else 2
            action = np.r_[gain * (target_p - p), gain * orientation_error(q, target_q)]
            action = limit_action(action, previous, self.settings)
            actions.append(action)
            p, q = integrate(p, q, action, self.settings["dt"])
            previous = action
        return np.asarray(actions)

    def rollout(self, p, q, actions):
        cfg, weights = self.settings, self.settings["weights"]
        count, horizon, _ = actions.shape
        positions, quats = np.broadcast_to(p, (count, 3)).copy(), np.broadcast_to(q, (count, 4)).copy()
        cost = np.zeros(count)
        valid = np.ones(count, dtype=bool)
        previous = np.broadcast_to(self.previous_action, (count, 6)).copy()
        previous_change = self.previous_action - self.penultimate_action
        applied = np.zeros_like(actions)
        contact_floor = cfg.get("gripper_contact_floor_mm3", 0.) * 1e-9
        for t in range(horizon):
            action = limit_action(actions[:, t], previous, cfg)
            next_p, next_q = integrate(positions, quats, action, cfg["dt"])
            pending = np.flatnonzero(valid)
            if not len(pending):
                break
            valid[pending] &= self.geometry.motion_valid(positions[pending], quats[pending], next_p[pending], next_q[pending])
            # Evaluate soft cost only for candidates that passed the hard constraints.
            volume = np.zeros(count)
            if valid.any():
                middle_p, middle_q = integrate(positions[valid], quats[valid], action[valid], cfg["dt"] / 2)
                midpoint_fraction = self.geometry.gripper_soft_fraction(middle_p, middle_q, contact_floor)
                endpoint_fraction = self.geometry.gripper_soft_fraction(next_p[valid], next_q[valid], contact_floor)
                volume[valid] = .5 * (midpoint_fraction + endpoint_fraction)
            position_error = np.linalg.norm(next_p - self.goal_p, axis=1)
            rotation_error = np.linalg.norm(orientation_error(next_q, self.goal_q), axis=1)
            pose_error = np.hypot(position_error / .002, rotation_error / .1)
            # Later poses matter more, so a temporary detour can beat staying put.
            # The mean multiplier across the prediction window is one.
            lookahead = 2 * (t + 1) / (horizon + 1)
            # One length term, with 1 rad of rotation equivalent to 7.5 mm.
            path_speed = np.linalg.norm(action[:, :3], axis=1) + .0075 * np.linalg.norm(action[:, 3:], axis=1)
            cost += cfg["dt"] * (weights["goal_pose"] * lookahead * pose_error
                                   + weights["overlap_volume_fraction"] * volume
                                   + weights["path_length"] * path_speed / .04)
            change = action - previous
            if "control_jerk" in weights:
                jerk = (change - previous_change) / self.acceleration_scale
                cost += weights["control_jerk"] * np.sum(jerk ** 2, axis=1)
            else:
                cost += weights["control_change"] * np.sum((change / self.scale) ** 2, axis=1)
            previous_change = change
            applied[:, t] = action
            positions, quats, previous = next_p, next_q, action
        cost[~valid] = np.inf
        return cost, applied

    def _optimize_sequence(self, p, q, certify_sequence=False):
        cfg = self.settings
        guide = self.guide(p, q)
        if self.nominal is None:
            self.nominal = guide
        elif not self.hard_obstacle:
            blend = cfg.get("guide_blend", .12)
            self.nominal = (1 - blend) * self.nominal + blend * guide
        start = time.perf_counter()
        error_scale = max(np.linalg.norm(p - self.goal_p) / .02,
                          np.linalg.norm(orientation_error(q, self.goal_q)) / .6)
        noise_scale = np.clip(error_scale, .035, 1.)
        best_sequence = np.zeros_like(self.nominal)
        best_cost = np.inf
        self.last_info = {"valid_rollout_fraction": 0., "effective_samples": 0., "best_rollout_cost": None}
        for _ in range(cfg["iterations"]):
            half = int(np.ceil((cfg["samples"] - 1) / 2))
            noise = self.rng.normal(size=(half, cfg["horizon"], 6))
            rho = cfg["noise_correlation"]
            for t in range(1, cfg["horizon"]):
                noise[:, t] = rho * noise[:, t - 1] + np.sqrt(1 - rho ** 2) * noise[:, t]
            if cfg.get("bridge_noise", True):
                # Zero-net-translation perturbations explore detours without
                # spending all samples on terminal positions far from the goal.
                noise -= noise.mean(axis=1, keepdims=True)
            noise = np.concatenate([np.zeros((1, cfg["horizon"], 6)), noise, -noise], axis=0)[:cfg["samples"]]
            candidates = self.nominal + noise * self.sigma * noise_scale
            if self.hard_obstacle:
                candidates[-2], candidates[-1] = guide, np.zeros_like(guide)
            costs, applied = self.rollout(p, q, candidates)
            finite = np.isfinite(costs)
            if not finite.any():
                break
            baseline = costs[finite].min()
            importance = np.zeros_like(costs)
            importance[finite] = np.exp(-np.minimum((costs[finite] - baseline) / cfg["temperature"], 700))
            importance /= importance.sum()
            self.nominal = np.einsum("k,khi->hi", importance, applied)
            if baseline < best_cost:
                best_sequence, best_cost = applied[np.argmin(costs)], baseline
            self.last_info = {"best_rollout_cost": float(baseline), "valid_rollout_fraction": float(finite.mean()),
                              "effective_samples": float(1 / np.sum(importance ** 2))}
        selected_best = False
        certified = None
        if (self.hard_obstacle or certify_sequence) and np.isfinite(best_cost):
            average_score, average_applied = self.rollout(p, q, self.nominal[None])
            if average_score[0] > best_cost:
                self.nominal = best_sequence.copy()
                selected_best = True
                certified = best_sequence
            else:
                certified = average_applied[0]
        elif not np.isfinite(best_cost):
            if self.hard_obstacle:
                # Take a certified prefix of the guide when the entire horizon
                # cannot fit around a tight entrance with the current sampler.
                self.nominal = guide.copy()
            else:
                self.nominal = best_sequence.copy()
        self.last_info.update(planning_seconds=time.perf_counter() - start, selected_best=selected_best,
                              emergency_hold=False)
        return best_sequence, certified

    def plan_block(self, p, q):
        """Return a fully certified horizon without recording any executed action."""
        _, certified = self._optimize_sequence(p, q, certify_sequence=True)
        if certified is None:
            return None
        self.nominal = certified.copy()
        return certified.copy()

    def advance_nominal(self, steps):
        if steps == len(self.nominal):
            self.nominal = None
        else:
            self.nominal[:-steps] = self.nominal[steps:]
            self.nominal[-steps:] = self.nominal[-1] * .5

    def record_execution(self, action):
        self.penultimate_action, self.previous_action = self.previous_action, action.copy()

    def command(self, p, q):
        """One-step execution mode, retained for earlier experiment settings."""
        cfg = self.settings
        best_sequence, _ = self._optimize_sequence(p, q)
        selected_best = self.last_info["selected_best"]
        action = limit_action(self.nominal[0], self.previous_action, cfg)
        end_p, end_q = integrate(p, q, action, cfg["dt"])
        emergency_hold = False
        if not self.env.motion_is_valid(p, q, end_p, end_q):
            action = limit_action(best_sequence[0], self.previous_action, cfg)
            selected_best = True
            end_p, end_q = integrate(p, q, action, cfg["dt"])
            if not self.env.motion_is_valid(p, q, end_p, end_q):
                action = np.zeros(6)  # Emergency hold satisfies both hard constraints.
                emergency_hold = True
        self.advance_nominal(1)
        self.record_execution(action)
        self.last_info.update(selected_best=selected_best, emergency_hold=emergency_hold)
        return action


def draw_path(scene, positions, radius=.00025):
    for a, b in zip(positions[:-1], positions[1:]):
        if scene.ngeom >= scene.maxgeom:
            break
        if np.linalg.norm(b - a) < 1e-9:
            continue
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), np.array([.65, .1, .75, .9]))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, a, b)
        scene.ngeom += 1


def configure_path_camera(camera, env, positions, quats, top=False):
    configure_camera(camera, env, top)
    low, high = scene_bounds(env.config)
    swept_corners = np.einsum("tij,nj->tni", rotation_matrices(quats), env._assembly_corners) + positions[:, None, :]
    lower = np.minimum(low, swept_corners.min(axis=(0, 1)))
    upper = np.maximum(high, swept_corners.max(axis=(0, 1)))
    span = upper - lower
    camera.lookat[:] = (lower + upper) / 2
    camera.distance = 1.15 * np.linalg.norm(span) / 2 / np.sin(np.deg2rad(45) / 2)
    if top:
        env.model.vis.global_.fovy = 1.25 * max(span[1], span[0] * 3 / 4)


def save_path_render(env, positions, quats, output):
    original = env.tcp_pose
    if not env._place(env.data, positions[-1], quats[-1], restart=True):
        raise RuntimeError("UR IK failed at the final rendered pose")
    images = []
    with mujoco.Renderer(env.model, width=1200, height=900) as renderer:
        for top, name in ((False, "path_perspective.png"), (True, "path_top.png")):
            camera = mujoco.MjvCamera()
            configure_path_camera(camera, env, positions, quats, top)
            renderer.update_scene(env.data, camera=camera)
            if top:
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
            draw_path(renderer.scene, positions)
            pixels = renderer.render().copy()
            write_png(output / name, pixels)
            images.append(pixels)
    write_png(output / "path_preview.png", np.concatenate(images, axis=1))
    if not env._place(env.data, *original, restart=True):
        raise RuntimeError("UR IK failed when restoring the pose after rendering")


def direct_baseline(geometry, start_p, start_q, goal_p, goal_q, settings):
    """Straight TCP translation + shortest rotation, as an obstacle-blind comparison."""
    distance = np.linalg.norm(goal_p - start_p)
    rotation = orientation_error(start_q, goal_q)
    duration = max(distance / settings["max_linear_speed"],
                   np.linalg.norm(rotation) / settings["max_angular_speed"], settings["dt"])
    count = max(2, int(np.ceil(distance / .00025)),
                int(np.ceil(np.linalg.norm(rotation) / np.deg2rad(1))))
    velocity = np.r_[goal_p - start_p, rotation]
    fractions = np.linspace(0, 1, count + 1)
    p, q = integrate(start_p, start_q, fractions[:, None] * velocity, 1.)
    volumes = np.array([geometry.exact_overlap_volume(pi, qi) for pi, qi in zip(p, q)])
    clearance = geometry.wall_clearance(p, q)
    return {"max_overlap_mm3": float(volumes.max() * 1e9),
            "mean_overlap_mm3": float(volumes.mean() * 1e9),
            "overlap_exposure_mm3_s": float(np.trapz(volumes, dx=duration / count) * 1e9),
            "min_wall_clearance_mm": float(clearance.min() * 1000),
            "hard_constraints_certified": bool(geometry.motion_valid(p[:-1],q[:-1],p[1:],q[1:]).all()),
            "duration_s": float(duration), "method": "linear TCP translation + shortest SO(3) interpolation; no obstacle optimization"}


def run_episode(scene_config, settings, seed, output, live=False, do_render=True):
    block_size = execution_block_size(settings)
    env = TCPEnvironment(scene_config)
    randomization = randomize_initial_state(env, settings, np.random.default_rng(seed))
    controller = MPPIController(env, settings, seed + 100000)
    geometry = controller.geometry
    positions, quats, actions, planning_times = [], [], [], []
    plan_start_steps, plan_durations = [], []
    volumes, clearances, step_diagnostics = [], [], []
    p, q = env.tcp_pose
    positions.append(p)
    quats.append(q)
    volumes.append(geometry.exact_overlap_volume(p, q))
    clearances.append(env.wall_clearance(p, q))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "base_scene_config.json").write_text(json.dumps(scene_config, indent=2), encoding="utf-8")
    (output / "scene_config.json").write_text(json.dumps(env.config, indent=2), encoding="utf-8")
    effective_settings = deepcopy(settings)
    effective_settings["seed"] = seed
    effective_settings["execution_steps"] = block_size
    (output / "planner_config.json").write_text(json.dumps(effective_settings, indent=2), encoding="utf-8")
    print(f"seed={seed} randomized start={np.round(p, 5)} initial angle={randomization['orientation_error_deg']:.1f} deg", flush=True)
    handle = None
    if live:
        from mujoco import viewer
        handle = viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False)
        with handle.lock():
            configure_camera(handle.cam, env)
        handle.sync()
    started = time.perf_counter()
    wall_rejections, object_rejections, ik_rejections = 0, 0, 0
    termination = "max_steps"
    block = None
    try:
        for step in range(settings["max_steps"]):
            if handle is not None and not handle.is_running():
                termination = "viewer_closed"
                break
            p, q = env.tcp_pose
            offset = step % block_size
            if offset == 0:
                error_p = np.linalg.norm(p - controller.goal_p)
                error_r = np.linalg.norm(orientation_error(q, controller.goal_q))
                recent_twist = np.stack([controller.penultimate_action, controller.previous_action])
                if (error_p <= settings["position_tolerance"]
                        and np.rad2deg(error_r) <= settings["orientation_tolerance_deg"]
                        and twist_is_settled(recent_twist, settings)):
                    termination = "goal_reached"
                    break
                if settings["max_steps"] - step < block_size:
                    break
                plan_start_steps.append(step)
                if block_size == 1:
                    block = controller.command(p, q)[None]
                else:
                    block = controller.plan_block(p, q)
                plan_durations.append(controller.last_info["planning_seconds"])
                if block is None:
                    termination = "no_feasible_plan"
                    break
                if block_size > 1:
                    print(f"seed={seed} planning call={len(plan_start_steps)} step={step} block={block_size}", flush=True)
            action = block[offset]
            step_started = time.perf_counter()
            info = env.step_twist(action, settings["dt"])
            if not info["accepted"]:
                end_p, end_q = integrate(p,q,action,settings["dt"])
                if info["rejection_reason"] == "robot_ik":
                    ik_rejections += 1
                elif not env.wall_path_is_valid(p,q,end_p,end_q):
                    wall_rejections += 1
                else:
                    object_rejections += 1
                if block_size == 1:
                    controller.previous_action[:] = 0
                controller.nominal = None
                action = np.zeros(6)
            if block_size > 1:
                controller.record_execution(action)
                if info["accepted"] and offset + 1 == block_size:
                    controller.advance_nominal(block_size)
            p, q = env.tcp_pose
            positions.append(p)
            quats.append(q)
            actions.append(action)
            planning_times.append(plan_durations[-1] if offset == 0 else 0.)
            step_diagnostics.append({**controller.last_info, "planning_seconds": planning_times[-1],
                                     "plan_index": len(plan_start_steps) - 1, "plan_offset": offset,
                                     "replanned": offset == 0})
            if not info["accepted"]:
                step_diagnostics[-1]["emergency_hold"] = True
            volumes.append(geometry.exact_overlap_volume(p, q))
            clearances.append(env.wall_clearance(p, q))
            if handle is not None:
                with handle.lock():
                    handle.user_scn.ngeom = 0
                    draw_path(handle.user_scn, np.asarray(positions))
                handle.sync()
                time.sleep(max(0., settings["dt"] - (time.perf_counter() - step_started)))
            if (step + 1) % 20 == 0:
                print(f"seed={seed} step={step+1} pos={info['target_position_error_m']*1000:.3f} mm "
                      f"rot={np.rad2deg(info['target_orientation_error_rad']):.2f} deg "
                      f"overlap={volumes[-1]*1e9:.3f} mm^3", flush=True)
            if block_size > 1 and not info["accepted"]:
                termination = ("robot_ik_rejected" if info["rejection_reason"] == "robot_ik"
                               else "hard_constraint_rejected")
                break
    finally:
        if handle is not None:
            handle.close()
    positions, quats, actions = np.asarray(positions), np.asarray(quats), np.asarray(actions).reshape(-1, 6)
    # Audit swept states at <=0.25 mm / 1 deg resolution, using exact volume.
    swept_volumes, swept_clearances, swept_valid, swept_exposure = [], [], [], 0.
    object_sweeps, object_volumes = [], [geometry.exact_object_overlap_volume(positions[0],quats[0])]
    for p0, q0, p1, q1, action in zip(positions[:-1], quats[:-1], positions[1:], quats[1:], actions):
        count = max(1, int(np.ceil(np.linalg.norm(action[:3]) * settings["dt"] / .00025)),
                    int(np.ceil(np.linalg.norm(action[3:]) * settings["dt"] / np.deg2rad(1))))
        swept_valid.append(env.wall_path_is_valid(p0, q0, p1, q1))
        object_sweeps.append(env.object_path_is_valid(p0,q0,p1,q1))
        segment_volumes = [geometry.exact_overlap_volume(p0, q0)]
        for i in range(1, count + 1):
            p, q = integrate(p0, q0, action, settings["dt"] * i / count)
            volume = geometry.exact_overlap_volume(p, q)
            swept_volumes.append(volume)
            segment_volumes.append(volume)
            swept_clearances.append(env.wall_clearance(p, q))
            object_volumes.append(geometry.exact_object_overlap_volume(p,q))
        swept_exposure += float(np.trapz(segment_volumes, dx=settings["dt"] / count))
    endpoint = env.evaluate_pose(positions[-1], quats[-1])
    finished_block = len(actions) % block_size == 0 and termination not in {
        "hard_constraint_rejected", "robot_ik_rejected"}
    success = bool(finished_block and endpoint["target_position_error_m"] <= settings["position_tolerance"]
                   and np.rad2deg(endpoint["target_orientation_error_rad"]) <= settings["orientation_tolerance_deg"]
                   and twist_is_settled(actions[-2:], settings))
    if success:
        termination = "goal_reached"
    rotation_lengths = np.linalg.norm(orientation_error(quats[1:], quats[:-1]), axis=1)
    position_steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    if len(actions):
        changes = np.diff(np.vstack([np.zeros((1, 6)), actions]), axis=0) / settings["dt"]
    else:
        changes = np.zeros((1, 6))
    report = {
        "seed": seed, "success": success, "termination": termination,
        "steps": len(actions), "simulated_seconds": len(actions) * settings["dt"],
        "execution_steps_per_plan": block_size, "planning_calls": len(plan_start_steps),
        "plan_start_steps": plan_start_steps,
        "wall_clock_seconds": time.perf_counter() - started, "randomization": randomization,
        "position_error_mm": endpoint["target_position_error_m"] * 1000,
        "orientation_error_deg": float(np.rad2deg(endpoint["target_orientation_error_rad"])),
        "path_length_mm": float(position_steps.sum() * 1000),
        "straight_line_mm": float(np.linalg.norm(positions[0] - controller.goal_p) * 1000),
        "initial_to_final_straight_mm": float(np.linalg.norm(positions[0] - positions[-1]) * 1000),
        "angular_path_deg": float(np.rad2deg(rotation_lengths.sum())),
        "minimum_wall_clearance_mm": float(min([*clearances, *swept_clearances]) * 1000),
        "all_wall_sweeps_certified": bool(all(swept_valid)), "wall_command_rejections": wall_rejections,
        "all_object_obstacle_sweeps_certified": bool(all(object_sweeps)),
        "object_obstacle_command_rejections": object_rejections,
        "robot_ik_command_rejections": ik_rejections,
        "max_object_obstacle_overlap_mm3": float(max(object_volumes,default=0)*1e9),
        "soft_penalty_body": geometry.soft_penalty_body,
        "soft_body_volume_mm3": geometry.soft_volume*1e9,
        "emergency_holds": sum(item["emergency_hold"] for item in step_diagnostics),
        "initial_overlap_mm3": volumes[0] * 1e9,
        "final_overlap_mm3": volumes[-1] * 1e9,
        "max_overlap_mm3": float(max([*volumes, *swept_volumes], default=0) * 1e9),
        "mean_state_overlap_mm3": float(np.mean(volumes) * 1e9),
        "overlap_exposure_mm3_s": swept_exposure * 1e9,
        "max_translation_step_mm": float(position_steps.max(initial=0) * 1000),
        "max_rotation_step_deg": float(np.rad2deg(rotation_lengths.max(initial=0))),
        "max_linear_acceleration_m_s2": float(np.linalg.norm(changes[:, :3], axis=1).max(initial=0)),
        "max_angular_acceleration_rad_s2": float(np.linalg.norm(changes[:, 3:], axis=1).max(initial=0)),
        **jerk_statistics(actions, settings["dt"]),
        "mean_planning_seconds": float(np.mean(plan_durations)) if plan_durations else 0,
        "final_linear_speed_m_s": float(np.linalg.norm(actions[-1, :3])) if len(actions) else 0.,
        "final_angular_speed_rad_s": float(np.linalg.norm(actions[-1, 3:])) if len(actions) else 0.,
        "direct_baseline": direct_baseline(geometry, positions[0], quats[0], controller.goal_p, controller.goal_q, settings),
        "volume_method": "exact convex clipping of the rendered polygonal U; dense swept audit is sampled",
    }
    np.savez_compressed(output / "trajectory.npz", positions=positions, quaternions=quats, controls=actions,
                        times=np.arange(len(positions)) * settings["dt"], exact_overlap_m3=volumes,
                        wall_clearance_m=clearances, planning_seconds=planning_times,
                        plan_start_steps=np.asarray(plan_start_steps, dtype=int))
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "optimizer_log.json").write_text(json.dumps(step_diagnostics), encoding="utf-8")
    with (output / "trace.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "tcp_x_m", "tcp_y_m", "tcp_z_m", "qw", "qx", "qy", "qz",
                         "overlap_mm3", "wall_clearance_mm"])
        for i, (p, q, volume, clearance) in enumerate(zip(positions, quats, volumes, clearances)):
            writer.writerow([i * settings["dt"], *p, *q, volume * 1e9, clearance * 1000])
    if do_render:
        save_path_render(env, positions, quats, output)
    print(f"RESULT seed={seed} success={success} position={report['position_error_mm']:.3f} mm "
          f"angle={report['orientation_error_deg']:.2f} deg wall={report['minimum_wall_clearance_mm']:.2f} mm "
          f"max overlap={report['max_overlap_mm3']:.3f} mm^3", flush=True)
    return report


def replay(path, speed=1, seconds=None):
    from mujoco import viewer
    path = Path(path)
    env = TCPEnvironment(load_config(path.parent / "scene_config.json"))
    with np.load(path) as trajectory:
        positions, quats, times = trajectory["positions"], trajectory["quaternions"], trajectory["times"]
        if "ik_joint_positions_rad" in trajectory:
            joint_times = trajectory["ik_times"]
            indices = np.rint(times / (joint_times[1] - joint_times[0])).astype(int)
            arm_joints = trajectory["ik_joint_positions_rad"][indices]
        else:
            arm_joints = None
    if any(not env.motion_is_valid(p0, q0, p1, q1)
           for p0, q0, p1, q1 in zip(positions[:-1], quats[:-1], positions[1:], quats[1:])):
        raise ValueError("Saved trajectory violates a hard constraint in its scene snapshot")
    started = time.monotonic()
    with viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False) as handle:
        with handle.lock():
            configure_path_camera(handle.cam, env, positions, quats)
        while handle.is_running():
            for i, (p, q) in enumerate(zip(positions, quats)):
                if not handle.is_running() or (seconds is not None and time.monotonic() - started >= seconds):
                    return
                with handle.lock():
                    joints = arm_joints[i] if arm_joints is not None else None
                    if not env._place(env.data, p, q, arm_joints=joints, restart=i == 0):
                        raise RuntimeError(f"UR IK failed at replay frame {i}")
                    handle.user_scn.ngeom = 0
                    draw_path(handle.user_scn, positions[:i + 1])
                handle.sync()
                if i + 1 < len(times):
                    time.sleep((times[i + 1] - times[i]) / speed)
            time.sleep(1)


def summarize(reports):
    planning_calls = [r.get("planning_calls", r["steps"]) for r in reports]
    return {
        "episodes": len(reports), "successes": sum(r["success"] for r in reports),
        "success_rate": sum(r["success"] for r in reports) / len(reports),
        "all_wall_sweeps_certified": all(r["all_wall_sweeps_certified"] for r in reports),
        "all_object_obstacle_sweeps_certified": all(r["all_object_obstacle_sweeps_certified"] for r in reports),
        "maximum_object_obstacle_overlap_mm3": max(r["max_object_obstacle_overlap_mm3"] for r in reports),
        "total_object_obstacle_rejections": sum(r["object_obstacle_command_rejections"] for r in reports),
        "minimum_wall_clearance_mm": min(r["minimum_wall_clearance_mm"] for r in reports),
        "maximum_position_error_mm": max(r["position_error_mm"] for r in reports),
        "maximum_orientation_error_deg": max(r["orientation_error_deg"] for r in reports),
        "maximum_overlap_mm3": max(r["max_overlap_mm3"] for r in reports),
        "mean_peak_overlap_mm3": float(np.mean([r["max_overlap_mm3"] for r in reports])),
        "baseline_mean_peak_overlap_mm3": float(np.mean([r["direct_baseline"]["max_overlap_mm3"] for r in reports])),
        "total_overlap_exposure_mm3_s": sum(r["overlap_exposure_mm3_s"] for r in reports),
        "baseline_total_overlap_exposure_mm3_s": sum(r["direct_baseline"]["overlap_exposure_mm3_s"] for r in reports),
        "median_path_to_endpoint_straight_ratio": float(np.median([
            r["path_length_mm"] / max(r["initial_to_final_straight_mm"], 1e-9) for r in reports])),
        "total_planning_calls": sum(planning_calls),
        "mean_planning_seconds": sum(r["mean_planning_seconds"] * count
                                     for r, count in zip(reports, planning_calls)) / max(sum(planning_calls), 1),
        "total_wall_rejections": sum(r["wall_command_rejections"] for r in reports),
        "total_emergency_holds": sum(r["emergency_holds"] for r in reports),
        "reports": reports,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "view", "replay"), nargs="?", default="run")
    parser.add_argument("trajectory", nargs="?", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--planner-config", type=Path, default=ROOT / "mppi_config.json")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--speed", type=float, default=1)
    parser.add_argument("--seconds", type=float, help="Optional replay window duration")
    args = parser.parse_args()
    if args.command == "replay":
        if args.trajectory is None or args.speed <= 0 or (args.seconds is not None and args.seconds <= 0):
            parser.error("replay requires a trajectory.npz, --speed > 0, and --seconds > 0 when supplied")
        replay(args.trajectory, args.speed, args.seconds)
        return
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    cfg, settings = load_config(args.config), load_settings(args.planner_config)
    seed = settings["seed"] if args.seed is None else args.seed
    reports = []
    for episode in range(args.episodes):
        value = seed + episode
        reports.append(run_episode(cfg, settings, value, args.output / f"seed_{value:04d}",
                                   live=args.command == "view", do_render=not args.skip_render))
        summary = summarize(reports)
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
