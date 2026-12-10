"""Independent volume, randomization, SE(3), and hard-wall checks for MPPI."""

from copy import deepcopy
import unittest
from unittest.mock import Mock

import numpy as np

try:
    from .sim import TCPEnvironment, load_config
    from .planning_geometry import VolumeGeometry, integrate, rotation_matrices, orientation_error
    from .mppi import load_settings, randomize_initial_state, limit_action, MPPIController
    from .trajectory_opt import ContinuousIK, seed_trajectory
except ImportError:
    from sim import TCPEnvironment, load_config
    from planning_geometry import VolumeGeometry, integrate, rotation_matrices, orientation_error
    from mppi import load_settings, randomize_initial_state, limit_action, MPPIController
    from trajectory_opt import ContinuousIK, seed_trajectory


def fixture():
    cfg = load_config()
    cfg.pop("grippers", None)
    cfg.pop("constraints", None)
    cfg.pop("robot", None)
    cfg["object"].update(a=.01, b=.006, c=.02, tcp_end="positive_z",
                          initial_tcp_position=[.58, 0, .025],
                          initial_tcp_quaternion=[2**-.5, 0, -2**-.5, 0])
    cfg["obstacle"].update(length=.04, width=.016, band_width=.003, thickness=.01,
                            center_x=.63, center_y=0, center_z=.025, arc_segments=48)
    cfg["wall"].update(x=.65, clearance=.001)
    cfg["wall"].pop("base_z", None)
    cfg["target"].update(position=[.62, 0, .025], quaternion=[2**-.5, 0, -2**-.5, 0])
    return cfg


class GripperConstraintTests(unittest.TestCase):
    def setUp(self):
        config = fixture()
        finger = {"face_width": .022, "face_height": .032, "thickness": .02, "mass": .05}
        config["grippers"] = {"enabled": True, "layout": "fingertip", "gap": 0.,
                              "left": finger.copy(), "right": finger.copy()}
        config["constraints"] = {"object_obstacle_hard": True, "object_obstacle_clearance": .00005}
        self.env = TCPEnvironment(config)
        self.geometry = VolumeGeometry(self.env.config)
        self.goal = np.asarray(self.env.config["target"]["position"])
        self.q = np.asarray(self.env.config["target"]["quaternion"])

    def test_gripper_soft_overlap_allows_goal_but_object_sweep_blocks_direct_path(self):
        initial_p, initial_q = self.env.tcp_pose
        self.assertTrue(self.env.object_pose_is_valid(initial_p, initial_q))
        self.assertTrue(self.env.object_pose_is_valid(self.goal, self.q))
        self.assertFalse(self.env.set_tcp_pose(self.goal, self.q))
        self.assertFalse(bool(self.geometry.object_sweep_valid(initial_p, initial_q, self.goal, self.q)))
        for p in ([initial_p[0], 0, .045], [self.goal[0], 0, .045], self.goal):
            self.assertTrue(self.env.set_tcp_pose(p, self.q))
        self.assertAlmostEqual(self.geometry.exact_object_overlap_volume(self.goal, self.q), 0)
        self.assertGreater(self.geometry.exact_overlap_volume(self.goal, self.q), 0)
        self.assertGreater(float(self.geometry.volume_fraction(self.goal, self.q)), 0)
        self.assertEqual(self.env.data.ncon, 0)

    def test_fixed_endpoint_seed_preserves_unobstructed_straight_line(self):
        start_p, start_q = self.env.tcp_pose
        start_p[2] = .045
        self.assertTrue(self.env.set_tcp_pose(start_p, start_q))
        goal = self.goal + [0, .004, .02]
        settings = load_settings()
        del settings["weights"]["goal_pose"]
        seed, strategy = seed_trajectory(self.env, self.geometry, settings, (goal, self.q))
        p, q = seed.positions, seed.quats
        self.assertEqual(strategy, "straight")
        self.assertTrue(np.isfinite(seed.cost).all())
        np.testing.assert_allclose(p[[0, -1]], [start_p, goal], atol=1e-12)
        np.testing.assert_allclose(np.cross(p - start_p, goal - start_p), 0., atol=1e-12)
        np.testing.assert_allclose(q @ self.q, 1., atol=1e-12)

    def test_fixed_endpoint_seed_lifts_without_reversing_along_blocked_straight_line(self):
        settings = load_settings()
        del settings["weights"]["goal_pose"]
        seed, strategy = seed_trajectory(self.env, self.geometry, settings, (self.goal, self.q))
        p, q = seed.positions, seed.quats
        self.assertEqual(strategy, "local_avoidance")
        self.assertTrue(np.isfinite(seed.cost).all())
        self.assertGreater(p[:, 2].max(), self.goal[2])
        self.assertTrue(np.all(np.diff(p[:, 0]) >= -1e-12))
        np.testing.assert_allclose(p[:, 1], 0., atol=1e-12)
        self.assertTrue(all(self.env.motion_is_valid(a, b, c, d)
                            for a, b, c, d in zip(p[:-1], q[:-1], p[1:], q[1:])))

    def test_wall_rejects_when_only_gripper_reaches_it(self):
        p, q = np.array([.628, 0, .065]), np.array([2**-.5, 0, 0, 2**-.5])
        self.assertLess(p[0] + self.env.config["object"]["b"] / 2, self.env.config["wall"]["x"])
        self.assertTrue(self.env.object_pose_is_valid(p, q))
        self.assertFalse(self.env.wall_pose_is_valid(p, q))
        self.assertFalse(self.env.set_tcp_pose(p, q))

    def test_tcp_plane_matches_jaw_tips_and_object_back(self):
        model = self.env.model
        box = model.geom("object_box")
        self.assertAlmostEqual(box.pos[2] + box.size[2], 0.)
        for side, sign in (("left", 1), ("right", -1)):
            jaw = model.geom(f"gripper_{side}")
            self.assertAlmostEqual(jaw.pos[2] - jaw.size[2], 0.)
            self.assertAlmostEqual(sign * jaw.pos[1] - jaw.size[1], box.size[1])

    def test_mppi_cost_distinguishes_soft_contact_from_hard_rejection(self):
        settings = load_settings()
        settings.update(dt=.25, max_linear_speed=.2, max_linear_acceleration=1.)
        controller = MPPIController(self.env, settings)
        actions = np.zeros((2, 1, 6))
        actions[1, 0, 1] = .016  # Four millimeters sideways enters the blue band.
        costs, _ = controller.rollout(self.goal, self.q, actions)
        self.assertTrue(np.isfinite(costs[0]))
        self.assertTrue(np.isposinf(costs[1]))
        controller.settings["weights"]["overlap_volume_fraction"] = 0.
        no_soft_cost, _ = controller.rollout(self.goal, self.q, actions)
        self.assertGreater(costs[0], no_soft_cost[0])

    def test_gripper_surface_contact_has_positive_soft_cost(self):
        touching = self.goal + [0, 0, .016]
        above = touching + [0, 0, .001]
        self.assertEqual(self.geometry.exact_overlap_volume(touching, self.q), 0)
        fractions = self.geometry.gripper_soft_fraction(np.array([touching, above]),
                                                        np.array([self.q, self.q]), 1e-10)
        self.assertGreater(fractions[0], 0)
        self.assertEqual(fractions[1], 0)


class ContinuousIKTests(unittest.TestCase):
    def setUp(self):
        self.positions = np.array([[0., 0., 0.], [.004, 0., 0.]])
        self.quats = np.tile([1., 0., 0., 0.], (2, 1))

    def test_uses_previous_ik_solution_for_each_substep(self):
        initial = np.zeros(6)
        arm = Mock()
        arm.solve.side_effect = lambda p, q, previous: previous + .01
        ik = ContinuousIK(arm, initial, .08)
        joints = ik.trace(self.positions, self.quats)
        self.assertIsNotNone(joints)
        np.testing.assert_allclose(joints[:, 0], [0, .01, .02, .03, .04])
        for i, call in enumerate(arm.solve.call_args_list):
            np.testing.assert_allclose(call.args[0], [.001 * (i + 1), 0, 0])
            np.testing.assert_allclose(call.args[2], joints[i])
            self.assertFalse(call.kwargs)

    def test_rejects_joint_wrap_between_control_knots(self):
        initial = np.array([np.pi, 0., 0., 0., 0., 0.])
        arm = Mock()
        arm.solve.side_effect = [initial.copy(), initial - [2 * np.pi, 0, 0, 0, 0, 0]]
        ik = ContinuousIK(arm, initial, .08)
        self.assertIsNone(ik.trace(self.positions, self.quats))
        self.assertEqual(ik.rejections["joint_speed"], 1)
        self.assertEqual(arm.solve.call_count, 2)

    def test_rejects_unreachable_intermediate_pose(self):
        initial = np.zeros(6)
        arm = Mock()
        arm.solve.side_effect = [initial.copy(), None]
        ik = ContinuousIK(arm, initial, .08)
        self.assertIsNone(ik.trace(self.positions, self.quats))
        self.assertEqual(ik.rejections["no_solution"], 1)


class MPPIGeometryTests(unittest.TestCase):
    def setUp(self):
        self.config = fixture()
        self.geometry = VolumeGeometry(self.config)
        self.q = np.asarray(self.config["target"]["quaternion"])

    def test_exact_volume_increases_with_overlap_not_just_a_binary_hit(self):
        values = [self.geometry.exact_overlap_volume(np.array([.62, y, .025]), self.q)
                  for y in (0, .002, .003, .004, .005)]
        np.testing.assert_allclose(np.array(values) * 1e9, [0, 0, 200, 400, 600], atol=1e-8)

    def test_fully_contained_object_volume(self):
        config = deepcopy(self.config)
        config["obstacle"].update(length=.2, width=.1, band_width=.02, thickness=.1, center_x=.55)
        geometry = VolumeGeometry(config)
        actual = geometry.exact_overlap_volume(np.array([.60, .04, .025]), self.q)
        self.assertAlmostEqual(actual / geometry.object_volume, 1, places=10)

    def test_cap_and_rotated_volume_match_dense_independent_quadrature(self):
        dense = VolumeGeometry(self.config, grid=(30, 24, 60), smoothing=0)
        cases = [(np.array([.607, .001, .025]), self.q),
                 (np.array([.618, .005, .026]), np.array([.5, -.5, -.5, .5]))]
        for p, q in cases:
            exact = self.geometry.exact_overlap_volume(p, q)
            sampled = float(dense.volume_fraction(p, q, smooth=False)) * dense.object_volume
            self.assertLess(abs(exact - sampled) / dense.object_volume, .012)
            self.assertGreater(exact, 0)

    def test_batched_sweep_never_certifies_a_wall_intersection(self):
        env = TCPEnvironment(self.config)
        rng = np.random.default_rng(21)
        count = 150
        p = np.column_stack([rng.uniform(.62, .648, count), np.zeros(count), np.full(count, .025)])
        q = rng.normal(size=(count, 4))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        velocity = rng.normal(size=(count, 6)) * [.02, .02, .02, 2, 2, 2]
        p1, q1 = integrate(p, q, velocity, .08)
        certified = self.geometry.wall_sweep_valid(p, q, p1, q1)
        self.assertGreater(certified.sum(), 0)
        for i in np.flatnonzero(certified):
            self.assertTrue(env.wall_path_is_valid(p[i], q[i], p1[i], q1[i]))
            for fraction in np.linspace(0, 1, 21):
                pi, qi = integrate(p[i], q[i], velocity[i], .08 * fraction)
                self.assertGreater(env.wall_clearance(pi, qi), self.config["wall"]["clearance"])

    def test_batch_kinematics_agree_with_environment_world_twist(self):
        env = TCPEnvironment(self.config)
        action = np.array([.003, -.002, .001, .2, -.3, .4])
        expected_p, expected_q = integrate(*env.tcp_pose, action, .08)
        self.assertTrue(env.step_twist(action, .08)["accepted"])
        np.testing.assert_allclose(env.tcp_pose[0], expected_p, atol=1e-12)
        np.testing.assert_allclose(rotation_matrices(env.tcp_pose[1]), rotation_matrices(expected_q), atol=1e-12)

    def test_random_initialization_is_reproducible_and_varies_all_six_dof(self):
        settings = load_settings()
        states = []
        for seed in range(12):
            env = TCPEnvironment(self.config)
            randomize_initial_state(env, settings, np.random.default_rng(seed))
            p, q = env.tcp_pose
            self.assertTrue(env.wall_pose_is_valid(p, q))
            states.append(np.r_[p, orientation_error(q, self.q)])
        states = np.asarray(states)
        self.assertTrue(np.all(np.ptp(states[:, :3], axis=0) > .01))
        self.assertTrue(np.all(np.ptp(states[:, 3:], axis=0) > 1))
        for _ in range(2):
            env = TCPEnvironment(self.config)
            randomize_initial_state(env, settings, np.random.default_rng(0))
            np.testing.assert_allclose(np.r_[env.tcp_pose[0], orientation_error(env.tcp_pose[1], self.q)], states[0])

    def test_action_norm_and_acceleration_limits(self):
        settings = load_settings()
        previous = np.zeros((3, 6))
        for _ in range(20):
            action = limit_action(np.full((3, 6), 100.), previous, settings)
            delta = action - previous
            self.assertTrue(np.all(np.linalg.norm(action[:, :3], axis=1) <= settings["max_linear_speed"] + 1e-12))
            self.assertTrue(np.all(np.linalg.norm(action[:, 3:], axis=1) <= settings["max_angular_speed"] + 1e-12))
            self.assertTrue(np.all(np.linalg.norm(delta[:, :3], axis=1) <= settings["max_linear_acceleration"] * settings["dt"] + 1e-12))
            self.assertTrue(np.all(np.linalg.norm(delta[:, 3:], axis=1) <= settings["max_angular_acceleration"] * settings["dt"] + 1e-12))
            previous = action

    def test_jerk_cost_uses_acceleration_before_the_prediction_window(self):
        env = TCPEnvironment(self.config)
        settings = load_settings()
        settings["weights"] = {name: float(name == "control_jerk") for name in settings["weights"]}
        controller = MPPIController(env, settings)
        controller.previous_action[0] = .006  # The executed motion was accelerating forwards.
        candidates = np.zeros((2, 1, 6))
        candidates[0, 0, 0] = .012  # Continue the acceleration.
        # The second candidate reverses acceleration by returning to zero speed.
        costs, _ = controller.rollout(*env.tcp_pose, candidates)
        self.assertLess(costs[0], costs[1])

    def test_actual_action_guard_rejects_bad_sample_averaging(self):
        config = deepcopy(self.config)
        config["object"].update(initial_tcp_position=[.6455, 0, .025],
                                initial_tcp_quaternion=[2**-.5, 0, 0, 2**-.5])
        env = TCPEnvironment(config)
        settings = load_settings()
        settings.update(samples=8, horizon=3, iterations=1)
        controller = MPPIController(env, settings, seed=0)

        def faulty_prediction(p, q, actions):
            bad = np.zeros_like(actions)
            bad[..., 0] = settings["max_linear_speed"]
            return np.zeros(len(actions)), bad

        # Even a faulty or non-convex averaging result cannot bypass execution safety.
        controller.rollout = faulty_prediction
        before = env.data.qpos.copy()
        action = controller.command(*env.tcp_pose)
        self.assertTrue(controller.last_info["emergency_hold"])
        self.assertTrue(env.step_twist(action, settings["dt"])["accepted"])
        np.testing.assert_array_equal(env.data.qpos, before)

    def test_block_refuses_a_horizon_without_a_certified_candidate(self):
        env = TCPEnvironment(self.config)
        settings = load_settings()
        settings.update(samples=8, horizon=3, execution_steps=3, iterations=1)
        controller = MPPIController(env, settings, seed=0)
        controller.rollout = lambda p, q, actions: (np.full(len(actions), np.inf), actions.copy())
        before = env.data.qpos.copy()
        self.assertIsNone(controller.plan_block(*env.tcp_pose))
        np.testing.assert_array_equal(controller.previous_action, np.zeros(6))
        np.testing.assert_array_equal(env.data.qpos, before)


if __name__ == "__main__":
    unittest.main()
