"""Geometry and control checks; run with python -m unittest discover -s mppi_test -v."""

from copy import deepcopy
import unittest

import mujoco
import numpy as np

try:
    from .sim import TCPEnvironment, load_config, quaternion, rotation_matrix
except ImportError:
    from sim import TCPEnvironment, load_config, quaternion, rotation_matrix


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Fixed geometry cases must not depend on the user's editable scene.
        config = {
            "object": {"a": .045, "c": .22, "mass": .15,
                       "initial_tcp_position": [-.39, -.31, .42],
                       "initial_tcp_quaternion": [.7071067811865476, 0, .7071067811865476, 0]},
            "obstacle": {"length": .9, "width": .38, "band_width": .045, "thickness": .24,
                         "center_x": .2, "center_y": 0, "center_z": .42, "arc_segments": 48},
            "wall": {"x": .65, "visual_width": 1.15, "visual_height": .95,
                     "visual_thickness": .035, "clearance": .001},
            "target": {"position": [.48, 0, .42],
                       "quaternion": [.7071067811865476, 0, .7071067811865476, 0]},
        }
        cls.env = TCPEnvironment(config)

    def setUp(self):
        self.env.reset()

    def test_six_dof_and_tcp_at_end_face(self):
        e = self.env
        self.assertEqual((e.model.nq, e.model.nv), (7, 6))
        p, q = e.tcp_pose
        np.testing.assert_allclose(e.data.site("tcp").xpos, p, atol=1e-12)
        expected = p - rotation_matrix(q)[:, 2] * e.config["object"]["c"] / 2
        np.testing.assert_allclose(e.data.geom("object_box").xpos, expected, atol=1e-12)
        np.testing.assert_allclose(e.model.geom("object_box").size,
                                   [e.config["object"]["a"] / 2,
                                    e.config["object"].get("b", e.config["object"]["a"]) / 2,
                                    e.config["object"]["c"] / 2])

    def test_target_is_inside_empty_corridor(self):
        e = self.env
        target = e.config["target"]
        info = e.evaluate_pose(target["position"], target["quaternion"])
        self.assertFalse(info["soft_intersection"])
        self.assertTrue(info["wall_valid"])
        self.assertAlmostEqual(info["soft_separating_axis_gap_m"], .1225)
        self.assertAlmostEqual(info["target_position_error_m"], 0)
        self.assertAlmostEqual(info["target_orientation_error_rad"], 0)

    def test_full_box_overlap_even_when_tcp_is_in_clear_corridor(self):
        e = self.env
        q = e.config["target"]["quaternion"]
        # TCP lies below the inner edge y=.145; a side of the box extends into it.
        info = e.evaluate_pose([.3, .13, .42], q)
        self.assertTrue(info["soft_intersection"])
        self.assertGreater(info["soft_penetration_m"], 0)
        # TCP is well inside the corridor; the rear end intersects the curved band.
        self.assertTrue(e.evaluate_pose([0, 0, .42], q)["soft_intersection"])

    def test_soft_overlap_is_allowed_and_has_no_physical_contacts(self):
        e = self.env
        q = e.config["target"]["quaternion"]
        self.assertTrue(e.set_tcp_pose([.3, .165, .42], q))
        self.assertTrue(e.evaluate_pose(*e.tcp_pose)["soft_intersection"])
        self.assertEqual(e.data.ncon, 0)
        for geom in e.soft_geoms:
            self.assertEqual(e.model.geom_contype[geom], 0)
            self.assertEqual(e.model.geom_conaffinity[geom], 0)

    def test_obstacle_has_finite_vertical_thickness(self):
        q = self.env.config["target"]["quaternion"]
        self.assertFalse(self.env.evaluate_pose([.3, .165, .8], q)["soft_intersection"])

    def test_queries_do_not_change_state(self):
        e = self.env
        before = e.data.qpos.copy()
        e.evaluate_pose([.7, .1, .5], [1, 0, 0, 0])
        np.testing.assert_array_equal(e.data.qpos, before)

    def test_wall_checks_whole_body_and_rejects_without_mutating(self):
        e = self.env
        before = e.data.qpos.copy()
        # TCP is left of x=.65, but the cross section intersects the wall.
        self.assertFalse(e.set_tcp_pose([.64, 0, .42], [1, 0, 0, 0]))
        self.assertFalse(e.set_tcp_pose([.65, 0, .42], e.config["target"]["quaternion"]))
        self.assertFalse(e.set_tcp_pose([.649, 0, .42], e.config["target"]["quaternion"]))
        np.testing.assert_array_equal(e.data.qpos, before)

    def test_wall_blocks_rotation_sweep_even_with_valid_endpoints(self):
        e = self.env
        p, q0, q1 = [.50, 0, .42], [1, 0, 0, 0], [0, 0, -1, 0]
        self.assertTrue(e.wall_pose_is_valid(p, q0))
        self.assertTrue(e.wall_pose_is_valid(p, q1))
        self.assertFalse(e.wall_path_is_valid(p, q0, p, q1))

    def test_wall_is_an_infinite_half_space(self):
        self.assertFalse(self.env.wall_pose_is_valid([.8, 5, 5], [1, 0, 0, 0]))

    def test_wall_geometry_and_analytic_clearance_agree(self):
        e = self.env
        self.assertTrue(e.set_tcp_pose([.3, 0, .6], quaternion([.9, .1, .2, .3])))
        result = mujoco.mj_geomDistance(e.model, e.data, e.object_geom,
                                        e.model.geom("wall_collision").id, 10, None)
        self.assertAlmostEqual(result, e.wall_clearance(*e.tcp_pose), places=9)

    def test_all_six_twist_axes(self):
        e = self.env
        for axis in range(6):
            e.reset()
            p, q = e.tcp_pose
            action = np.zeros(6)
            action[axis] = .1
            self.assertTrue(e.step_twist(action, .1)["accepted"])
            after_p, after_q = e.tcp_pose
            if axis < 3:
                delta = np.zeros(3)
                delta[axis] = .01
                np.testing.assert_allclose(after_p - p, delta, atol=1e-12)
                np.testing.assert_allclose(after_q, q, atol=1e-12)
            else:
                np.testing.assert_allclose(after_p, p, atol=1e-12)
                self.assertGreater(np.linalg.norm(after_q - q), .001)

    def test_full_turn_twist_cannot_skip_wall(self):
        e = self.env
        self.assertTrue(e.set_tcp_pose([.5, 0, .42], [1, 0, 0, 0]))
        before = e.data.qpos.copy()
        self.assertFalse(e.step_twist([0, 0, 0, 0, -2 * np.pi, 0], 1)["accepted"])
        np.testing.assert_array_equal(e.data.qpos, before)

    def test_changed_dimensions_and_target_pose(self):
        config = deepcopy(self.env.config)
        config["object"].update(a=.03, c=.3)
        config["obstacle"].update(length=1.1, width=.5, band_width=.03, thickness=.16, arc_segments=32)
        env = TCPEnvironment(config)
        self.assertEqual(len(env.soft_prisms), 34)
        target = config["target"]
        self.assertTrue(env.set_tcp_pose(target["position"], target["quaternion"]))
        self.assertFalse(env.evaluate_pose(*env.tcp_pose)["soft_intersection"])

    def test_rectangular_cross_section_overlap_depends_on_roll(self):
        config = deepcopy(self.env.config)
        config["object"]["b"] = .01
        env = TCPEnvironment(config)
        np.testing.assert_allclose(env.model.geom("object_box").size, [.0225, .005, .11])
        p = [.3, .13, .42]
        # Narrow local Y fits below the band; a 90-degree axial roll brings
        # the wide local X face into it while the TCP and long axis stay fixed.
        self.assertFalse(env.evaluate_pose(p, config["target"]["quaternion"])["soft_intersection"])
        self.assertTrue(env.evaluate_pose(p, [.5, .5, .5, .5])["soft_intersection"])

    def test_rectangular_cross_section_wall_matches_mujoco_after_rotation(self):
        config = deepcopy(self.env.config)
        config["object"]["b"] = .01
        env = TCPEnvironment(config)
        q = quaternion([1, 0, 0, 1])  # Local Y points towards world -X.
        self.assertTrue(env.set_tcp_pose([.64, 0, .42], q))
        clearance = env.wall_clearance(*env.tcp_pose)
        self.assertAlmostEqual(clearance, .005)
        measured = mujoco.mj_geomDistance(env.model, env.data, env.object_geom,
                                          env.model.geom("wall_collision").id, 10, None)
        self.assertAlmostEqual(measured, clearance, places=9)
        wide_config = deepcopy(config)
        wide_config["object"]["b"] = .06  # b may also exceed a, provided both are shorter than c.
        wide = TCPEnvironment(wide_config)
        self.assertFalse(wide.wall_pose_is_valid([.64, 0, .42], q))

    def opposite_end_env(self):
        config = deepcopy(self.env.config)
        obj = config["object"]
        obj["tcp_end"] = "negative_z"
        obj["initial_tcp_position"] = (np.array(obj["initial_tcp_position"])
                                       - rotation_matrix(obj["initial_tcp_quaternion"])[:, 2] * obj["c"]).tolist()
        config["target"]["quaternion"] = [.7071067811865476, 0, -.7071067811865476, 0]
        return TCPEnvironment(config)

    def test_opposite_tcp_end_preserves_initial_body_and_geometry_queries(self):
        previous, changed = self.env, self.opposite_end_env()
        np.testing.assert_allclose(changed.data.geom("object_box").xpos,
                                   previous.data.geom("object_box").xpos, atol=1e-12)
        np.testing.assert_allclose(changed.data.geom("object_box").xmat,
                                   previous.data.geom("object_box").xmat, atol=1e-12)
        np.testing.assert_allclose(changed.data.site("tcp").xpos, [-.61, -.31, .42], atol=1e-12)
        q = previous.config["target"]["quaternion"]
        old_tcp = np.array([.3, .13, .42])
        new_tcp = old_tcp - rotation_matrix(q)[:, 2] * previous.config["object"]["c"]
        old_metrics = previous.evaluate_pose(old_tcp, q)
        new_metrics = changed.evaluate_pose(new_tcp, q)
        self.assertTrue(new_metrics["soft_intersection"])
        for key in ("soft_penetration_m", "soft_separating_axis_gap_m", "wall_clearance_m"):
            self.assertAlmostEqual(new_metrics[key], old_metrics[key])

    def test_opposite_tcp_end_wall_and_rotation_center(self):
        e = self.opposite_end_env()
        q = e.config["object"]["initial_tcp_quaternion"]
        self.assertFalse(e.set_tcp_pose([.5, 0, .42], q))  # Far end would reach x=.72.
        p0, q0 = e.tcp_pose
        self.assertTrue(e.step_twist([0, 0, 0, .2, 0, 0], .1)["accepted"])
        p1, q1 = e.tcp_pose
        np.testing.assert_allclose(p1, p0, atol=1e-12)
        self.assertGreater(np.linalg.norm(q1 - q0), .001)
        np.testing.assert_allclose(e.data.geom("object_box").xpos,
                                   p1 + rotation_matrix(q1)[:, 2] * e.config["object"]["c"] / 2,
                                   atol=1e-12)
        self.assertFalse(e.wall_path_is_valid([.5, 0, .42], [1, 0, 0, 0],
                                              [.5, 0, .42], [0, 0, 1, 0]))

    def test_invalid_inputs_and_configuration(self):
        e = self.env
        for position, q in (([np.nan, 0, 0], [1, 0, 0, 0]), ([0, 0, 0], [0, 0, 0, 0])):
            with self.assertRaises(ValueError):
                e.set_tcp_pose(position, q)
        config = load_config()
        config["object"]["a"] = config["object"]["c"]
        with self.assertRaises(ValueError):
            TCPEnvironment(config)
        for invalid_b in (0, -.01, np.nan, self.env.config["object"]["c"]):
            config = deepcopy(self.env.config)
            config["object"]["b"] = invalid_b
            with self.assertRaises(ValueError):
                TCPEnvironment(config)
        config = deepcopy(self.env.config)
        config["object"]["tcp_end"] = "invalid_end"
        with self.assertRaises(ValueError):
            TCPEnvironment(config)


class RobotSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = TCPEnvironment()

    def setUp(self):
        self.env.reset()

    def test_robot_alignment_and_task_frame(self):
        env = self.env
        matrix = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        for site in ("tcp", "target_tcp", "ur_tcp"):
            np.testing.assert_allclose(env.data.site(site).xmat.reshape(3, 3), matrix, atol=1e-7)
        p, q = env.tcp_pose
        np.testing.assert_allclose(p, [.58, 0., .375])
        self.assertGreater(env.data.body("forearm_link").xpos[2], p[2])
        np.testing.assert_allclose(env.data.geom("object_box").xpos, p + [.01, 0., 0.])
        np.testing.assert_allclose(env.data.body("wall").xpos, [.65, 0., .37])
        self.assertTrue(env.set_tcp_pose(p + [0., .005, .01], q))
        self.assertLessEqual(env.robot_tcp_error()["position_m"], 1.1e-8)
        self.assertLessEqual(env.robot_tcp_error()["orientation_rad"], 1.1e-7)

    def test_arm_import_has_only_robot_geometries_and_disabled_contacts(self):
        model = self.env.model
        bodies = [model.body(i).name for i in range(model.nbody)]
        self.assertNotIn("hole", bodies)
        self.assertNotIn("base_platform", bodies)
        self.assertEqual(model.ncam, 0)
        base_id = model.body("base_link").id
        arm_geoms = model.geom_bodyid >= base_id
        self.assertGreater(np.count_nonzero(arm_geoms), 0)
        self.assertFalse(model.geom_contype[arm_geoms].any())
        self.assertFalse(model.geom_conaffinity[arm_geoms].any())
        self.assertNotEqual(model.geom("object_box").contype[0], 0)
        self.assertNotEqual(model.geom("gripper_left").contype[0], 0)

    def test_unreachable_pose_keeps_proxy_and_arm_aligned(self):
        env = self.env
        before = env.data.qpos.copy()
        self.assertFalse(env.set_tcp_pose([-2., 0., .375], env.tcp_pose[1]))
        self.assertEqual(env.last_rejection, "robot_ik")
        np.testing.assert_array_equal(env.data.qpos, before)


if __name__ == "__main__":
    unittest.main()
