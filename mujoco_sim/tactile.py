"""在独立窗口中对照显示两路 Xense 实物观测与 MuJoCo/Xensim 仿真。"""

import os
from pathlib import Path

import mujoco
import numpy as np

from xense.utils.visualization import (
    WINDOW_TITLE,
    physical_display_frames,
    tactile_canvas,
)

CAMERA_NAMES = ("xense_camera_1", "xense_camera_2")
DEPTH_SIZE = (100, 175)  # (width, height), 与 Xensim 校准网格的长宽比一致。
TACTILE_IMAGE_SIZE = (120, 210)  # (width, height), 独立窗口内会整数倍放大。
CAMERA_TO_SURFACE_M = 0.010
MIN_PENETRATION_MM = -2.0
NO_CONTACT_MM = 0.2


def orthographic_depth_m(raw_depth, near_m, far_m):
    """将 mjDEPTH_ZEROFAR 的 reversed-Z 正交深度转为相机距离（m）。"""
    return far_m - np.asarray(raw_depth) * (far_m - near_m)


def reshape_force_grid(force, grid_shape):
    """将 Xensim 的扁平节点力恢复为二维 FEM 网格，同时接受未来的网格形式输出。"""
    force = np.asarray(force, dtype=np.float32)
    grid_shape = tuple(int(size) for size in grid_shape)
    if len(grid_shape) != 2 or any(size <= 0 for size in grid_shape):
        raise ValueError(f"FEM 力场网格尺寸非法：{grid_shape}")
    expected = (*grid_shape, 3)
    if force.shape == (int(np.prod(grid_shape)), 3):
        force = force.reshape(expected)
    elif force.shape != expected:
        raise RuntimeError(
            f"Xensim 分布力形状非法：{force.shape}，期望 {expected} 或扁平节点数组"
        )
    return np.ascontiguousarray(force)


class OrthographicDepthRenderer:
    """使用 MuJoCo reversed-Z 缓冲获取正交相机的米制深度。"""

    def __init__(self, model, width, height):
        self.model = model
        self.width = int(width)
        self.height = int(height)
        self._gl_context = None
        self._render_context = None
        try:
            self._gl_context = mujoco.GLContext(self.width, self.height)
            self._gl_context.make_current()
            self._scene = mujoco.MjvScene(model, maxgeom=10000)
            self._option = mujoco.MjvOption()
            # 组 2/3 是机器人外观和碰撞体，触觉相机只观察外部工件。
            self._option.geomgroup[2] = 0
            self._option.geomgroup[3] = 0
            self._option.sitegroup[:] = 0
            self._render_context = mujoco.MjrContext(
                model, mujoco.mjtFontScale.mjFONTSCALE_100.value
            )
            self._render_context.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
        except Exception:
            self.close()
            raise
        self._viewport = mujoco.MjrRect(0, 0, self.width, self.height)
        self._raw_depth = np.empty((self.height, self.width), dtype=np.float32)

    def render(self, data, camera_name):
        camera_id = self.model.camera(camera_name).id
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = camera_id
        self._gl_context.make_current()
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._render_context)
        mujoco.mjv_updateScene(
            self.model,
            data,
            self._option,
            None,
            camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            self._scene,
        )
        mujoco.mjr_render(self._viewport, self._scene, self._render_context)
        mujoco.mjr_readPixels(
            None, self._raw_depth, self._viewport, self._render_context
        )

        extent = self.model.stat.extent
        near = np.float32(self.model.vis.map.znear * extent)
        far = np.float32(self.model.vis.map.zfar * extent)
        depth_m = orthographic_depth_m(self._raw_depth, near, far)
        return np.ascontiguousarray(np.flipud(depth_m))

    def close(self):
        if self._render_context is not None:
            if self._gl_context is not None:
                self._gl_context.make_current()
            self._render_context.free()
            self._render_context = None
        if self._gl_context is not None:
            self._gl_context.free()
            self._gl_context = None


class TactileView:
    """采集两路 Xensim 与实物观测，并在同一独立窗口中显示。"""

    def __init__(
        self,
        model,
        sensor_model="fem",
        *,
        real_enabled=True,
        serials=None,
        reader_python=None,
        tactile_hz=10.0,
        infer_mode="fast",
    ):
        import cv2
        from xensim import PROJ_DIR
        from xensim.core import FemSensor

        # OpenCV wheel 会将 Qt 字体目录指向包内不存在的路径；Qt 初始化前改用系统字体。
        system_fonts = Path("/usr/share/fonts/truetype")
        if system_fonts.is_dir():
            os.environ["QT_QPA_FONTDIR"] = str(system_fonts)

        if sensor_model != "fem":
            raise ValueError(
                "深度、marker 位移、分布力和合力的完整显示要求 Xensim FEM 模式"
            )
        self.sensor_model = sensor_model
        self._cv2 = cv2
        self._window_created = False
        self._window_closed = False
        self._real = None
        self._real_frames = None
        self._simulated_frames = None
        self._sim_marker_reference = [None, None]
        self._real_max_age_s = max(2.0, 5 / float(tactile_hz))

        for name in CAMERA_NAMES:
            camera = model.camera(name)
            if camera.id < 0:
                raise RuntimeError(f"MuJoCo 场景缺少触觉相机 {name}")
            if (
                model.cam_projection[camera.id]
                != mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC
            ):
                raise RuntimeError(f"触觉相机 {name} 必须是正交投影")

        self._renderer = None
        self._sensors = []
        try:
            width, height = DEPTH_SIZE
            self._renderer = OrthographicDepthRenderer(model, width, height)
            calibration = Path(PROJ_DIR) / "assets/fem/g1-ws_table.npz"
            fem_model = Path(PROJ_DIR) / "assets/fem/g1-ws.npz"
            with np.load(fem_model) as archive:
                self._force_grid_shape = tuple(
                    int(size) for size in archive["mesh_shape"]
                )
            for index in (1, 2):
                sensor = FemSensor(
                    calibration,
                    fem_model,
                    depth_size=DEPTH_SIZE,
                    render_size=TACTILE_IMAGE_SIZE,
                    visible=False,
                    title=f"XENSE {index}",
                )
                sensor.set_sim(show_marker=True, smooth_norm=5, bg_color=True)
                self._sensors.append(sensor)
            self._sensors = tuple(self._sensors)
            if real_enabled:
                from xense import PhysicalTactileClient

                self._real = PhysicalTactileClient(
                    serials=serials,
                    python_executable=reader_python,
                    hz=tactile_hz,
                    infer_mode=infer_mode,
                ).start()
        except Exception:
            self.close()
            raise

    def calibrate(self):
        """以 MuJoCo 主窗口打开后的当前状态建立实物与仿真参考。"""
        self._sim_marker_reference = [None, None]
        if self._real is not None:
            batch = self._real.calibrate()
            self._real_frames = physical_display_frames(batch)

    def update(self, data):
        frames = []
        for index, (camera_name, sensor) in enumerate(zip(CAMERA_NAMES, self._sensors)):
            depth_m = self._renderer.render(data, camera_name)
            penetration_mm = (depth_m - CAMERA_TO_SURFACE_M) * 1000
            # Xensim 以负值表示压入；限制到线弹性模型和无接触所需的有效范围。
            penetration_mm = np.clip(
                penetration_mm, MIN_PENETRATION_MM, NO_CONTACT_MM
            ).astype(np.float32, copy=False)
            sensor.step(penetration_mm, nstep=1)
            image = np.asarray(sensor.get_image())
            expected = (TACTILE_IMAGE_SIZE[1], TACTILE_IMAGE_SIZE[0], 3)
            if image.shape != expected or image.dtype != np.uint8:
                raise RuntimeError(
                    f"Xensim 返回图像 {image.shape}/{image.dtype}，期望 {expected}/uint8"
                )
            marker = np.asarray(sensor.get_marker(), dtype=np.float32)
            if self._sim_marker_reference[index] is None:
                self._sim_marker_reference[index] = marker.copy()
            marker_displacement = (
                marker[..., :2] - self._sim_marker_reference[index][..., :2]
            )
            force = reshape_force_grid(sensor.get_force(), self._force_grid_shape)
            frames.append(
                {
                    "source": "simulated",
                    "title": f"SIM S{index + 1} - FEM",
                    "image_bgr": np.ascontiguousarray(image[:, :, ::-1]),
                    "depth_mm": np.ascontiguousarray(
                        np.asarray(sensor.get_depth(), dtype=np.float32)
                    ),
                    "marker_displacement": np.ascontiguousarray(marker_displacement),
                    "force": force,
                    "resultant": np.ascontiguousarray(force.reshape(-1, 3).sum(axis=0)),
                }
            )
        self._simulated_frames = tuple(frames)
        if self._real is not None:
            batch = self._real.latest(max_age_s=self._real_max_age_s)
            self._real_frames = physical_display_frames(batch)

    def show(self):
        if self._simulated_frames is None:
            raise RuntimeError("触觉图像尚未更新")
        if self._window_closed:
            return
        if (
            self._window_created
            and self._cv2.getWindowProperty(WINDOW_TITLE, self._cv2.WND_PROP_VISIBLE)
            < 1
        ):
            self._window_closed = True
            return

        canvas = tactile_canvas(self._real_frames, self._simulated_frames)
        if not self._window_created:
            self._cv2.namedWindow(WINDOW_TITLE, self._cv2.WINDOW_NORMAL)
            self._cv2.resizeWindow(WINDOW_TITLE, canvas.shape[1], canvas.shape[0])
            self._window_created = True
        self._cv2.imshow(WINDOW_TITLE, canvas)
        self._cv2.waitKey(1)

    def close(self):
        if getattr(self, "_window_created", False) and not self._window_closed:
            try:
                self._cv2.destroyWindow(WINDOW_TITLE)
                self._cv2.waitKey(1)
            except self._cv2.error:
                pass
        self._window_created = False
        if self._real is not None:
            self._real.close()
            self._real = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        # Xensim 统一管理其隐藏 GLFW 窗口；主 MuJoCo viewer 退出后再集中销毁。
        if self._sensors:
            self._sensors[0].destroyAll()
            self._sensors = ()
