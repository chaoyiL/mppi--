"""MuJoCo 线激光轮廓仪仿真：几何遮挡、三角测量误差与扫描采样。

本模块只做 **离线传感器模型**，不连接设备。它把 MuJoCo 已经渲染出的
理想深度/分割当作“真实表面”，再叠加线激光的主要误差机制：

* 三角测量灵敏度 ``dz = z^2 / (b f) * d_px``；
* 光条中心噪声、散斑、低频漂移、逐 profile 偏置和纹波；
* 激光器与相机基线造成的单侧遮挡阴影（用 MuJoCo ``mj_multiRay`` 批量测试）；
* 入射/观察角过大时的低信噪比缺失、连续空洞、随机 dropout；
* 轮廓边缘混合像素、飞点/ghost；
* 扫描方向 profile 间距、亚像素抖动、足迹、曝光运动、尺度误差和丢 profile；
* 深度量化。

这不是 D4500 DLP 结构光标定模型，也不是真实线激光的出厂参数；参数是工程
近似。RGB 仍来自同一俯视相机，因此生产 ``cad_grasp`` 的色边 target 仍可工作；
不要把本模型的结果当成纯线激光点云或实机精度认证。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Final

import cv2
import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d

from . import constants

__all__ = [
    "LINE_LASER_PROFILES",
    "LineLaserConfig",
    "LineLaserProfile",
    "simulate_line_laser",
]

# 只命中组 0 的工件/台面外观网格（含模块精确三角面）；机器人外观组 2 /
# 碰撞组 3 不参与激光遮挡，避免把停在扫描单元外的 UR5 当成遮挡物。
_LASER_GEOMGROUP: Final[np.ndarray] = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)


@dataclass(frozen=True)
class LineLaserProfile:
    """一组线激光误差参数；长度单位 m，角度单位 deg。"""

    centroid_sigma_px: float
    speckle_sigma_m: float
    drift_sigma_m: float
    profile_sigma_m: float
    ripple_amplitude_m: float
    ripple_period_m: float
    cluster_dropout: float
    random_dropout: float
    edge_dropout: float
    angle_dropout: float
    edge_mix: float
    line_width_m: float
    scan_pitch_m: float
    scan_jitter_m: float
    scan_footprint_m: float
    scan_motion_blur_m: float
    scan_scale_error: float
    profile_dropout: float
    ghost: float
    quantization_m: float
    incidence_limit_deg: float
    incidence_softness_deg: float
    view_limit_deg: float
    view_softness_deg: float


@dataclass(frozen=True)
class LineLaserConfig:
    """一次扫描的配置；``profile`` 是误差档位，不是 Gaussian profile。"""

    profile: str = "nominal"
    scan_axis: str = "y"
    scan_fill: str = "linear"
    laser_side: int = -1
    triangulation_angle_deg: float = 25.0
    add_shadow: bool = True

    def __post_init__(self) -> None:
        if self.profile not in LINE_LASER_PROFILES:
            raise ValueError(
                f"profile 必须为 {tuple(LINE_LASER_PROFILES)} 之一，实际为 {self.profile!r}")
        if self.scan_axis not in ("x", "y"):
            raise ValueError("scan_axis 必须为 'x' 或 'y'")
        if self.scan_fill not in ("linear", "holes"):
            raise ValueError("scan_fill 必须为 'linear' 或 'holes'")
        if self.laser_side not in (-1, 1):
            raise ValueError("laser_side 必须为 -1 或 +1")
        if not math.isfinite(self.triangulation_angle_deg) or not 0 < self.triangulation_angle_deg < 80:
            raise ValueError("triangulation_angle_deg 必须在 (0, 80) 度内")


LINE_LASER_PROFILES: Final[dict[str, LineLaserProfile]] = {
    "nominal": LineLaserProfile(
        centroid_sigma_px=0.08,
        speckle_sigma_m=10e-6,
        drift_sigma_m=15e-6,
        profile_sigma_m=10e-6,
        ripple_amplitude_m=4e-6,
        ripple_period_m=0.045,
        cluster_dropout=0.008,
        random_dropout=0.0005,
        edge_dropout=0.03,
        angle_dropout=0.015,
        edge_mix=0.30,
        line_width_m=0.20e-3,
        scan_pitch_m=0.25e-3,
        scan_jitter_m=0.005e-3,
        scan_footprint_m=0.12e-3,
        scan_motion_blur_m=0.06e-3,
        scan_scale_error=0.001,
        profile_dropout=0.003,
        ghost=0.0002,
        quantization_m=1e-6,
        incidence_limit_deg=68.0,
        incidence_softness_deg=6.0,
        view_limit_deg=72.0,
        view_softness_deg=6.0,
    ),
    "stress": LineLaserProfile(
        centroid_sigma_px=0.24,
        speckle_sigma_m=30e-6,
        drift_sigma_m=30e-6,
        profile_sigma_m=18e-6,
        ripple_amplitude_m=12e-6,
        ripple_period_m=0.035,
        cluster_dropout=0.020,
        random_dropout=0.002,
        edge_dropout=0.10,
        angle_dropout=0.04,
        edge_mix=0.55,
        line_width_m=0.25e-3,
        scan_pitch_m=0.50e-3,
        scan_jitter_m=0.020e-3,
        scan_footprint_m=0.25e-3,
        scan_motion_blur_m=0.125e-3,
        scan_scale_error=0.010,
        profile_dropout=0.020,
        ghost=0.0008,
        quantization_m=2e-6,
        incidence_limit_deg=62.0,
        incidence_softness_deg=6.0,
        view_limit_deg=65.0,
        view_softness_deg=6.0,
    ),
}


def _unit_field(rng: np.random.Generator, shape: tuple[int, int],
                sigma: tuple[float, float]) -> np.ndarray:
    field = gaussian_filter(rng.normal(size=shape), sigma=sigma, mode="reflect")
    scale = float(field.std())
    return field / scale if scale > 1e-12 else np.zeros(shape)


def _profile_field(rng: np.random.Generator, shape: tuple[int, int],
                   scan_axis: str) -> np.ndarray:
    """逐 profile 的随机偏置；沿 profile 方向重复。"""
    h, w = shape
    length = h if scan_axis == "y" else w
    offset = gaussian_filter(rng.normal(size=length), sigma=0.7, mode="reflect")
    scale = float(offset.std())
    offset = offset / scale if scale > 1e-12 else np.zeros(length)
    if scan_axis == "y":
        return np.broadcast_to(offset[:, None], (h, w)).copy()
    return np.broadcast_to(offset[None, :], (h, w)).copy()


def _drift_field(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """低频漂移场；在 1/8 分辨率生成再上采样，避免 1200² 上 sigma=240 的高斯核。"""
    h, w = shape
    sh, sw = max(2, h // 8), max(2, w // 8)
    small = rng.normal(size=(sh, sw))
    small = gaussian_filter(small, sigma=(30.0, 30.0), mode="reflect")
    field = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    scale = float(field.std())
    return field / scale if scale > 1e-12 else np.zeros(shape)


def _points_camera(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    v, u = np.indices((h, w), dtype=np.float64)
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    return np.stack((x, y, depth), axis=-1)


def _normals_from_depth(
    depth: np.ndarray,
    valid: np.ndarray,
    K: np.ndarray,
    T_base_camera: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """由组织化深度图计算 Base 系法向；无效/深度断裂处法向为零。

    这里只用于线激光的入射角和激光遮挡朝向，不进入生产 ICP。中心差分
    在深度台阶处会给出无意义的法向，因此把 |Δdepth|>0.5 mm 的邻点屏蔽。
    """
    points_camera = _points_camera(depth, K)
    points_base = (points_camera @ np.asarray(T_base_camera)[:3, :3].T
                   + np.asarray(T_base_camera)[:3, 3])
    gx = np.zeros_like(points_base)
    gy = np.zeros_like(points_base)
    gx[:, 1:-1] = points_base[:, 2:] - points_base[:, :-2]
    gy[1:-1, :] = points_base[2:, :] - points_base[:-2, :]
    valid_x = valid[:, 2:] & valid[:, :-2]
    valid_y = valid[2:, :] & valid[:-2, :]
    valid_x &= np.abs(depth[:, 2:] - depth[:, :-2]) <= 5e-4
    valid_y &= np.abs(depth[2:, :] - depth[:-2, :]) <= 5e-4
    gx[:, 1:-1] *= valid_x[..., None]
    gy[1:-1, :] *= valid_y[..., None]
    normals = np.cross(gy, gx)
    length = np.linalg.norm(normals, axis=2, keepdims=True)
    normals = np.divide(normals, length, out=np.zeros_like(normals),
                        where=length > 1e-12)
    # 统一朝向相机（Base 系），避免点积符号随图像轴变化。
    to_camera = np.asarray(T_base_camera)[:3, 3] - points_base
    flip = np.sum(normals * to_camera, axis=2) < 0.0
    normals[flip] *= -1.0
    normals[~valid] = 0.0
    return normals, points_base


def _projector_shadow(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    points_base: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    laser_origin_base: np.ndarray,
    *,
    chunk: int = 200_000,
) -> np.ndarray:
    """从激光器向每个可见点发射遮挡射线，返回被遮挡的像素掩码。

    相机可见性已经由渲染保证；这里判断该点能否被激光照亮。单侧基线会
    自然形成阴影带。使用 ``mj_multiRay`` 批量测试，不依赖 Open3D。
    """
    shadow = np.zeros(valid.shape, dtype=bool)
    index = np.flatnonzero(valid)
    if len(index) == 0:
        return shadow
    # mj_multiRay 使用 world 系；传感器/定位在 Base 系，先统一变换。
    R_world_base = constants.T_WORLD_BASE[:3, :3]
    t_world_base = constants.T_WORLD_BASE[:3, 3]
    points = (points_base.reshape(-1, 3)[index] @ R_world_base.T + t_world_base)
    point_normals = normals.reshape(-1, 3)[index] @ R_world_base.T
    laser_origin = R_world_base @ np.asarray(laser_origin_base, dtype=np.float64) + t_world_base
    direction = laser_origin - points
    distance = np.linalg.norm(direction, axis=1)
    safe_distance = np.maximum(distance, 1e-12)
    unit = direction / safe_distance[:, None]
    normal_valid = np.linalg.norm(point_normals, axis=1) > 1e-12
    facing = np.sum(point_normals * unit, axis=1) > 1e-6
    # 零法向是“未知”（图像边框/深度断裂），不能当成背向激光；否则会把
    # body/tab 连接处整片标成阴影并切断连通域。
    blocked = (~facing) & normal_valid
    selected = np.flatnonzero(facing)
    for start in range(0, len(selected), chunk):
        part = selected[start:start + chunk]
        target = points[part]
        length = distance[part]
        rays = (target - laser_origin) / length[:, None]
        geomid = np.full(len(part), -1, dtype=np.int32)
        hit_distance = np.full(len(part), -1.0, dtype=np.float64)
        mujoco.mj_multiRay(
            model, data,
            laser_origin,
            np.ascontiguousarray(rays, dtype=np.float64).reshape(-1),
            _LASER_GEOMGROUP, 1, -1,
            geomid, hit_distance, None, len(part),
            float(length.max() + 1e-3),
        )
        hit = hit_distance >= 0.0
        hit_points = laser_origin[None, :] + hit_distance[:, None] * rays
        higher = hit_points[:, 2] > target[:, 2] + 5e-4
        blocked[part] = hit & (hit_distance < length - 2e-4) & higher
    shadow.reshape(-1)[index] = blocked
    return shadow


def _edge_mask(depth: np.ndarray, gid: np.ndarray, valid: np.ndarray) -> np.ndarray:
    edge = np.zeros(depth.shape, dtype=bool)
    edge[1:-1, 1:-1] = (
        (gid[1:-1, 1:-1] != gid[:-2, 1:-1])
        | (gid[1:-1, 1:-1] != gid[2:, 1:-1])
        | (gid[1:-1, 1:-1] != gid[1:-1, :-2])
        | (gid[1:-1, 1:-1] != gid[1:-1, 2:])
    )
    step = np.zeros(depth.shape, dtype=bool)
    step[1:-1, 1:-1] = (
        (np.abs(depth[1:-1, 1:-1] - depth[:-2, 1:-1]) > 5e-4)
        | (np.abs(depth[1:-1, 1:-1] - depth[2:, 1:-1]) > 5e-4)
        | (np.abs(depth[1:-1, 1:-1] - depth[1:-1, :-2]) > 5e-4)
        | (np.abs(depth[1:-1, 1:-1] - depth[1:-1, 2:]) > 5e-4)
    )
    edge |= step
    return edge & valid


def _apply_scan_sampling(
    depth: np.ndarray,
    valid: np.ndarray,
    scan_axis: str,
    *,
    pitch_px: float,
    jitter_px: float,
    footprint_px: float,
    motion_px: float,
    scale_error: float,
    dropout: float,
    rng: np.random.Generator,
    fill: str = "linear",
    edge_jump_m: float = 0.0005,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """沿扫描方向重采样；低 profile 率/高扫描速度会降低 Y 分辨率。"""
    work = depth if scan_axis == "y" else depth.T
    vwork = valid if scan_axis == "y" else valid.T
    n_scan, _ = work.shape
    if pitch_px <= 1.0 and motion_px < 0.5 and footprint_px < 0.5:
        return depth, valid, {
            "scan_pitch_px": float(pitch_px),
            "scan_jitter_px": float(jitter_px),
            "scan_footprint_px": float(footprint_px),
            "scan_motion_px": float(motion_px),
            "scan_scale_error_actual": 0.0,
            "profile_dropout_fraction": 0.0,
            "profiles_per_pixel": 1.0,
            "filled_fraction": 0.0,
            "zero_profile_rows_fraction": 0.0,
        }

    if motion_px >= 0.5:
        size = max(1, int(round(motion_px)) + 1)
        if size % 2 == 0:
            size += 1
        weights = vwork.astype(np.float64)
        num = uniform_filter1d(work * weights, size=size, axis=0, mode="nearest")
        den = uniform_filter1d(weights, size=size, axis=0, mode="nearest")
        work = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
        vwork = vwork & (den > 0.25)

    indices = np.arange(0.0, float(n_scan), max(pitch_px, 1e-6)) * (1.0 + scale_error)
    if len(indices) > 1 and jitter_px > 0.0:
        jitter = gaussian_filter(rng.normal(size=len(indices)), 1.5, mode="reflect")
        jitter *= jitter_px / max(float(jitter.std()), 1e-9)
    else:
        jitter = np.zeros(len(indices))
    positions = np.clip(indices + jitter, 0.0, n_scan - 1.0)
    keep = rng.random(len(positions)) >= dropout
    if int(keep.sum()) < 2:
        keep[:] = True
    positions = positions[keep]

    left = np.clip(np.floor(positions).astype(int), 0, n_scan - 1)
    right = np.clip(left + 1, 0, n_scan - 1)
    alpha = (positions - left)[:, None]
    z_l = work[left, :]
    z_r = work[right, :]
    v_l = vwork[left, :]
    v_r = vwork[right, :]
    sampled = (1.0 - alpha) * z_l + alpha * z_r
    sampled_valid = v_l & v_r
    only_l = v_l & ~v_r
    only_r = v_r & ~v_l
    sampled = np.where(only_l, z_l, np.where(only_r, z_r, sampled))
    sampled_valid = sampled_valid | only_l | only_r
    sampled = np.where(sampled_valid, sampled, 0.0)

    out = np.zeros_like(work)
    out_valid = np.zeros_like(vwork)
    filled_fraction = 0.0
    if fill == "linear":
        coords = np.arange(n_scan, dtype=np.float64)
        li = np.searchsorted(positions, coords, side="right") - 1
        ri = np.clip(li + 1, 0, len(positions) - 1)
        li = np.clip(li, 0, len(positions) - 1)
        pos_l = positions[li]
        pos_r = positions[ri]
        span = np.maximum(pos_r - pos_l, 1e-9)
        t = np.clip((coords - pos_l) / span, 0.0, 1.0)[:, None]
        zl = sampled[li, :]
        zr = sampled[ri, :]
        vl = sampled_valid[li, :]
        vr = sampled_valid[ri, :]
        close = np.abs(zl - zr) <= edge_jump_m
        interpolate = vl & vr & close & (ri > li)[:, None]
        nearest_left = (coords - pos_l) <= (pos_r - coords)
        z_near = np.where(nearest_left[:, None], zl, zr)
        v_near = np.where(nearest_left[:, None], vl, vr)
        out[:] = np.where(interpolate, zl + t * (zr - zl), z_near)
        out_valid[:] = np.where(interpolate, True, v_near)
        filled_fraction = max(0.0, 1.0 - len(positions) / max(n_scan, 1))
    else:
        rows = np.clip(np.rint(positions).astype(int), 0, n_scan - 1)
        out[rows, :] = sampled
        out_valid[rows, :] = sampled_valid

    if footprint_px >= 0.5:
        sigma = footprint_px / 2.355
        weights = out_valid.astype(np.float64)
        num = gaussian_filter(out * weights, (sigma, 0.0), mode="nearest")
        den = gaussian_filter(weights, (sigma, 0.0), mode="nearest")
        out = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
        out_valid = out_valid & (den > 0.25)

    zero_rows = float(np.mean(~out_valid.any(axis=1)))
    if scan_axis != "y":
        out = out.T
        out_valid = out_valid.T
    return out, out_valid, {
        "scan_pitch_px": float(pitch_px),
        "scan_jitter_px": float(jitter_px),
        "scan_footprint_px": float(footprint_px),
        "scan_motion_px": float(motion_px),
        "scan_scale_error_actual": float(scale_error),
        "profile_dropout_fraction": float((~keep).mean()),
        "profiles_per_pixel": float(len(positions) / max(n_scan, 1)),
        "filled_fraction": filled_fraction,
        "zero_profile_rows_fraction": zero_rows,
    }


def _resolve_profile(profile: str | LineLaserProfile) -> LineLaserProfile:
    if isinstance(profile, LineLaserProfile):
        return profile
    try:
        return LINE_LASER_PROFILES[profile]
    except KeyError as error:
        raise ValueError(
            f"profile 必须为 {tuple(LINE_LASER_PROFILES)} 之一，实际为 {profile!r}") from error


def simulate_line_laser(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    depth_ideal: np.ndarray,
    gid: np.ndarray,
    valid_ideal: np.ndarray,
    K: np.ndarray,
    T_base_camera: np.ndarray,
    *,
    profile: str | LineLaserProfile = "nominal",
    scan_axis: str = "y",
    scan_fill: str = "linear",
    laser_side: int = -1,
    triangulation_angle_deg: float = 25.0,
    working_distance_m: float = constants.CAMERA_HEIGHT_M,
    add_shadow: bool = True,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """在 MuJoCo 理想深度上生成线激光深度/有效掩码。

    参数
    ----
    model, data : 已 ``mj_forward`` 的场景；仅用于激光遮挡 raycast。
    depth_ideal : HxW，相机光轴深度（米）。
    gid : HxW，0=台面，1=本体，2=拉环，其他=255。
    valid_ideal : HxW，相机可见性。
    K, T_base_camera : 生产中使用的内参和相机->Base 变换。
    profile : ``nominal``/``stress`` 或 ``LineLaserProfile``。
    scan_axis : ``y`` 表示光条沿图像 x、逐行扫描；``x`` 表示光条沿图像 y、逐列扫描。
    scan_fill : ``linear`` 补齐 profile 间隙；``holes`` 保留真实空洞。
    laser_side : 激光器相对相机的基线方向，-1/+1。
    triangulation_angle_deg : 相机光轴与激光平面的夹角。
    working_distance_m : 三角测量灵敏度的工作距离。
    add_shadow : 是否做激光遮挡；测试/对比时可关闭。
    rng : ``numpy.random.Generator``；同 seed 逐位复现。
    """
    if scan_axis not in ("x", "y"):
        raise ValueError("scan_axis 必须为 'x' 或 'y'")
    if scan_fill not in ("linear", "holes"):
        raise ValueError("scan_fill 必须为 'linear' 或 'holes'")
    if laser_side not in (-1, 1):
        raise ValueError("laser_side 必须为 -1 或 +1")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng 必须为 numpy.random.Generator")
    line_profile = _resolve_profile(profile)
    depth_ideal = np.asarray(depth_ideal, dtype=np.float64)
    valid_ideal = np.asarray(valid_ideal, dtype=bool)
    gid = np.asarray(gid, dtype=np.uint8)
    if depth_ideal.shape != valid_ideal.shape:
        raise ValueError("depth_ideal 与 valid_ideal 形状不一致")
    if gid.shape != depth_ideal.shape:
        raise ValueError("gid 与 depth_ideal 形状不一致")
    K = np.asarray(K, dtype=np.float64)
    T_base_camera = np.asarray(T_base_camera, dtype=np.float64)
    if K.shape != (3, 3) or T_base_camera.shape != (4, 4):
        raise ValueError("K/T_base_camera 形状错误")
    if not (working_distance_m > 0.0):
        raise ValueError("working_distance_m 必须为正")
    if not (0.0 < triangulation_angle_deg < 80.0):
        raise ValueError("triangulation_angle_deg 必须在 (0,80) 度内")
    valid_ideal = valid_ideal & np.isfinite(depth_ideal) & (depth_ideal > 0.0)
    # shadow raycast 依赖 data.geom_xpos；显式 forward，避免调用顺序导致同 seed 不一致。
    mujoco.mj_forward(model, data)

    h, w = depth_ideal.shape
    valid = valid_ideal.copy()
    depth = np.array(depth_ideal, dtype=np.float64, copy=True)
    normals, points_base = _normals_from_depth(
        depth_ideal, valid_ideal, K, T_base_camera)

    rotation = T_base_camera[:3, :3]
    origin = T_base_camera[:3, 3]
    if scan_axis == "y":
        line_axis = rotation[:, 0]
        baseline_axis = rotation[:, 1]
        focal = float(K[1, 1])
    else:
        line_axis = rotation[:, 1]
        baseline_axis = rotation[:, 0]
        focal = float(K[0, 0])
    baseline = float(working_distance_m) * math.tan(math.radians(triangulation_angle_deg))
    laser_origin = origin + float(laser_side) * baseline * baseline_axis

    view = origin[None, None, :] - points_base
    view /= np.maximum(np.linalg.norm(view, axis=2, keepdims=True), 1e-12)
    laser = laser_origin[None, None, :] - points_base
    laser /= np.maximum(np.linalg.norm(laser, axis=2, keepdims=True), 1e-12)
    cos_i = np.abs(np.sum(normals * laser, axis=2))
    cos_v = np.abs(np.sum(normals * view, axis=2))
    normal_known = np.linalg.norm(normals, axis=2) > 1e-12
    cos_i = np.where(valid & normal_known, np.clip(cos_i, 0.12, 1.0), 1.0)
    cos_v = np.where(valid & normal_known, np.clip(cos_v, 0.12, 1.0), 1.0)

    if add_shadow:
        shadow = _projector_shadow(
            model, data, points_base, normals, valid, laser_origin)
    else:
        shadow = np.zeros_like(valid)
    valid &= ~shadow

    material = np.ones((h, w), dtype=np.float64)
    material[gid == 1] = 1.20
    material[gid == 2] = 0.65
    material[gid == 0] = 1.00

    snr_scale = float(rng.uniform(0.85, 1.15))
    sensitivity = depth * depth / max(baseline * focal, 1e-12)
    sigma_centroid = (line_profile.centroid_sigma_px * material * snr_scale
                      / np.power(cos_i, 1.5))
    sigma_z = np.where(valid, sensitivity * sigma_centroid, 0.0)

    if scan_axis == "y":
        short_sigma = (0.7, 3.0)
    else:
        short_sigma = (3.0, 0.7)
    correlated = _unit_field(rng, (h, w), short_sigma)
    white = rng.normal(size=(h, w))
    noise = sigma_z * (0.65 * correlated + 0.35 * white) / math.hypot(0.65, 0.35)
    speckle = line_profile.speckle_sigma_m * material * _unit_field(
        rng, (h, w), short_sigma)
    drift = line_profile.drift_sigma_m * _drift_field(rng, (h, w))
    profile_offset = _profile_field(rng, (h, w), scan_axis)
    vv, uu = np.indices((h, w))
    ripple_coord = ((vv - K[1, 2]) if scan_axis == "y"
                    else (uu - K[0, 2])) * working_distance_m / focal
    ripple = line_profile.ripple_amplitude_m * np.sin(
        2 * math.pi * ripple_coord / max(line_profile.ripple_period_m, 1e-9)
        + float(rng.uniform(0, 2 * math.pi)))
    depth = depth + noise + speckle + drift + line_profile.profile_sigma_m * profile_offset + ripple

    def angle_probability(cosine: np.ndarray, limit_deg: float,
                          softness_deg: float, maximum: float) -> np.ndarray:
        limit = math.cos(math.radians(limit_deg))
        softness = max(math.radians(softness_deg), 1e-6)
        return maximum / (1.0 + np.exp((cosine - limit) / softness))

    p_angle = angle_probability(cos_i, line_profile.incidence_limit_deg,
                                line_profile.incidence_softness_deg,
                                line_profile.angle_dropout)
    p_view = angle_probability(cos_v, line_profile.view_limit_deg,
                               line_profile.view_softness_deg,
                               line_profile.angle_dropout)
    p_drop = 1.0 - (1.0 - p_angle) * (1.0 - p_view)
    p_drop *= np.where(gid == 2, 0.8, 1.0)

    cluster = _unit_field(rng, (h, w), (9.0, 9.0))
    cluster_mask = cluster < np.quantile(cluster, line_profile.cluster_dropout)
    angle_mask = rng.random((h, w)) < p_drop
    random_mask = rng.random((h, w)) < line_profile.random_dropout
    dropout = angle_mask | random_mask | cluster_mask
    valid &= ~dropout

    edge = _edge_mask(depth_ideal, gid, valid_ideal)
    band = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    edge_drop = band & (rng.random((h, w)) < line_profile.edge_dropout)
    valid &= ~edge_drop

    ideal_valid = valid_ideal & (depth_ideal > 0)
    if scan_axis == "y":
        kernel = np.ones((1, 3), np.uint8)
    else:
        kernel = np.ones((3, 1), np.uint8)
    near = cv2.erode(np.where(ideal_valid, depth_ideal, 1e3).astype(np.float32),
                     kernel).astype(np.float64)
    far = cv2.dilate(np.where(ideal_valid, depth_ideal, -1e3).astype(np.float32),
                     kernel).astype(np.float64)
    mix_limit = line_profile.line_width_m / np.maximum(
        np.maximum(cos_i, 0.6) * math.tan(math.radians(triangulation_angle_deg)),
        1e-6)
    mix_ok = (valid & band & (far - near > 1e-4)
              & (far - near < mix_limit) & (far < 1e2))
    mixed = mix_ok & (rng.random((h, w)) < line_profile.edge_mix)
    if np.any(mixed):
        alpha = rng.uniform(0.10, 0.90, int(mixed.sum()))
        depth[mixed] = near[mixed] + alpha * (far[mixed] - near[mixed])

    ghost = valid & (rng.random((h, w)) < line_profile.ghost)
    if np.any(ghost):
        depth[ghost] += rng.uniform(-2.0e-3, 2.0e-3, int(ghost.sum()))

    gsd = float(working_distance_m) / focal
    scale_error = float(rng.normal(0.0, line_profile.scan_scale_error))
    depth, valid, scan_meta = _apply_scan_sampling(
        depth, valid, scan_axis,
        pitch_px=line_profile.scan_pitch_m / max(gsd, 1e-9),
        jitter_px=line_profile.scan_jitter_m / max(gsd, 1e-9),
        footprint_px=line_profile.scan_footprint_m / max(gsd, 1e-9),
        motion_px=line_profile.scan_motion_blur_m / max(gsd, 1e-9),
        scale_error=scale_error,
        dropout=line_profile.profile_dropout, rng=rng, fill=scan_fill,
        edge_jump_m=line_profile.line_width_m / max(
            math.tan(math.radians(triangulation_angle_deg)), 1e-6))

    depth = np.round(depth / line_profile.quantization_m) * line_profile.quantization_m
    # 线性填充只能补 profile 间隙，不能把原始相机不可见区（gid=255）变成有效。
    valid &= valid_ideal
    depth[~valid] = 0.0
    depth[~np.isfinite(depth)] = 0.0
    valid &= depth > 0

    total = max(int(valid_ideal.sum()), 1)
    visible = valid_ideal & ~shadow
    speckle_var = (line_profile.speckle_sigma_m * material) ** 2
    sigma_total = np.sqrt(
        sigma_z * sigma_z + speckle_var
        + line_profile.drift_sigma_m ** 2 + line_profile.profile_sigma_m ** 2
        + 0.5 * line_profile.ripple_amplitude_m ** 2)
    meta = {
        "cluster_dropout_fraction": float((visible & cluster_mask).sum() / total),
        "random_dropout_fraction": float((visible & random_mask).sum() / total),
        "angle_dropout_fraction": float((visible & angle_mask).sum() / total),
        "dropout_mask_fraction": float((visible & dropout).sum() / total),
        "scan_axis": scan_axis,
        "laser_side": int(laser_side),
        "triangulation_angle_deg": float(triangulation_angle_deg),
        "laser_baseline_m": float(baseline),
        "laser_origin_base_m": laser_origin.tolist(),
        "line_axis_base": line_axis.tolist(),
        "baseline_axis_base": baseline_axis.tolist(),
        "centroid_sigma_px": float(line_profile.centroid_sigma_px),
        "speckle_sigma_m": float(line_profile.speckle_sigma_m),
        "drift_sigma_m": float(line_profile.drift_sigma_m),
        "profile_sigma_m": float(line_profile.profile_sigma_m),
        "ripple_amplitude_m": float(line_profile.ripple_amplitude_m),
        "line_width_m": float(line_profile.line_width_m),
        "scan_pitch_m": float(line_profile.scan_pitch_m),
        "scan_jitter_m": float(line_profile.scan_jitter_m),
        "scan_footprint_m": float(line_profile.scan_footprint_m),
        "scan_motion_blur_m": float(line_profile.scan_motion_blur_m),
        "scan_scale_error": float(line_profile.scan_scale_error),
        "scan_fill": scan_fill,
        "quantization_m": float(line_profile.quantization_m),
        "sigma_geo_median_m": float(np.median(sigma_z[valid])) if np.any(valid) else 0.0,
        "sigma_z_median_m": float(np.median(sigma_total[valid])) if np.any(valid) else 0.0,
        "shadow_fraction": float(shadow.sum() / total),
        "dropout_fraction": float((visible & dropout).sum() / total),
        "invalid_fraction": float((valid_ideal & ~valid).sum() / total),
        "edge_dropout_fraction": float((visible & edge_drop).sum() / total),
        "mixed_fraction": float(mixed.sum() / total),
        "ghost_fraction": float(ghost.sum() / total),
        "valid_fraction": float(valid.sum() / total),
        "profile": (profile if isinstance(profile, str) else "custom"),
        "profile_values": asdict(line_profile),
        "_shadow": shadow,
        "_dropout": dropout,
        "_mixed": mixed,
        "_ghost": ghost,
        **scan_meta,
    }
    return depth.astype(np.float32), valid, meta
