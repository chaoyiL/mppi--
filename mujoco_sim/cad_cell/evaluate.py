"""整机实验的 GT 误差、定位/抓取统计与 JSON 输出；不连接设备。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from scipy.spatial.transform import Rotation


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def pose_error(T_est: np.ndarray, T_gt: np.ndarray) -> dict[str, float]:
    """返回估计位姿相对 GT 的平移/旋转误差（米、度）。"""
    est = np.asarray(T_est, dtype=np.float64)
    gt = np.asarray(T_gt, dtype=np.float64)
    if est.shape != (4, 4) or gt.shape != (4, 4):
        raise ValueError("位姿必须为 4x4")
    delta = np.linalg.inv(gt) @ est
    rotation = Rotation.from_matrix(delta[:3, :3]).magnitude()
    return {
        "T_error_m": float(np.linalg.norm(est[:3, 3] - gt[:3, 3])),
        "rot_error_deg": float(math.degrees(rotation)),
    }


def target_errors(
    T_est_target: np.ndarray,
    T_gt_part: np.ndarray,
    target: Any,
) -> dict[str, float]:
    """按 GT 的 seam 法向/切向分解 **target 原点**的平移误差。

    注意不要传入 ``T_base_tcp_grasp``：生产 ``build_grasp`` 按 finger.json
    有意把 TCP 放在 seam 后方 7.8 mm（指边偏移），把 TCP 当 target 会把
    这个固定偏移误计成 7.8 mm 的 e_n。这里只比较 seam/target 原点。
    """
    normal = np.asarray(T_gt_part[:3, :3] @ target.normal_part, dtype=np.float64)
    tangent = np.asarray(T_gt_part[:3, :3] @ target.tangent_part, dtype=np.float64)
    point_gt = np.asarray(T_gt_part[:3, :3] @ target.point_part_m + T_gt_part[:3, 3],
                          dtype=np.float64)
    delta = np.asarray(T_est_target[:3, 3], dtype=np.float64) - point_gt
    return {
        "e_n_m": float(delta @ normal),
        "e_t_m": float(delta @ tangent),
        "e_z_m": float(delta[2]),
    }


def instance_row(item: Any, T_gt_part: np.ndarray, target: Any) -> dict[str, Any]:
    row = {
        "accepted": bool(item.accepted),
        "confidence": float(item.confidence),
        "target_observed": bool(item.target_observed),
        "reasons": list(item.reject_reasons),
        "result_e_n_m": float(item.seam_normal_error_m),
        "sigma_m": float(item.seam_normal_sigma_m),
        "iou": float(item.silhouette_iou),
        "inlier": float(item.inlier_ratio),
        "rmse_m": float(item.rmse_m),
        "edge_rms_m": float(item.edge_rms_m),
        "collision_free": bool(item.collision_free),
        "target_reason": item.diagnostics.get("target_reason", ""),
    }
    row.update(pose_error(item.T_base_part, T_gt_part))
    row.update(target_errors(item.T_base_target, T_gt_part, target))
    return row


def _percentile(values: Iterable[float], q: float) -> float | None:
    data = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not data:
        return None
    return float(np.percentile(data, q))


def _bin_stats(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for value in sorted({str(row[key]) for row in rows if key in row}):
        subset = [row for row in rows if str(row.get(key)) == value]
        result[value] = {
            "n": len(subset),
            "accepted": sum(bool(row.get("accepted")) for row in subset),
            "target_any": sum(bool(row.get("any_target_observed")) for row in subset),
        }
    return result


REASON_NAMES = (
    "TARGET_UNCERTAIN", "TARGET_NOT_OBSERVED", "TARGET_OFFSET_TOO_LARGE",
    "TARGET_HIGH_RESIDUAL", "TARGET_HIGH_YAW", "LOW_IOU", "LOW_CONFIDENCE",
    "LOW_INLIER", "HIGH_RMSE", "MERGED_INSTANCE", "AMBIGUOUS_END",
    "OUT_OF_WORKSPACE",
)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = [row for row in rows if row.get("accepted")]
    e_n = [abs(row["e_n_m"]) for row in accepted if row.get("e_n_m") is not None]
    false_accept = [value for value in e_n if value > 0.0002]
    rejected = [row for row in rows if not row.get("accepted")
                and row.get("candidate_e_n_m") is not None]
    rejected_good = [abs(row["candidate_e_n_m"]) for row in rejected
                     if abs(row["candidate_e_n_m"]) <= 0.0002]
    summary = {
        "frames": len(rows),
        "accepted": len(accepted),
        "accepted_rate": len(accepted) / max(len(rows), 1),
        "selected_rate": sum(row.get("selected") is not None for row in rows) / max(len(rows), 1),
        "target_observed_rate": sum(bool(row.get("target_observed")) for row in rows) / max(len(rows), 1),
        "target_any_rate": sum(bool(row.get("any_target_observed")) for row in rows) / max(len(rows), 1),
        "error_frames": sum("error" in row for row in rows),
        "false_accept_over_200um": len(false_accept),
        "rejected_with_candidate": len(rejected),
        "rejected_candidate_e_n_le_200um": len(rejected_good),
        "e_n_abs_um": {
            "p50": _percentile([v * 1e6 for v in e_n], 50),
            "p95": _percentile([v * 1e6 for v in e_n], 95),
            "max": max(e_n) * 1e6 if e_n else None,
            "over_200um": len(false_accept),
        },
        "T_error_mm": {
            "p50": _percentile([row["T_error_m"] * 1e3 for row in accepted], 50),
            "p95": _percentile([row["T_error_m"] * 1e3 for row in accepted], 95),
            "max": max((row["T_error_m"] * 1e3 for row in accepted), default=None)
                   if accepted else None,
        },
        "rot_error_deg": {
            "p50": _percentile([row["rot_error_deg"] for row in accepted], 50),
            "p95": _percentile([row["rot_error_deg"] for row in accepted], 95),
            "max": max((row["rot_error_deg"] for row in accepted), default=None)
                   if accepted else None,
        },
        "reasons": {name: sum(name in row.get("reasons", []) for row in rows)
                    for name in REASON_NAMES},
        "by_yaw_bin": _bin_stats(rows, "yaw_bin"),
        "by_profile": _bin_stats(rows, "profile"),
        "by_depth_model": _bin_stats(rows, "depth_model"),
    }
    grasp_rows = [row["grasp"] for row in rows if isinstance(row.get("grasp"), dict)]
    if grasp_rows:
        summary["grasp"] = {
            "attempts": len(grasp_rows),
            "success": sum(bool(item.get("success")) for item in grasp_rows),
            "success_rate": sum(bool(item.get("success")) for item in grasp_rows)
                            / max(len(grasp_rows), 1),
            "failures": [
                {"index": index, "reason": item.get("reason", "")}
                for index, item in enumerate(grasp_rows) if not item.get("success")
            ],
            "lift_displacement_mm": {
                "p50": _percentile([item.get("object_lift_m", 0) * 1e3
                                    for item in grasp_rows], 50),
                "p95": _percentile([item.get("object_lift_m", 0) * 1e3
                                    for item in grasp_rows], 95),
            },
        }
    return summary


def save_rows(path: str | Path, rows: list[dict[str, Any]],
              summary: dict[str, Any] | None = None) -> Path:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"units": "m/rad", "rows": rows,
               "summary": summary if summary is not None else summarize(rows)}
    path.write_text(json.dumps(_jsonable(payload), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return path


def load_rows(path: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["rows"], payload.get("summary", {})
