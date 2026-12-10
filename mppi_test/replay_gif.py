"""Render five saved TCP trajectories side by side with a shared MuJoCo camera."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile


TILE = (350, 232)
WORK_AREA = (350, 150)
FRAME_MS = 100
BACKGROUND = (17, 24, 37)
CARD = (29, 40, 57)
TEXT = (235, 242, 251)
MUTED = (163, 180, 203)
GREEN = (117, 232, 169)


def render_frames(root, frames, seeds):
    import mujoco
    import numpy as np

    try:
        from .mppi import configure_path_camera, draw_path
        from .planning_geometry import integrate, rotation_matrices
        from .sim import TCPEnvironment, load_config, scene_bounds
    except ImportError:
        from mppi import configure_path_camera, draw_path
        from planning_geometry import integrate, rotation_matrices
        from sim import TCPEnvironment, load_config, scene_bounds

    jobs = []
    reports = sorted(root.glob("seed_*/report.json"))
    for report_path in reports:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        folder = report_path.parent
        with np.load(folder / "trajectory.npz") as data:
            keys = ["positions", "quaternions", "controls", "times"]
            if "ik_joint_positions_rad" in data:
                keys += ["ik_joint_positions_rad", "ik_times"]
            jobs.append((report, folder, {key: data[key] for key in keys}))
    by_seed = {job[0]["seed"]: job for job in jobs}
    if seeds:
        chosen = [by_seed[seed] for seed in seeds]
    else:
        if len(jobs) < 5:
            raise ValueError("Five saved trajectories are required")
        remaining = jobs.copy()
        chosen = []

        def distance(a, b):
            p1, p2 = a[2]["positions"][0], b[2]["positions"][0]
            q1, q2 = a[2]["quaternions"][0], b[2]["quaternions"][0]
            angle = 2 * np.arccos(np.clip(abs(q1 @ q2), 0, 1))
            return np.linalg.norm(p1 - p2) / .04 + angle / np.pi

        while len(chosen) < 5:
            best = max(remaining, key=lambda job: (
                job[0]["success"],
                min((distance(job, other) for other in chosen),
                    default=job[0]["randomization"]["orientation_error_deg"] / 180)))
            chosen.append(best)
            remaining = [job for job in remaining if job is not best]
        chosen.sort(key=lambda job: job[0]["seed"])

    all_p = np.concatenate([data["positions"] for _, _, data in chosen])
    all_q = np.concatenate([data["quaternions"] for _, _, data in chosen])
    show_arm = all("ik_joint_positions_rad" in data for _, _, data in chosen)
    close_size = WORK_AREA if show_arm else TILE
    panels = []
    camera = mujoco.MjvCamera()
    overview = mujoco.MjvCamera()
    for index, (report, folder, data) in enumerate(chosen):
        env = TCPEnvironment(load_config(folder / "scene_config.json"))
        if index == 0:
            configure_path_camera(camera, env, all_p, all_q)
            camera.elevation = -45
            camera.orthographic = 1
            swept = (np.einsum("tij,nj->tni", rotation_matrices(all_q), env._assembly_corners)
                     + all_p[:, None, :]).reshape(-1, 3)
            lower, upper = scene_bounds(env.config)
            bounds = np.array(np.meshgrid(*zip(lower, upper), indexing="ij")).reshape(3, -1).T
            points = np.vstack([swept, bounds])
            up = np.array([0., 1., 1.]) / np.sqrt(2)
            x, y = points[:, 0], points @ up
            camera.lookat[0] = (x.min() + x.max()) / 2
            camera.lookat[:] += up * ((y.min() + y.max()) / 2 - camera.lookat @ up)
            view_height = 1.14 * max(np.ptp(x) * close_size[1] / close_size[0], np.ptp(y))
            if show_arm:
                base = env.model.body("base_link").id
                scratch = env.robot.data
                link_points = []
                for _, _, track in chosen:
                    for joints in track["ik_joint_positions_rad"]:
                        scratch.qpos[env.robot.qpos] = joints
                        mujoco.mj_kinematics(env.model, scratch)
                        link_points.append(scratch.xpos[base:].copy())
                links = np.concatenate(link_points)
                lower = np.minimum(lower, links.min(axis=0) - .08)
                upper = np.maximum(upper, links.max(axis=0) + .08)
                overview.lookat[:] = (lower + upper) / 2
                overview.distance = .58 * np.linalg.norm(upper - lower) / np.sin(np.deg2rad(22.5))
                overview.azimuth, overview.elevation = 135, -25
        times = data["times"]
        end = float(times[-1])
        count = math.ceil(end * 1000 / FRAME_MS - 1e-9) + 1
        panels.append({"length": count, "duration": end, "report": report})
        with (mujoco.Renderer(env.model, width=close_size[0], height=close_size[1], max_geom=1000) as renderer,
              (mujoco.Renderer(env.model, width=TILE[0], height=TILE[1]) if show_arm else nullcontext()) as wide):
            for tick in range(count):
                t = min(tick * FRAME_MS / 1000, end)
                joints = None
                if "ik_times" in data:
                    sample = np.argmin(np.abs(data["ik_times"] - t))
                    t = data["ik_times"][sample]
                    joints = data["ik_joint_positions_rad"][sample]
                step = min(int(np.searchsorted(times, t, side="right") - 1), len(times) - 1)
                position, quat = data["positions"][step], data["quaternions"][step]
                partial = t - times[step]
                if step < len(data["controls"]) and partial > 0:
                    position, quat = integrate(position, quat, data["controls"][step], partial)
                if not env._place(env.data, position, quat, arm_joints=joints):
                    raise RuntimeError(f"UR IK failed while rendering seed {report['seed']} at {t:.2f} s")
                if wide is not None:
                    env.model.vis.global_.orthographic = 0
                    env.model.vis.global_.fovy = 45
                    wide.update_scene(env.data, camera=overview)
                    frames.writestr(f"{index}_{tick:04d}_arm.rgb", wide.render().tobytes())
                env.model.vis.global_.orthographic = 1
                env.model.vis.global_.fovy = view_height
                renderer.update_scene(env.data, camera=camera)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
                history = np.vstack([data["positions"][:step + 1], position])
                first_marker = renderer.scene.ngeom
                draw_path(renderer.scene, history, radius=.00062)
                for i in range(first_marker, renderer.scene.ngeom):
                    renderer.scene.geoms[i].emission = .65
                frames.writestr(f"{index}_{tick:04d}.rgb", renderer.render().tobytes())
        print(f"Rendered seed {report['seed']:02d}, {count} frames", flush=True)
    manifest = {"panels": panels, "runs": len(jobs), "reached": sum(job[0]["success"] for job in jobs),
                "show_arm": show_arm}
    frames.writestr("manifest.json", json.dumps(manifest))
    return manifest


def encode(frames, output):
    from PIL import Image, ImageDraw, ImageFont

    manifest = json.loads(frames.read("manifest.json"))
    panels = manifest["panels"]
    count = max(panel["length"] for panel in panels)
    total = max(panel["duration"] for panel in panels)
    show_arm = manifest.get("show_arm", False)
    margin, gap, card_w, card_h, header_h = 18, 12, 370, 302, 78
    if show_arm:
        card_h += WORK_AREA[1] + 12
    width = 2 * margin + 3 * card_w + 2 * gap
    height = header_h + 2 * card_h + gap + margin

    def font(size, bold=False):
        path = Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf")
        return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default(size=size)

    title, label, small, clock = font(28, True), font(15, True), font(13), font(33, True)
    heading = "MPPI  /  FINGERTIP TCP REPLAY"
    if all(panel["report"].get("method") == "fixed_endpoint_trajectory_optimization" for panel in panels):
        heading = "FIXED-ENDPOINT TRAJECTORY OPTIMIZATION  /  TCP REPLAY"
    if show_arm:
        heading = "UR5 CONTINUOUS IK  /  TRAJECTORY REPLAY"

    def paint(tick):
        timestamp = min(tick * FRAME_MS / 1000, total)
        sheet = Image.new("RGB", (width, height), BACKGROUND)
        d = ImageDraw.Draw(sheet)
        d.text((margin, 12), heading, fill=TEXT, font=title)
        d.text((margin, 48), f"{manifest['reached']}/{manifest['runs']} runs reached the goal  |  5 replay panels  |  shared camera and simulation clock",
               fill=MUTED, font=small)
        for i in range(6):
            x, y = margin + (i % 3) * (card_w + gap), header_h + (i // 3) * (card_h + gap)
            d.rounded_rectangle((x, y, x + card_w - 1, y + card_h - 1), radius=12, fill=CARD)
            if i == 5:
                d.text((x + 16, y + 13), "SIMULATION TIME", fill=MUTED, font=label)
                d.text((x + 16, y + 39), f"{timestamp:04.1f} / {total:.1f} s", fill=TEXT, font=clock)
                track = (x + 16, y + 93, x + card_w - 16, y + 97)
                d.rounded_rectangle(track, radius=2, fill=MUTED)
                bar_end = track[0] + int((track[2] - track[0]) * timestamp / max(total, .001))
                if bar_end > track[0]:
                    d.rectangle((track[0], track[1], bar_end, track[3]), fill=GREEN)
                d.text((x + 16, y + 116), "SCENE LEGEND", fill=MUTED, font=label)
                gripper_color = (38, 86, 164) if show_arm else (120, 148, 174)
                items = (((211, 60, 221), "Executed TCP path"), ((251, 159, 42), "Object"),
                         (gripper_color, "Grippers"), ((68, 162, 205), "Obstacle"), ((115, 199, 105), "Wall"))
                for row, (color, legend) in enumerate(items):
                    line = y + 144 + row * 24
                    d.rounded_rectangle((x + 16, line + 3, x + 33, line + 13), radius=3, fill=color)
                    d.text((x + 43, line), legend, fill=TEXT, font=small)
                continue
            panel = panels[i]
            report = panel["report"]
            end = timestamp >= panel["duration"] - 1e-8
            status = ("GOAL REACHED" if report["success"] else "STEP LIMIT") if end else "EXECUTING"
            status_color = GREEN if end and report["success"] else MUTED
            d.text((x + 10, y + 9), f"SEED {report['seed']:02d}", fill=TEXT, font=label)
            d.text((x + card_w - 10, y + 10), status, anchor="rt", fill=status_color, font=small)
            frame = f"{i}_{min(tick, panel['length'] - 1):04d}"
            if show_arm:
                wide = frames.read(f"{frame}_arm.rgb")
                sheet.paste(Image.frombytes("RGB", TILE, wide), (x + 10, y + 32))
                raster = frames.read(f"{frame}.rgb")
                sheet.paste(Image.frombytes("RGB", WORK_AREA, raster), (x + 10, y + 32 + TILE[1] + 12))
                peak = max(report["continuous_ik"]["max_joint_speed_rad_s"])
                caption = f"Path  {report['path_length_mm']:.1f} mm   |   Peak joint speed  {peak:.2f} rad/s"
            else:
                raster = frames.read(f"{frame}.rgb")
                sheet.paste(Image.frombytes("RGB", TILE, raster), (x + 10, y + 32))
                caption = f"Start angle  {report['randomization']['orientation_error_deg']:.0f} deg   |   Path  {report['path_length_mm']:.1f} mm"
            d.text((x + 10, y + card_h - 29), caption, fill=MUTED, font=small)
        return sheet

    # A shared palette keeps the colors stable and the exported GIF compact.
    reference = Image.new("RGB", (width // 2, 3 * (height // 2)))
    for row, tick in enumerate((0, count // 2, count - 1)):
        reference.paste(paint(tick).resize((width // 2, height // 2)), (0, row * (height // 2)))
    palette = reference.quantize(colors=256)
    images = [paint(tick).quantize(palette=palette, dither=Image.Dither.NONE) for tick in range(count)]
    durations = [FRAME_MS] * (count - 1) + [FRAME_MS + 1000]
    images[0].save(output, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seeds", type=int, nargs=5)
    parser.add_argument("--encoder-python", default=sys.executable, help="Python installation with Pillow")
    parser.add_argument("--encode-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.encode_only:
        with ZipFile(io.BytesIO(sys.stdin.buffer.read())) as frames:
            encode(frames, args.output)
        return
    if args.seeds and len(set(args.seeds)) != 5:
        parser.error("Choose five distinct seeds")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    encoder = shutil.which(args.encoder_python) or args.encoder_python
    subprocess.run([encoder, "-c", "import PIL"], check=True)
    data = io.BytesIO()
    with ZipFile(data, "w", compression=ZIP_DEFLATED, compresslevel=3) as frames:
        manifest = render_frames(args.source, frames, args.seeds)
    subprocess.run([encoder, str(Path(__file__).resolve()), "-", str(output), "--encode-only"],
                   input=data.getvalue(), check=True)
    seeds = [panel["report"]["seed"] for panel in manifest["panels"]]
    print(f"Saved {output} with seeds {seeds}")


if __name__ == "__main__":
    main()
