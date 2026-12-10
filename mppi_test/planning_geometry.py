"""Batched SE(3) kinematics and volume queries matching the rendered U region."""

from __future__ import annotations

import numpy as np

try:
    from .sim import (object_local_corners, object_half_sizes, object_center_offset_z, obstacle_x_bounds,
                      soft_prisms, gripper_boxes, box_corners, assembly_local_corners, hard_object_obstacle)
    from .collision import prepare_prisms, clear_of_prisms
except ImportError:
    from sim import (object_local_corners, object_half_sizes, object_center_offset_z, obstacle_x_bounds,
                     soft_prisms, gripper_boxes, box_corners, assembly_local_corners, hard_object_obstacle)
    from collision import prepare_prisms, clear_of_prisms


def quat_multiply(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return np.concatenate([aw * bw - np.sum(av * bv, axis=-1, keepdims=True),
                           aw * bv + bw * av + np.cross(av, bv)], axis=-1)


def rotation_vector_quat(vector):
    angle = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.concatenate([np.cos(angle / 2), .5 * np.sinc(angle / (2 * np.pi)) * vector], axis=-1)


def rotation_matrices(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], axis=-1).reshape(q.shape[:-1] + (3, 3))


def orientation_error(q, goal):
    inverse = np.concatenate([q[..., :1], -q[..., 1:]], axis=-1)
    difference = quat_multiply(goal, inverse)
    difference = np.where(difference[..., :1] < 0, -difference, difference)
    sine = np.linalg.norm(difference[..., 1:], axis=-1, keepdims=True)
    angle = 2 * np.arctan2(sine, np.maximum(difference[..., :1], 0))
    return difference[..., 1:] * np.divide(angle, sine, out=np.full_like(angle, 2.), where=sine > 1e-12)


def integrate(position, quat, velocity, dt):
    new_quat = quat_multiply(rotation_vector_quat(velocity[..., 3:] * dt), quat)
    new_quat /= np.linalg.norm(new_quat, axis=-1, keepdims=True)
    return position + velocity[..., :3] * dt, new_quat


class VolumeGeometry:
    def __init__(self, config, grid=(4, 3, 8), smoothing=.0003):
        self.config = config
        obj, obs = config["object"], config["obstacle"]
        self.half_sizes = object_half_sizes(obj)
        self.offset_z = object_center_offset_z(obj)
        self.corners = object_local_corners(obj)
        self.radius = float(np.linalg.norm(self.corners, axis=1).max())
        self.assembly_corners = assembly_local_corners(config)
        self.wall_radius = float(np.linalg.norm(self.assembly_corners, axis=1).max())
        self.grippers = gripper_boxes(config)
        self.hard_obstacle = hard_object_obstacle(config)
        self.soft_penalty_body = "grippers" if self.grippers else ("none" if self.hard_obstacle else "object_legacy")
        self.object_volume = float(np.prod(2 * self.half_sizes))
        self.soft_volume = sum(float(np.prod(2 * half)) for _, _, half, _ in self.grippers)
        if self.soft_penalty_body == "object_legacy":
            self.soft_volume = self.object_volume
        self.smoothing = smoothing
        axes = [(np.arange(count) + .5) / count * 2 * half - half
                for half, count in zip(self.half_sizes, grid)]
        self.samples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        self.samples[:, 2] += self.offset_z
        left, self.right = obstacle_x_bounds(config)
        self.outer, self.inner = obs["width"] / 2, obs["width"] / 2 - obs["band_width"]
        self.cx, self.cy, self.cz = left + self.outer, obs["center_y"], obs["center_z"]
        self.half_height = obs["thickness"] / 2
        self.arc_count = obs["arc_segments"]
        self.arc_step = np.pi / self.arc_count
        raw_prisms = soft_prisms(config)
        self.prepared_prisms = prepare_prisms(raw_prisms)
        self.prisms = []
        self.region_samples, self.region_weights = [], []
        for vertices, _, _ in raw_prisms:
            polygon = vertices[:4, :2]
            edges = np.roll(polygon, -1, axis=0) - polygon
            normals = np.column_stack([edges[:, 1], -edges[:, 0], np.zeros(4)])
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            offsets = np.sum(normals * vertices[:4], axis=1)
            normals = np.vstack([normals, [0, 0, -1], [0, 0, 1]])
            offsets = np.r_[offsets, -vertices[0, 2], vertices[-1, 2]]
            self.prisms.append((vertices.min(axis=0), vertices.max(axis=0), normals, offsets))
            # Integrate over obstacle cells for the broad grippers. This avoids
            # missing a thin band between sparse samples inside a thick finger.
            if not self.grippers:
                continue
            pitch = max(obs["band_width"], obs["length"] / 100)
            nz = max(2, (grid[2] + 1) // 3)
            nx = max(1, int(np.ceil(max(np.linalg.norm(polygon[1]-polygon[0]),
                                         np.linalg.norm(polygon[2]-polygon[3])) / pitch - 1e-10)))
            ny = max(1, int(np.ceil(max(np.linalg.norm(polygon[3]-polygon[0]),
                                         np.linalg.norm(polygon[2]-polygon[1])) / pitch - 1e-10)))
            for i in range(nx):
                for j in range(ny):
                    u, v = (i + .5) / nx, (j + .5) / ny
                    xy = (1-u)*(1-v)*polygon[0] + u*(1-v)*polygon[1] + u*v*polygon[2] + (1-u)*v*polygon[3]
                    du = (1-v)*(polygon[1]-polygon[0]) + v*(polygon[2]-polygon[3])
                    dv = (1-u)*(polygon[3]-polygon[0]) + u*(polygon[2]-polygon[1])
                    weight = abs(du[0]*dv[1]-du[1]*dv[0]) * obs["thickness"] / (nx*ny*nz)
                    for k in range(nz):
                        self.region_samples.append([*xy, vertices[0, 2] + (k+.5)/nz*obs["thickness"]])
                        self.region_weights.append(weight)
        self.region_samples, self.region_weights = np.array(self.region_samples), np.array(self.region_weights)

    def wall_clearance(self, positions, quats):
        row = rotation_matrices(quats)[..., 0, :]
        maximum_x = positions[..., 0] + np.einsum("...i,ni->...n", row, self.assembly_corners).max(axis=-1)
        return self.config["wall"]["x"] - maximum_x

    def wall_sweep_valid(self, p0, q0, p1, q1):
        """Conservative continuous sweep certificate, vectorized over candidates."""
        margin = self.config["wall"]["clearance"] + 1e-12
        c = np.minimum(self.wall_clearance(p0, q0), self.wall_clearance(p1, q1))
        dot = np.clip(np.abs(np.sum(q0 * q1, axis=-1)), 0, 1)
        # r * (1-cos(theta/2)), with theta/2 = acos(|q0 dot q1|).
        bound = self.wall_radius * (1 - dot)
        return c > margin + bound

    def object_pose_valid(self, positions, quats, extra_clearance=0.):
        if not self.hard_obstacle:
            return np.ones(np.shape(positions)[:-1], dtype=bool)
        matrices = rotation_matrices(quats)
        centers = positions + matrices[..., :, 2] * self.offset_z
        margin = self.config["constraints"].get("object_obstacle_clearance", 0.) + extra_clearance
        return clear_of_prisms(centers, matrices, self.half_sizes, self.prepared_prisms, margin)

    def object_sweep_valid(self, p0, q0, p1, q1, depth=0):
        if not self.hard_obstacle:
            return np.ones(np.shape(p0)[:-1], dtype=bool)
        shape = np.shape(p0)[:-1]
        p0, p1 = np.asarray(p0).reshape(-1, 3), np.asarray(p1).reshape(-1, 3)
        q0, q1 = np.asarray(q0).reshape(-1, 4), np.asarray(q1).reshape(-1, 4)
        dot = np.sum(q0 * q1, axis=-1)
        q1 = np.where(dot[:, None] < 0, -q1, q1)
        pm, qm = (p0 + p1) / 2, q0 + q1
        qm /= np.linalg.norm(qm, axis=-1, keepdims=True)
        # Every corner can move by at most this distance from the midpoint.
        translation_bound = np.linalg.norm(p1 - p0, axis=-1) / 2
        rotation_bound = self.radius * np.sqrt(np.maximum(0, 2 * (1 - np.abs(dot))))
        bound = translation_bound + rotation_bound
        valid = self.object_pose_valid(pm, qm, bound)
        if depth < 3:
            pending = np.flatnonzero(~valid)
            if len(pending):
                endpoint_valid = (self.object_pose_valid(p0[pending], q0[pending])
                                  & self.object_pose_valid(p1[pending], q1[pending])
                                  & self.object_pose_valid(pm[pending], qm[pending]))
                pending = pending[endpoint_valid]
                if len(pending):
                    first = self.object_sweep_valid(p0[pending], q0[pending], pm[pending], qm[pending], depth + 1)
                    second = self.object_sweep_valid(pm[pending], qm[pending], p1[pending], q1[pending], depth + 1)
                    valid[pending] = first & second
        return valid.reshape(shape)

    def motion_valid(self, p0, q0, p1, q1):
        valid = np.asarray(self.wall_sweep_valid(p0, q0, p1, q1))
        if valid.any():
            valid[valid] = self.object_sweep_valid(p0[valid], q0[valid], p1[valid], q1[valid])
        return valid

    def inside_margin(self, points):
        """Positive inside the exact polygonal U extrusion; zero on its surface."""
        x, y = points[..., 0] - self.cx, points[..., 1] - self.cy
        z_gap = self.half_height - np.abs(points[..., 2] - self.cz)
        y_abs = np.abs(y)
        straight = np.minimum(np.minimum(x, self.right - points[..., 0]),
                              np.minimum(y_abs - self.inner, self.outer - y_abs))
        theta = np.mod(np.arctan2(y, x), 2 * np.pi)
        sector = np.clip(np.floor((theta - np.pi / 2) / self.arc_step), 0, self.arc_count - 1)
        middle = np.pi / 2 + (sector + .5) * self.arc_step
        correction = np.cos(self.arc_step / 2) / np.maximum(np.cos(theta - middle), .05)
        radius = np.hypot(x, y)
        cap = np.minimum(-x, np.minimum(radius - self.inner * correction, self.outer * correction - radius))
        return np.minimum(z_gap, np.maximum(straight, cap))

    def volume_fraction(self, positions, quats, smooth=True):
        if self.soft_penalty_body == "none":
            return np.zeros(np.shape(positions)[:-1])
        matrices = rotation_matrices(quats)
        if self.grippers:
            delta = self.region_samples - positions[..., None, :]
            local = np.einsum("...ji,...nj->...ni", matrices, delta)
            margin = np.maximum.reduce([(half - np.abs(local - center)).min(axis=-1)
                                        for _, center, half, _ in self.grippers])
            occupied = (np.clip(.5 + margin / (2 * self.smoothing), 0, 1)
                        if smooth and self.smoothing > 0 else margin > 0)
            return (occupied * self.region_weights).sum(axis=-1) / self.soft_volume
        points = np.einsum("...ij,nj->...ni", matrices, self.samples) + positions[..., None, :]
        margin = self.inside_margin(points)
        if smooth and self.smoothing > 0:
            occupied = np.clip(.5 + margin / (2 * self.smoothing), 0, 1)
        else:
            occupied = margin > 0
        return occupied.mean(axis=-1)

    def gripper_soft_fraction(self, positions, quats, contact_floor_m3=0.):
        """Volume fraction with a small positive floor for actual jaw contact."""
        positions, quats = np.asarray(positions), np.asarray(quats)
        fraction = np.asarray(self.volume_fraction(positions, quats))
        if not self.grippers or contact_floor_m3 == 0:
            return fraction
        floor = contact_floor_m3 / self.soft_volume
        candidates = fraction < floor
        if candidates.any():
            p = positions[candidates]
            matrices = rotation_matrices(quats[candidates])
            touching = np.zeros(len(p), dtype=bool)
            for _, center, half, _ in self.grippers:
                centers = p + matrices @ center
                touching |= ~clear_of_prisms(centers, matrices, half, self.prepared_prisms)
            fraction[candidates] = np.where(touching, floor, fraction[candidates])
        return fraction

    def exact_overlap_volume(self, position, quat):
        """Exact soft-body (grippers, or legacy object) overlap with the U region."""
        if self.soft_penalty_body == "none":
            return 0.
        if not self.grippers:
            return self.exact_object_overlap_volume(position, quat)
        matrix = rotation_matrices(np.asarray(quat))
        return sum(self._exact_box_overlap(box_corners(center, half) @ matrix.T + position,
                                           float(np.prod(2 * half))) for _, center, half, _ in self.grippers)

    def exact_object_overlap_volume(self, position, quat):
        corners = self.corners @ rotation_matrices(np.asarray(quat)).T + position
        return self._exact_box_overlap(corners, self.object_volume)

    def _exact_box_overlap(self, corners, box_volume):
        """Exact OBB/polyhedral-U intersection volume via convex face clipping.

        Convex pieces have disjoint interiors, so their intersection volumes add.
        The only shape approximation is the same arc tessellation used in MuJoCo.
        """
        low, high = corners.min(axis=0), corners.max(axis=0)
        total = 0.
        # Corner order: z, then y, then x. Each quadrilateral is cyclic.
        face_ids = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4),
                    (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
        for lower, upper, normals, offsets in self.prisms:
            if np.any(high <= lower + 1e-12) or np.any(low >= upper - 1e-12):
                continue
            projections = corners @ normals.T - offsets
            if np.any(projections.min(axis=0) >= -1e-12):
                continue
            faces = [corners[list(ids)].copy() for ids in face_ids]
            for normal, offset in zip(normals, offsets):
                faces = clip_faces(faces, normal, offset)
                if not faces:
                    break
            if faces:
                center = np.concatenate(faces).mean(axis=0)
                for face in faces:
                    triangles = np.cross(face[1:-1] - center, face[2:] - center)
                    total += np.abs(triangles @ (face[0] - center)).sum() / 6
        return float(np.clip(total, 0, box_volume))


def clip_faces(faces, normal, offset):
    """Clip a convex polyhedron by normal dot x <= offset and close its cap."""
    if not faces:
        return []
    all_distance = np.concatenate(faces) @ normal - offset
    if all_distance.max() <= 1e-12:
        return faces
    if all_distance.min() >= -1e-12:
        return []
    result, intersections = [], []
    for face in faces:
        distance = face @ normal - offset
        polygon = []
        for i in range(len(face)):
            j = (i + 1) % len(face)
            a, b, da, db = face[i], face[j], distance[i], distance[j]
            if da <= 1e-12:
                polygon.append(a)
            if (da < 0 < db) or (db < 0 < da):
                crossing = a + (b - a) * (da / (da - db))
                polygon.append(crossing)
                intersections.append(crossing)
        if len(polygon) >= 3:
            result.append(np.asarray(polygon))
    unique = []
    for point in intersections:
        if not any(np.linalg.norm(point - other) < 1e-10 for other in unique):
            unique.append(point)
    if len(unique) >= 3:
        cap = np.asarray(unique)
        center = cap.mean(axis=0)
        axis = np.eye(3)[np.argmin(np.abs(normal))]
        u = np.cross(normal, axis)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        angle = np.arctan2((cap - center) @ v, (cap - center) @ u)
        result.append(cap[np.argsort(angle)])
    return result
