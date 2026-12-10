"""Conservative OBB/convex-prism separation certificates, including batch queries."""

import numpy as np


def prepare_prisms(prisms):
    pieces = [(vertices, edges, normals, vertices.min(axis=0), vertices.max(axis=0))
              for vertices, edges, normals in prisms]
    lows = np.stack([piece[3] for piece in pieces])
    highs = np.stack([piece[4] for piece in pieces])
    vertices = np.stack([piece[0] for piece in pieces])
    return pieces, lows, highs, vertices


def prism_gap(centers, matrices, half_sizes, prism):
    vertices, edges, normals, _, _ = prism
    count = len(centers)
    box_axes = matrices.transpose(0, 2, 1)
    crosses = np.cross(box_axes[:, :, None, :], edges[None, None, :, :]).reshape(count, -1, 3)
    axes = np.concatenate([box_axes, np.broadcast_to(normals, (count, *normals.shape)), crosses], axis=1)
    lengths = np.linalg.norm(axes, axis=-1)
    axes /= np.maximum(lengths[..., None], 1e-15)
    box_center = np.einsum("nai,ni->na", axes, centers)
    box_radius = (np.abs(np.einsum("nai,nij->naj", axes, matrices)) * half_sizes).sum(axis=-1)
    region = np.einsum("nai,vi->nav", axes, vertices)
    gap = np.maximum(box_center - box_radius - region.max(axis=-1),
                     region.min(axis=-1) - box_center - box_radius)
    gap[lengths < 1e-10] = -np.inf
    return gap.max(axis=-1)


def clear_of_prisms(centers, matrices, half_sizes, prisms, clearance=0.):
    """True only when a normalized separating-axis gap certifies the clearance."""
    centers, matrices = np.asarray(centers), np.asarray(matrices)
    shape = centers.shape[:-1]
    centers, matrices = centers.reshape(-1, 3), matrices.reshape(-1, 3, 3)
    margins = np.broadcast_to(clearance, shape).reshape(-1) + 1e-10
    extents = np.abs(matrices) @ half_sizes
    lower, upper = centers - extents, centers + extents
    valid = np.ones(len(centers), dtype=bool)
    pieces, lows, highs, vertices = prisms
    candidates = ((upper[:, None, :] + margins[:, None, None] >= lows)
                  & (lower[:, None, :] - margins[:, None, None] <= highs)).all(axis=-1)
    # In the rotating box frame, its three face normals give a second cheap
    # separation test. Batch these pairs before trying the remaining SAT axes.
    rows, columns = np.nonzero(candidates)
    if rows.size:
        relative = vertices[columns] - centers[rows, None, :]
        projected = relative @ matrices[rows]
        gap = np.maximum(projected.min(axis=1) - half_sizes,
                         -half_sizes - projected.max(axis=1)).max(axis=-1)
        separated = gap > margins[rows] + 1e-12
        candidates[rows[separated], columns[separated]] = False
    for index in np.flatnonzero(candidates.any(axis=0)):
        active = np.flatnonzero(valid & candidates[:, index])
        if len(active):
            valid[active] = prism_gap(centers[active], matrices[active], half_sizes, pieces[index]) > margins[active]
        if not valid.any():
            break
    return valid.reshape(shape)


def minimum_prism_gap(center, matrix, half_sizes, prisms):
    return float(min(prism_gap(np.asarray(center)[None], np.asarray(matrix)[None], half_sizes, prism)[0]
                     for prism in prisms[0]))
