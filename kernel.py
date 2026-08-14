"""
kernel.py — a tiny exact CAD geometry kernel for VisualCAD (pure numpy).

Geometry is represented as Signed Distance Functions (SDFs), which make exact
constructive solid geometry trivial and dependency-free:
    union(a, b)      = min(a, b)
    subtract(a, b)   = max(a, -b)      (bore b out of a)
    intersect(a, b)  = max(a, b)

A Model is an ordered list of (primitive, op). The combined SDF is meshed with
naive Surface Nets (no 256-entry marching-cubes table needed) into (verts, faces)
for the renderer. Primitive DIMENSIONS are exact (mm), so the model is precise;
only the display tessellation is approximate (and refinable via `res`).
"""

from __future__ import annotations

import numpy as np


# ── primitives (local-space SDFs) ─────────────────────────────────────────────

def _sdf_box(p, half):
    q = np.abs(p) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
    inside = np.minimum(np.max(q, axis=1), 0.0)
    return outside + inside


def _sdf_sphere(p, r):
    return np.linalg.norm(p, axis=1) - r


def _sdf_cylinder(p, r, half_h):
    d_rad = np.linalg.norm(p[:, [0, 2]], axis=1) - r
    d_ax = np.abs(p[:, 1]) - half_h
    outside = np.linalg.norm(np.maximum(np.stack([d_rad, d_ax], 1), 0.0), axis=1)
    inside = np.minimum(np.maximum(d_rad, d_ax), 0.0)
    return outside + inside


class Primitive:
    """An SDF primitive with a rigid transform and exact dimensions (scene units)."""

    def __init__(self, kind, dims, t=None, R=None, op="union"):
        self.kind = kind
        self.dims = np.asarray(dims, dtype=np.float64)
        self.t = np.zeros(3) if t is None else np.asarray(t, dtype=np.float64)
        self.R = np.eye(3) if R is None else np.asarray(R, dtype=np.float64)
        self.op = op

    def sdf(self, pts):
        local = (pts - self.t) @ self.R          # world -> local (R orthonormal)
        if self.kind == "box":
            return _sdf_box(local, self.dims * 0.5)
        if self.kind == "sphere":
            return _sdf_sphere(local, float(self.dims[0]))
        if self.kind == "cylinder":
            return _sdf_cylinder(local, float(self.dims[0]), float(self.dims[1]) * 0.5)
        raise ValueError(self.kind)

    def aabb(self):
        # generous world-space bound (bounding sphere radius of local extents)
        if self.kind == "sphere":
            r = float(self.dims[0])
        elif self.kind == "cylinder":
            r = float(np.hypot(self.dims[0], self.dims[1] * 0.5))
        else:
            r = float(np.linalg.norm(self.dims * 0.5))
        return self.t - r, self.t + r


class Model:
    """An ordered CSG stack of primitives."""

    def __init__(self):
        self.prims = []

    def add(self, prim):
        self.prims.append(prim)
        return prim

    def sdf(self, pts):
        d = np.full(len(pts), 1e9)
        for p in self.prims:
            dp = p.sdf(pts)
            if p.op == "subtract":
                d = np.maximum(d, -dp)
            elif p.op == "intersect":
                d = np.maximum(d, dp)
            else:
                d = np.minimum(d, dp)
        return d

    def bounds(self, pad=0.15):
        if not self.prims:
            return np.array([-1, -1, -1.0]), np.array([1, 1, 1.0])
        los, his = zip(*(p.aabb() for p in self.prims))
        lo = np.min(los, axis=0)
        hi = np.max(his, axis=0)
        m = (hi - lo) * pad + 1e-3
        return lo - m, hi + m


# ── naive surface nets (SDF -> mesh) ──────────────────────────────────────────

# 12 cube edges as pairs of corner indices (corner order below)
_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=np.int64)
_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
          (0, 4), (1, 5), (2, 6), (3, 7)]


def surface_nets(model, res=48):
    """Mesh the model's SDF. Returns (verts (N,3), faces (M,3))."""
    lo, hi = model.bounds()
    cell = (hi - lo) / res
    xs = lo[0] + np.arange(res + 1) * cell[0]
    ys = lo[1] + np.arange(res + 1) * cell[1]
    zs = lo[2] + np.arange(res + 1) * cell[2]
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    P = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    S = model.sdf(P).reshape(res + 1, res + 1, res + 1)

    n = res
    # base position of each cell's corner 0
    bx = lo[0] + np.arange(n) * cell[0]
    by = lo[1] + np.arange(n) * cell[1]
    bz = lo[2] + np.arange(n) * cell[2]
    BX, BY, BZ = np.meshgrid(bx, by, bz, indexing="ij")
    base = np.stack([BX, BY, BZ], axis=-1)                 # (n,n,n,3)

    # gather 8 corner sdf values per cell
    Sc = np.empty((n, n, n, 8))
    for ci, (ox, oy, oz) in enumerate(_CORNERS):
        Sc[..., ci] = S[ox:ox + n, oy:oy + n, oz:oz + n]

    acc = np.zeros((n, n, n, 3))
    cnt = np.zeros((n, n, n))
    for a, b in _EDGES:
        sa, sb = Sc[..., a], Sc[..., b]
        m = (sa < 0) != (sb < 0)
        if not m.any():
            continue
        t = np.where(m, sa / (sa - sb + 1e-12), 0.0)
        pa = base + _CORNERS[a] * cell
        pb = base + _CORNERS[b] * cell
        pt = pa + t[..., None] * (pb - pa)
        acc += np.where(m[..., None], pt, 0.0)
        cnt += m

    active = cnt > 0
    if not active.any():
        return np.zeros((0, 3)), np.zeros((0, 3), np.int32)
    verts = acc[active] / cnt[active][:, None]
    vidx = np.full((n, n, n), -1, dtype=np.int64)
    vidx[active] = np.arange(active.sum())

    faces = []
    sign = S < 0
    # For each grid edge with a sign change, connect the 4 surrounding cell verts.
    # axis 0 (x): edge between (i,j,k)-(i+1,j,k); cells share it at j-1..j, k-1..k
    sc = sign[1:, 1:-1, 1:-1] != sign[:-1, 1:-1, 1:-1]
    ii, jj, kk = np.where(sc)                              # j,k are 1..n-1
    if len(ii):
        v00 = vidx[ii, jj - 1, kk - 1]; v10 = vidx[ii, jj, kk - 1]
        v11 = vidx[ii, jj, kk];         v01 = vidx[ii, jj - 1, kk]
        flip = sign[ii + 1, jj, kk]                        # orientation
        faces.append(_quads(v00, v10, v11, v01, flip))
    # axis 1 (y)
    sc = sign[1:-1, 1:, 1:-1] != sign[1:-1, :-1, 1:-1]
    ii, jj, kk = np.where(sc)
    if len(ii):
        v00 = vidx[ii - 1, jj, kk - 1]; v10 = vidx[ii, jj, kk - 1]
        v11 = vidx[ii, jj, kk];         v01 = vidx[ii - 1, jj, kk]
        flip = sign[ii, jj + 1, kk]
        faces.append(_quads(v00, v10, v11, v01, ~flip))
    # axis 2 (z)
    sc = sign[1:-1, 1:-1, 1:] != sign[1:-1, 1:-1, :-1]
    ii, jj, kk = np.where(sc)
    if len(ii):
        v00 = vidx[ii - 1, jj - 1, kk]; v10 = vidx[ii, jj - 1, kk]
        v11 = vidx[ii, jj, kk];         v01 = vidx[ii - 1, jj, kk]
        flip = sign[ii, jj, kk + 1]
        faces.append(_quads(v00, v10, v11, v01, flip))

    if not faces:
        return verts, np.zeros((0, 3), np.int32)
    F = np.concatenate(faces, axis=0)
    F = F[(F >= 0).all(axis=1)]                            # drop quads touching boundary
    return verts, F.astype(np.int32)


def _quads(v00, v10, v11, v01, flip):
    """Two triangles per quad; flip winding where `flip` is True."""
    flip = np.asarray(flip)
    a = np.where(flip[:, None], np.stack([v00, v11, v10], 1), np.stack([v00, v10, v11], 1))
    b = np.where(flip[:, None], np.stack([v00, v01, v11], 1), np.stack([v00, v11, v01], 1))
    return np.concatenate([a, b], axis=0)


def gradient_normals(model, verts, eps=1e-3):
    """Per-vertex normals from the SDF gradient (smooth, exact-ish)."""
    if len(verts) == 0:
        return verts
    ex = np.array([eps, 0, 0]); ey = np.array([0, eps, 0]); ez = np.array([0, 0, eps])
    nx = model.sdf(verts + ex) - model.sdf(verts - ex)
    ny = model.sdf(verts + ey) - model.sdf(verts - ey)
    nz = model.sdf(verts + ez) - model.sdf(verts - ez)
    n = np.stack([nx, ny, nz], axis=1)
    nl = np.linalg.norm(n, axis=1); nl[nl < 1e-12] = 1e-12
    return n / nl[:, None]
