"""
geom.py — shared geometry math for VisualCAD.

Camera / world convention (kept identical to the original cad.cpp + camera.py):
    World axes:  X right, Y up, Z forward (into the screen).
    Camera sits at (0, 0, -dist) looking toward +Z.

    project:       sx = f*X/(Z+dist) + cx ,   sy = cy - f*Y/(Z+dist)
    back_project:  z  = vz + dist ,  mx = (px-cx)*z/f ,  my = (cy-py)*z/f

All the rotation math (Kabsch, palm-plane SVD, quaternion helpers, the fused
rotation estimator) is ported verbatim from the original camera.py so the
hand-tracking behaviour that already worked is preserved.
"""

from __future__ import annotations

import numpy as np


# ── Camera parameters ────────────────────────────────────────────────────────

class Camera:
    """Pinhole camera parameters for projecting the scene to the image."""

    __slots__ = ("cx", "cy", "f", "dist", "width", "height")

    def __init__(self, cx, cy, f, dist, width, height):
        self.cx = float(cx)
        self.cy = float(cy)
        self.f = float(f)
        self.dist = float(dist)
        self.width = int(width)
        self.height = int(height)

    def project(self, verts):
        """(N,3) world verts -> (N,2) pixel coords. Vectorized."""
        verts = np.asarray(verts, dtype=np.float64)
        z = verts[:, 2] + self.dist
        z = np.where(np.abs(z) < 1e-6, 1e-6, z)
        sx = self.f * verts[:, 0] / z + self.cx
        sy = self.cy - self.f * verts[:, 1] / z
        return np.column_stack([sx, sy])

    def back_project(self, px, py, vz):
        """Pixel (px,py) at world depth vz -> world (x,y,z)."""
        z = vz + self.dist
        mx = (px - self.cx) * z / self.f
        my = (self.cy - py) * z / self.f
        return np.array([mx, my, vz], dtype=np.float64)


def compute_camera(width, height, verts, fill=0.8):
    """
    Build a Camera so the mesh (already centered at origin) fills ~`fill` of the
    frame. Ported from cad.cpp:41-50.
    """
    min_xyz = verts.min(axis=0)
    max_xyz = verts.max(axis=0)
    mesh_w = max_xyz[0] - min_xyz[0]
    mesh_h = max_xyz[1] - min_xyz[1]
    mesh_size = float(np.max(max_xyz - min_xyz))

    cx = width / 2.0
    cy = height / 2.0
    dist = max(mesh_size * 2.5, -min_xyz[2] + 0.01)

    f_w = width * fill * dist / max(mesh_w, 1e-6)
    f_h = height * fill * dist / max(mesh_h, 1e-6)
    f = min(f_w, f_h)
    return Camera(cx, cy, f, dist, width, height)


# ── Rotation / alignment (ported verbatim from camera.py) ─────────────────────

def kabsch(P, Q):
    """Optimal rotation+translation mapping P -> Q (forward: R @ p_i ≈ q_i)."""
    P_centered = P - P.mean(axis=0)
    Q_centered = Q - Q.mean(axis=0)
    H = np.dot(P_centered.T, Q_centered)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    t = Q.mean(axis=0) - np.dot(R, P.mean(axis=0))
    return R, t


PALM_IDXS = np.array([0, 5, 9, 13, 17])


def palm_plane_rotation(lm3d):
    """
    Orthonormal hand frame built from anchored landmark vectors (NOT raw SVD
    eigenvectors, whose signs are arbitrary and cause 180-degree flips):
        y = wrist(0) -> middle-MCP(9)   ("up" the hand)
        x = index-MCP(5) -> pinky-MCP(17) ("across" the palm)
        z = x cross y                     (palm normal)
    Re-orthonormalized. Handedness only flips z consistently, and since we only
    ever use deltas within one hand, it cancels.
    """
    wrist = lm3d[0]
    mid_mcp = lm3d[9]
    idx_mcp = lm3d[5]
    pinky_mcp = lm3d[17]

    y = mid_mcp - wrist
    ny = np.linalg.norm(y)
    y = y / ny if ny > 1e-9 else np.array([0.0, 1.0, 0.0])

    x0 = pinky_mcp - idx_mcp
    z = np.cross(x0, y)
    nz = np.linalg.norm(z)
    z = z / nz if nz > 1e-9 else np.array([0.0, 0.0, 1.0])

    x = np.cross(y, z)
    nx = np.linalg.norm(x)
    x = x / nx if nx > 1e-9 else np.array([1.0, 0.0, 0.0])

    return np.column_stack([x, y, z])


def mat_to_quat(R):
    q = np.empty(4)
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1.0)
        q[0] = 0.25 / s
        q[1] = (R[2, 1] - R[1, 2]) * s
        q[2] = (R[0, 2] - R[2, 0]) * s
        q[3] = (R[1, 0] - R[0, 1]) * s
    else:
        if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            q[0] = (R[2, 1] - R[1, 2]) / s
            q[1] = 0.25 * s
            q[2] = (R[0, 1] + R[1, 0]) / s
            q[3] = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            q[0] = (R[0, 2] - R[2, 0]) / s
            q[1] = (R[0, 1] + R[1, 0]) / s
            q[2] = 0.25 * s
            q[3] = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            q[0] = (R[1, 0] - R[0, 1]) / s
            q[1] = (R[0, 2] + R[2, 0]) / s
            q[2] = (R[1, 2] + R[2, 1]) / s
            q[3] = 0.25 * s
    return q / np.linalg.norm(q)


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z),     2 * (x * y - w * z),     2 * (x * z + w * y)],
        [    2 * (x * y + w * z), 1 - 2 * (x * x + z * z),     2 * (y * z - w * x)],
        [    2 * (x * z - w * y),     2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_multiply(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_conjugate(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_slerp(q1, q2, t):
    dot = np.clip(np.dot(q1, q2), -1.0, 1.0)
    if dot < 0:
        q2 = -q2
        dot = -dot
    if dot > 0.9995:
        out = q1 + t * (q2 - q1)
        return out / np.linalg.norm(out)
    theta_0 = np.arccos(dot)
    sin_theta_0 = np.sin(theta_0)
    s1 = np.sin((1 - t) * theta_0) / sin_theta_0
    s2 = np.sin(t * theta_0) / sin_theta_0
    return s1 * q1 + s2 * q2


def fused_rotation(lm3d_current, lm3d_grab, q_smooth_prev=None,
                   alpha=0.6, lambda_smooth=0.32):
    """
    Fuse a palm-plane rotation with a full-hand Kabsch rotation (SLERP blended),
    then temporally smooth via quaternion EMA. Returns (R_delta, q_smooth).
    Ported verbatim from camera.py:135-166.
    """
    R_palm_cur = palm_plane_rotation(lm3d_current)
    R_palm_grab = palm_plane_rotation(lm3d_grab)
    if R_palm_cur is not None and R_palm_grab is not None:
        R_delta_palm = R_palm_cur @ R_palm_grab.T
        q_delta_palm = mat_to_quat(R_delta_palm)
    else:
        q_delta_palm = np.array([1.0, 0.0, 0.0, 0.0])

    P = lm3d_grab - lm3d_grab.mean(axis=0)
    Q = lm3d_current - lm3d_current.mean(axis=0)
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R_kabsch = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T   # forward: grab -> current
    q_delta_kabsch = mat_to_quat(R_kabsch)

    q_delta = quat_slerp(q_delta_kabsch, q_delta_palm, alpha)
    if np.abs(q_delta[0]) > 0.9999:
        q_delta = q_delta_kabsch

    if q_smooth_prev is not None:
        if np.dot(q_delta, q_smooth_prev) < 0:
            q_delta = -q_delta
        q_smooth = q_smooth_prev * (1 - lambda_smooth) + q_delta * lambda_smooth
        q_smooth = q_smooth / np.linalg.norm(q_smooth)
    else:
        q_smooth = q_delta

    return quat_to_mat(q_smooth), q_smooth
