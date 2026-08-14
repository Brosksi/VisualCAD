"""
hand_shape.py — Filled polygon hand shape from 21 MediaPipe landmarks.

Provides two rendering approaches for a ghost hand overlay in a hand-tracked
CAD system running at 30fps with OpenCV + numpy:

1. Triangle-based API (HAND_TRIS + compute_tri_opacities + draw_hand_triangles):
   A 16-triangle mesh covering palm and fingers. Suitable when the caller
   wants per-triangle z-ordering control.

2. Polygon-based API (render_behind_hand + render_front_hand + render_joint_dots):
   Builds finger strips with width and a palm contour polygon — 6 filled
   polygons total. Uses two-pass z-ordering: behind-mesh parts rendered
   first (GHOST_COLOR), front-mesh parts rendered after (HAND_COLOR), with
   a transition zone drawn in both passes for smooth boundaries.

Per-landmark opacities (0.0 = behind mesh, 1.0 = in front) come from
GhostHandProcessor and drive the z-ordering decision.

All functions accept and modify a BGR numpy frame in-place (no return value).
"""

from __future__ import annotations

import numpy as np
import cv2

# ── Constants ─────────────────────────────────────────────────────────────────

HAND_COLOR = (180, 130, 50)    # BGR — teal/blue-ish for front-of-mesh hand
GHOST_COLOR = (45, 33, 12)     # BGR — dimmed (~25%) for behind-mesh hand

# 16 triangles covering the hand shape:
#   Palm: fan from wrist (0) outward to the palm contour landmarks
#   Fingers: two triangles per finger strip (MCP→PIP→DIP→tip)
#
# MediaPipe landmark indices:
#   0  — wrist
#   1  — thumb CMC,   2 — thumb MCP,   3 — thumb IP,    4 — thumb tip
#   5  — index MCP,   6 — index PIP,   7 — index DIP,   8 — index tip
#   9  — middle MCP, 10 — middle PIP, 11 — middle DIP, 12 — middle tip
#   13 — ring MCP,   14 — ring PIP,   15 — ring DIP,   16 — ring tip
#   17 — pinky MCP,  18 — pinky PIP,  19 — pinky DIP,  20 — pinky tip
HAND_TRIS = np.array([
    # Palm fan from wrist (0) to contour
    [0, 1, 2],
    [0, 2, 5],
    [0, 5, 9],
    [0, 9, 13],
    [0, 13, 17],
    [0, 17, 1],
    # Thumb
    [1, 2, 3],
    [2, 3, 4],
    # Index
    [5, 6, 7],
    [6, 7, 8],
    # Middle
    [9, 10, 11],
    [10, 11, 12],
    # Ring
    [13, 14, 15],
    [14, 15, 16],
    # Pinky
    [17, 18, 19],
    [18, 19, 20],
], dtype=np.int32)

# ── Polygon-based internals ──────────────────────────────────────────────────

# Each finger defined by 4 landmark indices [MCP, PIP, DIP, tip] and
# corresponding half-widths (pixels at 1280×720, tuned empirically).
# Half-widths taper from base to tip for natural-looking fingers.
_FINGER_DEFS: list[tuple[list[int], list[int]]] = [
    ([1, 2, 3, 4], [14, 11, 9, 7]),    # thumb
    ([5, 6, 7, 8], [11, 9, 7, 5]),     # index
    ([9, 10, 11, 12], [12, 10, 8, 5]),  # middle
    ([13, 14, 15, 16], [11, 9, 7, 5]),  # ring
    ([17, 18, 19, 20], [9, 8, 6, 4]),   # pinky
]

# Palm landmarks used for opacity averaging
_PALM_LANDMARKS = [0, 1, 2, 5, 9, 13, 17]

# Opacity thresholds for two-pass z-ordering
#  < 0.45 → clearly behind mesh (ghost pass only)
#  > 0.55 → clearly in front (hand pass only)
#  0.45–0.55 → transition zone (both passes, for smooth boundary)
OPACITY_BEHIND = 0.45
OPACITY_FRONT = 0.55


# ── Triangle-based API ───────────────────────────────────────────────────────

def compute_tri_opacities(opacities: np.ndarray) -> tuple[np.ndarray, ...]:
    """
    Split 21 per-landmark opacities into per-triangle front/behind groups.

    Each triangle's opacity is the mean of its three vertex opacities.
    Triangles are classified by comparing against OPACITY_BEHIND (0.45) and
    OPACITY_FRONT (0.55).

    Parameters
    ----------
    opacities : np.ndarray, shape (21,)
        Per-landmark opacity values in [0, 1].

    Returns
    -------
    behind_mask : ndarray of bool, shape (16,)
        Triangles with mean opacity < OPACITY_BEHIND.
    front_mask : ndarray of bool, shape (16,)
        Triangles with mean opacity > OPACITY_FRONT.
    transition_mask : ndarray of bool, shape (16,)
        Triangles with mean opacity in [OPACITY_BEHIND, OPACITY_FRONT].
    """
    tri_avg = opacities[HAND_TRIS].mean(axis=1)  # (16,)
    behind_mask = tri_avg < OPACITY_BEHIND
    front_mask = tri_avg > OPACITY_FRONT
    transition_mask = ~(behind_mask | front_mask)
    return behind_mask, front_mask, transition_mask


def draw_hand_triangles(frame: np.ndarray, landmarks_px: np.ndarray,
                        tri_mask: np.ndarray, color: tuple) -> None:
    """
    Draw hand triangles matching *tri_mask* as filled polygons on *frame*.

    Parameters
    ----------
    frame : np.ndarray, shape (H, W, 3)
        BGR image to draw on (modified in-place).
    landmarks_px : np.ndarray, shape (21, 2)
        Pixel positions of the 21 hand landmarks.
    tri_mask : np.ndarray of bool, shape (16,)
        Boolean mask selecting which HAND_TRIS to draw.
    color : tuple of 3 ints
        BGR fill colour.
    """
    tris = HAND_TRIS[tri_mask]
    if len(tris) == 0:
        return

    # Gather triangle vertex coordinates and convert to int32 for cv2
    polygons = [landmarks_px[t].astype(np.int32) for t in tris]
    cv2.fillPoly(frame, polygons, color)


# ── Polygon helpers ──────────────────────────────────────────────────────────

def _finger_polygon(landmarks_px: np.ndarray, indices: list[int],
                    half_widths: list[int]) -> np.ndarray | None:
    """
    Build an 8-vertex filled polygon for one finger.

    For each of the 4 joints in the finger chain [MCP, PIP, DIP, tip],
    compute a left/right offset perpendicular to the finger direction.
    The polygon runs up the left side and back down the right side.

    Parameters
    ----------
    landmarks_px : np.ndarray, shape (21, 2)
        Pixel positions of all landmarks.
    indices : list of 4 ints
        Landmark indices for this finger [MCP, PIP, DIP, tip].
    half_widths : list of 4 ints
        Half-width in pixels at each joint.

    Returns
    -------
    np.ndarray, shape (8, 2) — polygon vertices in fillPoly (CW) order.
    None if the finger chain is degenerate (all points coincident).
    """
    pts = landmarks_px[indices]  # (4, 2)

    lefts: list[np.ndarray] = []
    rights: list[np.ndarray] = []

    for i in range(4):
        # Tangent direction along the finger centreline, smoothed with
        # neighbouring joints to avoid sharp corners at articulation points.
        if i == 0:
            tangent = pts[1] - pts[0]
        elif i == 3:
            tangent = pts[3] - pts[2]
        else:
            tangent = pts[i + 1] - pts[i - 1]

        norm = np.linalg.norm(tangent)
        if norm < 1e-6:
            # Degenerate segment — fallback downward tangent
            tangent = np.array([0.0, -1.0])
        else:
            tangent = tangent / norm

        # Normal is perpendicular to the tangent, pointing to the
        # "left" side of the finger direction
        normal = np.array([-tangent[1], tangent[0]])
        w = float(half_widths[i])
        lefts.append(pts[i] + normal * w)
        rights.append(pts[i] - normal * w)

    # Polygon vertices: lefts from base to tip, then rights from tip to base
    poly = lefts + rights[::-1]
    return np.array(poly, dtype=np.int32)


def _palm_polygon(landmarks_px: np.ndarray) -> np.ndarray | None:
    """
    Build a filled polygon for the palm.

    Constructs an outline around the palm using wrist (0), thumb CMC (1),
    thumb MCP (2), and all four MCPs (5, 9, 13, 17), with outward offsets
    to give the palm thickness.

    The offset directions are computed relative to the palm axis
    (wrist → middle MCP) so the outline expands outward from the natural
    hand contour on both the thumb side and the pinky side.

    Parameters
    ----------
    landmarks_px : np.ndarray, shape (21, 2)
        Pixel positions of all landmarks.

    Returns
    -------
    np.ndarray, shape (N, 2) — polygon vertices, or None if degenerate.
    """
    wrist = landmarks_px[0]
    thumb_cmc = landmarks_px[1]
    thumb_mcp = landmarks_px[2]
    idx_mcp = landmarks_px[5]
    mid_mcp = landmarks_px[9]
    ring_mcp = landmarks_px[13]
    pin_mcp = landmarks_px[17]

    # Palm axis: wrist → middle MCP (points upward in image coords)
    palm_axis = mid_mcp - wrist
    palm_len = np.linalg.norm(palm_axis)
    if palm_len < 1e-6:
        return None
    palm_axis = palm_axis / palm_len

    # Perpendicular vectors (left/right relative to palm axis)
    #   -perp_left- points toward the thumb side of the hand
    #   -perp_right- points toward the pinky side of the hand
    perp_left = np.array([-palm_axis[1], palm_axis[0]])
    perp_right = np.array([palm_axis[1], -palm_axis[0]])

    outline: list[np.ndarray] = []

    # 1. Bottom of wrist — slightly below the wrist landmark
    outline.append(wrist + np.array([0, 15]))

    # 2. Thumb side: wrist → thumb CMC → thumb MCP (outward + slightly down)
    outline.append(thumb_cmc + perp_left * 15 - palm_axis * 5)
    outline.append(thumb_mcp + perp_left * 12 - palm_axis * 8)

    # 3. Index MCP: outward in the index direction (away from middle finger)
    #    plus a small upward offset
    idx_dir = idx_mcp - mid_mcp
    idx_norm_len = np.linalg.norm(idx_dir)
    if idx_norm_len > 1e-6:
        idx_dir = idx_dir / idx_norm_len
    else:
        idx_dir = perp_left
    outline.append(idx_mcp + idx_dir * 12 + palm_axis * 5)

    # 4. Middle MCP: offset upward (along palm axis)
    outline.append(mid_mcp + palm_axis * 10)

    # 5. Ring MCP: outward away from middle finger + upward
    ring_dir = ring_mcp - mid_mcp
    ring_norm_len = np.linalg.norm(ring_dir)
    if ring_norm_len > 1e-6:
        ring_dir = ring_dir / ring_norm_len
    else:
        ring_dir = perp_right
    outline.append(ring_mcp + ring_dir * 12 + palm_axis * 5)

    # 6. Pinky MCP: outward to the pinky side
    outline.append(pin_mcp + perp_right * 10)

    # 7. Back to wrist level with outward offset
    outline.append(wrist + perp_right * 5 + np.array([0, 10]))

    return np.array(outline, dtype=np.int32)


def _compute_polygon_opacity(indices: list[int],
                             opacities: np.ndarray) -> float:
    """Average opacity across a set of landmark indices."""
    return float(np.mean(opacities[indices]))


def _build_all_polygons(landmarks_px: np.ndarray,
                        opacities: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """
    Build all hand polygons with their average opacities.

    Returns a list of ``(polygon_vertices, avg_opacity)`` pairs, ordered:
    thumb, index, middle, ring, pinky, palm.
    """
    polys: list[tuple[np.ndarray, float]] = []

    # Finger polygons
    for indices, widths in _FINGER_DEFS:
        poly = _finger_polygon(landmarks_px, indices, widths)
        if poly is not None:
            avg_op = _compute_polygon_opacity(indices, opacities)
            polys.append((poly, avg_op))

    # Palm polygon
    palm_poly = _palm_polygon(landmarks_px)
    if palm_poly is not None:
        avg_op = _compute_polygon_opacity(_PALM_LANDMARKS, opacities)
        polys.append((palm_poly, avg_op))

    return polys


# ── Polygon-based rendering API (recommended) ────────────────────────────────

def render_behind_hand(frame: np.ndarray, landmarks_px: np.ndarray,
                       opacities: np.ndarray) -> None:
    """
    Draw behind-mesh hand parts in ghost colour.

    Call **BEFORE** drawing the mesh.  Polygons with average opacity below
    OPACITY_FRONT (0.55) are filled with GHOST_COLOR.  This includes both
    clearly-behind polygons and transition-zone polygons (which are later
    overdrawn by *render_front_hand*).

    Parameters
    ----------
    frame : np.ndarray, shape (H, W, 3)
        BGR image to draw on (modified in-place).
    landmarks_px : np.ndarray, shape (21, 2)
        Pixel positions of the 21 hand landmarks.
    opacities : np.ndarray, shape (21,)
        Per-landmark opacity values in [0, 1].
    """
    for poly, avg_op in _build_all_polygons(landmarks_px, opacities):
        if avg_op < OPACITY_FRONT:
            cv2.fillPoly(frame, [poly], GHOST_COLOR)


def render_front_hand(frame: np.ndarray, landmarks_px: np.ndarray,
                      opacities: np.ndarray) -> None:
    """
    Draw front-mesh hand parts in hand colour.

    Call **AFTER** drawing the mesh.  Polygons with average opacity above
    OPACITY_BEHIND (0.45) are filled with HAND_COLOR.  This includes the
    transition-zone polygons, which are overdrawn on top of their ghost
    version for a smooth boundary.

    Parameters
    ----------
    frame : np.ndarray, shape (H, W, 3)
        BGR image to draw on (modified in-place).
    landmarks_px : np.ndarray, shape (21, 2)
        Pixel positions of the 21 hand landmarks.
    opacities : np.ndarray, shape (21,)
        Per-landmark opacity values in [0, 1].
    """
    for poly, avg_op in _build_all_polygons(landmarks_px, opacities):
        if avg_op > OPACITY_BEHIND:
            cv2.fillPoly(frame, [poly], HAND_COLOR)


def render_joint_dots(frame: np.ndarray, landmarks_px: np.ndarray,
                      opacities: np.ndarray) -> None:
    """
    Draw small white dots at each visible joint for definition.

    Intended as a subtle overlay *after* polygon rendering to give the
    hand shape some landmark-reference points.  Each dot is 2 px radius.
    Joints with opacity ≤ 0.1 are skipped (occluded behind mesh).

    Parameters
    ----------
    frame : np.ndarray, shape (H, W, 3)
        BGR image to draw on (modified in-place).
    landmarks_px : np.ndarray, shape (21, 2)
        Pixel positions of the 21 hand landmarks.
    opacities : np.ndarray, shape (21,)
        Per-landmark opacity values in [0, 1].
    """
    for li in range(21):
        if opacities[li] > 0.1:
            lx = int(round(landmarks_px[li, 0]))
            ly = int(round(landmarks_px[li, 1]))
            cv2.circle(frame, (lx, ly), 2, (255, 255, 255), -1)
