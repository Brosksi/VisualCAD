"""
interaction.py — grab/rotate/move/scale state machine for VisualCAD.

Holds the object's transform (R, t, scale) and updates it from hand poses:
  * one hand grabbing  -> rotate (fused_rotation) + translate (drag)
  * two hands grabbing -> scale (inter-hand distance) + translate (midpoint)

A "grab" is a curled hand near the object (with hysteresis on release). Grab and
release transitions are emitted as events for the OOMF visual effect.

All rotation math is reused from geom.py (Kabsch + palm-plane fused estimator,
quaternion EMA smoothing) — the part of the original system that already worked.
"""

from __future__ import annotations

import numpy as np

import geom

# Same axis convention as hand_mesh.pose_landmarks: convert MediaPipe world axes
# (x right, y down, z toward camera) to scene axes (x right, y up, z into screen).
# Rotations MUST be computed in scene space, or the object turns the wrong way
# about Y/Z when the delta (MP space) is applied to the object (scene space).
FLIPS = np.array([1.0, -1.0, -1.0])


# non-thumb finger chains [mcp, pip, dip, tip] for curl measurement
_CURL_CHAINS = [
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16],
    [17, 18, 19, 20],
]


def _euler(rx, ry, rz):
    """Rotation matrix from X, Y, Z Euler angles (radians), applied Z then Y then X."""
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def openness(world_lm):
    """
    Scale-invariant hand openness in ~[0,1]: 1.0 = fully straight fingers,
    lower = curled. Mean over the four fingers of (chord / arc) where chord is
    tip->mcp distance and arc is the summed bone lengths.
    """
    vals = []
    for c in _CURL_CHAINS:
        pts = world_lm[c]
        arc = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        if arc < 1e-9:
            continue
        chord = np.linalg.norm(pts[-1] - pts[0])
        vals.append(chord / arc)
    return float(np.mean(vals)) if vals else 1.0


class _HandState:
    __slots__ = ("grabbing", "grab_world", "grab_R", "grab_t", "grab_scale",
                 "grab_centroid_px", "q_smooth")

    def __init__(self):
        self.grabbing = False
        self.grab_world = None
        self.grab_R = None
        self.grab_t = None
        self.grab_scale = None
        self.grab_centroid_px = None
        self.q_smooth = None


class Interaction:
    def __init__(self, base_verts, faces, cam,
                 engage_open=0.80, release_open=0.88, proximity=1.4):
        self.base = np.asarray(base_verts, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int32)
        self.cam = cam

        # Start at an isometric-ish tilt so any loaded object reads as 3D at once,
        # and a bit smaller so there's room to scale up.
        self.R = _euler(np.radians(-22.0), np.radians(32.0), 0.0)
        self.t = np.zeros(3)
        self.scale = 0.55

        lo, hi = self.base.min(axis=0), self.base.max(axis=0)
        self.obj_radius = float(np.linalg.norm(hi - lo) * 0.5)

        self.engage_open = engage_open
        self.release_open = release_open
        self.proximity = proximity

        self._hands = {}  # handed -> _HandState (created on demand)
        # two-hand scaling reference
        self._two = None  # dict snapshot when both hands grab
        self.events = []  # ('grab'|'release', handedness) emitted this frame

    # ── object geometry ──────────────────────────────────────────────────────

    def set_base(self, base_verts, faces):
        """Swap the underlying (model-space) mesh, keeping the current transform."""
        self.base = np.asarray(base_verts, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int32)
        lo, hi = self.base.min(axis=0), self.base.max(axis=0)
        self.obj_radius = float(np.linalg.norm(hi - lo) * 0.5)

    def world_verts(self):
        return self.scale * (self.base @ self.R.T) + self.t

    def object_center(self):
        return self.t.copy()

    def object_scene_radius(self):
        return self.scale * self.obj_radius

    def anchor_depth(self):
        """Depth to place a hovering hand: at the front of the object's bounds,
        so the hand is reliably visible (and finger depths from the world
        landmarks still let fingertips dip behind the silhouette)."""
        return self.t[2] - self.object_scene_radius()

    def _near(self, centroid_px):
        c_px = self.cam.project(self.t[None, :])[0]
        r_px = self.object_scene_radius() * self.cam.f / (self.t[2] + self.cam.dist)
        return np.linalg.norm(centroid_px - c_px) < r_px * self.proximity

    # ── main update ──────────────────────────────────────────────────────────

    def update(self, hands):
        """
        hands: dict handed -> {'image_px': (21,2), 'world_lm': (21,3)}
               (handedness keys are 'Left' / 'Right'; missing hands omitted)
        Updates the object transform. Returns dict handed -> {'grabbing': bool}.
        """
        self.events = []
        status = {}

        # 1. resolve grab state (with proximity + hysteresis) per present hand
        grabbing_now = {}
        for handed in set(hands) | set(self._hands):
            hs = self._hands.setdefault(handed, _HandState())
            if handed not in hands:
                if hs.grabbing:
                    hs.grabbing = False
                    self.events.append(("release", handed))
                grabbing_now[handed] = False
                continue
            data = hands[handed]
            o = openness(data["world_lm"])
            centroid_px = data["image_px"].mean(axis=0)
            near = self._near(centroid_px)
            if hs.grabbing:
                still = (o < self.release_open) and near
                if not still:
                    hs.grabbing = False
                    hs.grab_world = None  # invalidate snapshot for next grab
                    self.events.append(("release", handed))
                grabbing_now[handed] = hs.grabbing
            else:
                if (o < self.engage_open) and near:
                    hs.grabbing = True
                    hs.grab_world = None  # force fresh snapshot on first drive call
                    grabbing_now[handed] = True
                    self.events.append(("grab", handed))
                else:
                    grabbing_now[handed] = False
            status[handed] = {"grabbing": grabbing_now[handed]}

        active = [h for h, g in grabbing_now.items() if g]

        # 2. drive transform
        if len(active) >= 2:
            self._update_two(hands, active)
        elif len(active) == 1:
            self._update_one(hands, active[0])
            self._two = None
        else:
            self._two = None

        for handed in hands:
            status.setdefault(handed, {"grabbing": grabbing_now.get(handed, False)})
        return status

    # ── one-hand: rotate + translate ─────────────────────────────────────────

    def _snapshot(self, hs, data):
        hs.grab_world = (data["world_lm"] * FLIPS).copy()   # store in SCENE frame
        hs.grab_R = self.R.copy()
        hs.grab_t = self.t.copy()
        hs.grab_scale = self.scale
        hs.grab_centroid_px = data["image_px"].mean(axis=0)
        hs.q_smooth = None

    def _update_one(self, hands, handed):
        hs = self._hands[handed]
        data = hands[handed]
        if hs.grab_world is None or hs.grab_R is None:
            self._snapshot(hs, data)
            return

        # rotation delta in SCENE frame (landmarks flipped) so the object turns the
        # same way the hand does; applied about the object's own center (origin).
        R_delta, hs.q_smooth = geom.fused_rotation(
            data["world_lm"] * FLIPS, hs.grab_world, hs.q_smooth)
        self.R = R_delta @ hs.grab_R

        # translation: hand-centroid pixel drag back-projected at object depth
        centroid_px = data["image_px"].mean(axis=0)
        d_px = centroid_px - hs.grab_centroid_px
        ppx = (hs.grab_t[2] + self.cam.dist) / self.cam.f
        self.t = hs.grab_t + np.array([d_px[0] * ppx, -d_px[1] * ppx, 0.0])

    # ── two-hand: scale + translate ──────────────────────────────────────────

    def _update_two(self, hands, active):
        a, b = active[0], active[1]
        ca = hands[a]["image_px"].mean(axis=0)
        cb = hands[b]["image_px"].mean(axis=0)
        cur_dist = float(np.linalg.norm(ca - cb))
        cur_mid = (ca + cb) * 0.5

        if self._two is None:
            self._two = {
                "dist": max(cur_dist, 1e-6),
                "mid": cur_mid,
                "scale": self.scale,
                "t": self.t.copy(),
            }
            # ensure both hand snapshots exist (so a later single-hand handoff works)
            for h in active:
                self._snapshot(self._hands[h], hands[h])
            return

        factor = cur_dist / self._two["dist"]
        self.scale = float(np.clip(self._two["scale"] * factor, 0.15, 6.0))

        d_px = cur_mid - self._two["mid"]
        ppx = (self._two["t"][2] + self.cam.dist) / self.cam.f
        self.t = self._two["t"] + np.array([d_px[0] * ppx, -d_px[1] * ppx, 0.0])
