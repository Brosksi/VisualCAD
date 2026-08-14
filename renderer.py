"""
renderer.py — fast software renderer for VisualCAD (cv2.fillPoly painter's algo).

Prioritises responsiveness: flat per-face two-sided Lambert shading, back-to-front
fill, object render cached (re-drawn only when the solid's verts change), and each
hand composited via a cheap two-pass blend within its bounding box.

FreeCAD-ish dark look: neutral gradient + vignette + faint ground grid (baked once),
soft contact shadow under the object, and an RGB axis gnomon.
"""

from __future__ import annotations

import numpy as np
import cv2


# ── palette (BGR) ─────────────────────────────────────────────────────────────

OBJECT_COLOR = np.array([214, 196, 176], dtype=np.float64)   # steel blue-grey
HAND_COLOR = np.array([150, 178, 212], dtype=np.float64)     # natural skin
NAIL_COLOR = np.array([200, 210, 228], dtype=np.float64)
LIGHT_DIR = np.array([0.32, 0.58, -0.75], dtype=np.float64)
LIGHT_DIR /= np.linalg.norm(LIGHT_DIR)
AMBIENT = 0.40

BG_TOP = np.array([39, 33, 30], dtype=np.float64)
BG_MID = np.array([51, 43, 38], dtype=np.float64)
BG_BOT = np.array([62, 52, 46], dtype=np.float64)
GRID_MAJOR = (72, 66, 60)
GRID_MINOR = (54, 50, 46)
SHADOW_COLOR = np.array([18, 16, 14], dtype=np.float64)


def smoothing_groups(verts, faces, crease_deg=32.0):
    """Kept for API compatibility (flat shading ignores it)."""
    return None


class Geo:
    __slots__ = ("verts", "faces", "albedo", "alpha", "shading", "groups",
                 "edges", "edge_faces")

    def __init__(self, verts, faces, albedo, alpha=1.0, shading="lambert",
                 groups=None, edges=None, edge_faces=None):
        self.verts = np.asarray(verts, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int32)
        self.albedo = np.asarray(albedo, dtype=np.float64)
        self.alpha = float(alpha)
        self.shading = shading


class Scene:
    def __init__(self, cam, light_dir=LIGHT_DIR, ambient=AMBIENT):
        self.cam = cam
        self.light_dir = np.asarray(light_dir, dtype=np.float64)
        self.ambient = float(ambient)
        self._bg = self._make_background(cam.width, cam.height)
        self._obj_cache = None      # (verts_ref, canvas_uint8)

    # ── background + grid (baked once; camera is fixed) ────────────────────────

    def _make_background(self, w, h):
        t = np.linspace(0.0, 1.0, h)[:, None]
        col = np.where(t < 0.5, BG_TOP * (1 - t * 2) + BG_MID * (t * 2),
                       BG_MID * (1 - (t - 0.5) * 2) + BG_BOT * ((t - 0.5) * 2))
        bg = np.broadcast_to(col[:, None, :], (h, w, 3)).astype(np.float64).copy()
        yy = (np.linspace(-1, 1, h)[:, None]) ** 2
        xx = (np.linspace(-1, 1, w)[None, :]) ** 2
        bg *= (1.0 - 0.16 * np.clip(np.sqrt((xx + yy) / 2.0), 0, 1) ** 1.6)[:, :, None]
        bg = np.ascontiguousarray(np.clip(bg, 0, 255).astype(np.uint8))
        self._bake_grid(bg)
        return bg

    def _bake_grid(self, bg):
        cam = self.cam
        H, W = bg.shape[:2]
        y0, G, major, minor = -0.9, 7.0, 0.5, 0.1
        z_near, maxd = -cam.dist + 0.6, 7.0 * 1.05

        def seg(p0, p1, color, base_alpha):
            mid = (p0 + p1) * 0.5
            alpha = base_alpha * max(0.0, 1.0 - np.hypot(mid[0], mid[2]) / maxd)
            if alpha < 0.02:
                return
            a0 = cam.project(p0[None, :])[0]; a1 = cam.project(p1[None, :])[0]
            if not (np.isfinite(a0).all() and np.isfinite(a1).all()):
                return
            ok, q0, q1 = cv2.clipLine((0, 0, W, H),
                                      (int(np.clip(a0[0], -1e5, 1e5)), int(np.clip(a0[1], -1e5, 1e5))),
                                      (int(np.clip(a1[0], -1e5, 1e5)), int(np.clip(a1[1], -1e5, 1e5))))
            if not ok:
                return
            x0, y0c = max(min(q0[0], q1[0]) - 1, 0), max(min(q0[1], q1[1]) - 1, 0)
            x1, y1 = min(max(q0[0], q1[0]) + 1, W), min(max(q0[1], q1[1]) + 1, H)
            if x1 <= x0 or y1 <= y0c:
                return
            roi = bg[y0c:y1, x0:x1]; ov = roi.copy()
            cv2.line(ov, (q0[0] - x0, q0[1] - y0c), (q1[0] - x0, q1[1] - y0c), color, 1, cv2.LINE_AA)
            cv2.addWeighted(ov, alpha, roi, 1 - alpha, 0, roi)

        for x in np.arange(-G, G + 1e-6, minor):
            mj = abs((x / major) - round(x / major)) < 1e-6
            seg(np.array([x, y0, z_near]), np.array([x, y0, G]), GRID_MAJOR if mj else GRID_MINOR, 0.55 if mj else 0.28)
        for z in np.arange(z_near, G + 1e-6, minor):
            mj = abs((z / major) - round(z / major)) < 1e-6
            seg(np.array([-G, y0, z]), np.array([G, y0, z]), GRID_MAJOR if mj else GRID_MINOR, 0.55 if mj else 0.28)

    # ── flat shading ───────────────────────────────────────────────────────────

    def _shade(self, geo):
        cam = self.cam
        px = cam.project(geo.verts)
        fv = geo.faces
        tri = px[fv].astype(np.int32)
        v0 = geo.verts[fv[:, 0]]; v1 = geo.verts[fv[:, 1]]; v2 = geo.verts[fv[:, 2]]
        n = np.cross(v1 - v0, v2 - v0)
        nl = np.linalg.norm(n, axis=1); nl[nl < 1e-12] = 1e-12
        n /= nl[:, None]
        bright = self.ambient + (1.0 - self.ambient) * np.abs(n @ self.light_dir)
        if geo.albedo.ndim == 1:
            base = geo.albedo[None, :]
        else:
            base = geo.albedo[fv].mean(axis=1)
        colors = np.clip(base * bright[:, None], 0, 255)
        depth = geo.verts[:, 2][fv].mean(axis=1) + cam.dist
        return tri, depth, colors

    def _paint(self, canvas, geos):
        all_tri, all_d, all_c = [], [], []
        for g in geos:
            if len(g.faces) == 0:
                continue
            tri, d, c = self._shade(g)
            all_tri.append(tri); all_d.append(d); all_c.append(np.broadcast_to(c, (len(d), 3)))
        if not all_tri:
            return
        tri = np.concatenate(all_tri); d = np.concatenate(all_d); c = np.concatenate(all_c)
        order = np.argsort(-d)
        tri, c = tri[order], c[order]
        for i in range(len(tri)):
            col = c[i]
            cv2.fillPoly(canvas, [tri[i]], (int(col[0]), int(col[1]), int(col[2])), lineType=cv2.LINE_AA)

    # ── main render ────────────────────────────────────────────────────────────

    def render(self, object_geo, hand_geos=()):
        cache = self._obj_cache
        if cache is not None and np.array_equal(cache[0], object_geo.verts):
            base = cache[1]
        else:
            base = self._bg.copy()
            self._contact_shadow(base, object_geo)
            self._paint(base, [object_geo])
            self._obj_cache = (object_geo.verts.copy(), base)

        canvas = base.copy()
        Hc, Wc = base.shape[:2]
        for hand in hand_geos:
            if hand is None or hand.alpha <= 0.02 or len(hand.faces) == 0:
                continue
            full = base.copy()
            self._paint(full, [object_geo, hand])
            hp = self.cam.project(hand.verts)
            x0 = max(int(hp[:, 0].min()) - 2, 0); y0 = max(int(hp[:, 1].min()) - 2, 0)
            x1 = min(int(hp[:, 0].max()) + 2, Wc); y1 = min(int(hp[:, 1].max()) + 2, Hc)
            if x1 <= x0 or y1 <= y0:
                continue
            sb = base[y0:y1, x0:x1]; sf = full[y0:y1, x0:x1]
            m = np.any(sf != sb, axis=2)
            if not m.any():
                continue
            a = hand.alpha
            sc = canvas[y0:y1, x0:x1]
            sc[m] = (sb[m] * (1 - a) + sf[m] * a).astype(np.uint8)
        return canvas

    def _contact_shadow(self, canvas, geo):
        gp = geo.verts.copy(); gp[:, 1] = -0.9
        sp = self.cam.project(gp)
        sp = sp[np.isfinite(sp).all(axis=1)]
        if len(sp) < 3:
            return
        cx, cy = sp[:, 0].mean(), sp[:, 1].mean()
        rx = max((sp[:, 0].max() - sp[:, 0].min()) * 0.55, 6)
        ry = max((sp[:, 1].max() - sp[:, 1].min()) * 0.55, 4)
        H, W = canvas.shape[:2]
        x0 = int(max(cx - rx * 1.6, 0)); x1 = int(min(cx + rx * 1.6, W))
        y0 = int(max(cy - ry * 1.6, 0)); y1 = int(min(cy + ry * 1.6, H))
        if x1 <= x0 or y1 <= y0:
            return
        layer = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.ellipse(layer, (int(cx - x0), int(cy - y0)), (int(rx), int(ry)), 0, 0, 360, 1.0, -1)
        k = min(max(3, (int(rx) // 4) | 1), 41)
        layer = cv2.GaussianBlur(layer, (k, k), 0) * 0.45
        roi = canvas[y0:y1, x0:x1].astype(np.float32)
        roi = roi * (1 - layer[:, :, None]) + SHADOW_COLOR * layer[:, :, None]
        canvas[y0:y1, x0:x1] = roi.astype(np.uint8)


def draw_gnomon(canvas, R, origin=None, length=46):
    H, W = canvas.shape[:2]
    if origin is None:
        origin = (72, H - 88)
    ox, oy = origin
    axes = [(R[:, 0], (0, 0, 255), "X"), (R[:, 1], (40, 180, 40), "Y"), (R[:, 2], (255, 90, 30), "Z")]
    axes.sort(key=lambda a: a[0][2])
    for vec, col, lab in axes:
        ex = int(ox + vec[0] * length); ey = int(oy - vec[1] * length)
        cv2.arrowedLine(canvas, (ox, oy), (ex, ey), col, 2, cv2.LINE_AA, tipLength=0.28)
        cv2.putText(canvas, lab, (ex + 3, ey + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
