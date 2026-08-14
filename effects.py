"""
effects.py — contact feedback for VisualCAD.

Replaces hard white dots with:
  * a soft additive GLOW at fingertips touching the object (subtle, themed),
  * an expanding RIPPLE ring on grab / release ("click into place"), fading out.

Everything is additive/blended on the finished BGR canvas, sized to small ROIs.
"""

from __future__ import annotations

import numpy as np
import cv2

FINGERTIPS = (4, 8, 12, 16, 20)
GLOW_COLOR = np.array([235, 240, 255], dtype=np.float32)   # soft warm-white (BGR)
RIPPLE_COLOR = (235, 240, 255)


def _soft_glow(canvas, x, y, radius, intensity, color):
    """Additive radial glow (gaussian falloff) within a small ROI."""
    r = int(radius)
    if r < 2 or intensity <= 0.01:
        return
    H, W = canvas.shape[:2]
    x0, y0 = max(x - r, 0), max(y - r, 0)
    x1, y1 = min(x + r, W), min(y + r, H)
    if x1 <= x0 or y1 <= y0:
        return
    gx = np.arange(x0, x1) - x
    gy = (np.arange(y0, y1) - y)[:, None]
    d2 = (gx[None, :] ** 2 + gy ** 2).astype(np.float32)
    fall = np.exp(-d2 / (2.0 * (radius * 0.45) ** 2)) * float(intensity)
    roi = canvas[y0:y1, x0:x1].astype(np.float32)
    roi += fall[:, :, None] * color[None, None, :]
    canvas[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


class Effects:
    def __init__(self, decay=0.88):
        self.decay = decay
        self.blips = {}   # handed -> np.ndarray(5) ripple/blip energy per fingertip

    def trigger(self, event):
        _kind, handed = event
        self.blips[handed] = np.ones(5, dtype=np.float64)

    def step(self):
        for h in list(self.blips):
            self.blips[h] *= self.decay
            if self.blips[h].max() < 0.04:
                del self.blips[h]

    def draw(self, canvas, hands_info, cam, obj_world, obj_radius):
        H, W = canvas.shape[:2]
        thresh = 0.20 * obj_radius
        for info in hands_info:
            blip = self.blips.get(info["handed"])
            pts = info["pts"]
            hovering = info["grabbing"] or info["alpha"] >= 0.5
            for k, ti in enumerate(FINGERTIPS):
                px = cam.project(pts[ti][None, :])[0]
                x, y = int(px[0]), int(px[1])
                if x < 0 or x >= W or y < 0 or y >= H:
                    continue

                # soft contact glow when the fingertip is near the object surface
                if hovering:
                    d = float(np.linalg.norm(obj_world - pts[ti], axis=1).min())
                    if d < thresh:
                        c = 1.0 - d / thresh
                        _soft_glow(canvas, x, y, 10 + 10 * c, 0.45 * c, GLOW_COLOR)

                # expanding ripple ring on grab / release
                if blip is not None and blip[k] > 0.05:
                    b = float(blip[k])
                    _soft_glow(canvas, x, y, 12 + 14 * b, 0.5 * b, GLOW_COLOR)
                    rr = int(6 + 26 * (1.0 - b))           # grows as it fades
                    ov = canvas.copy()
                    cv2.circle(ov, (x, y), rr, RIPPLE_COLOR, 2, cv2.LINE_AA)
                    cv2.addWeighted(ov, 0.5 * b, canvas, 1 - 0.5 * b, 0, canvas)
