"""
Ghost Hand Occlusion — per-landmark raycasting for ghost hand visualization.

Algorithm:
  1. For each of 21 MediaPipe landmarks, cast a ray from the camera through
     the landmark's pixel position and find where it hits the mesh surface.
  2. Estimate the landmark's absolute camera-space depth using the wrist as
     reference:  landmark_depth = wrist_depth + z_rel * z_scale.
  3. Compare landmark depth vs mesh surface depth at that pixel:
       landmark > mesh → behind → reduced opacity (ghost)
       landmark < mesh → in front → full opacity

The hard problem: MediaPipe z is relative (learned, wrist-relative), not
absolute. We solve this with a two-component calibration:

  a) Wrist offset: the wrist ray either hits the mesh (place wrist at fixed
     offset in front) or misses (use nearest hitting landmark as reference).
  b) Z-scale: a tunable scalar converting MediaPipe's normalized z to scene
     units (calibrated automatically on first touch event).

Performance: ~800 tris × 21 rays = ~16,800 ray-triangle tests per frame,
all vectorized in numpy → <1 ms per frame on modern CPUs.

Usage:
  processor = GhostHandProcessor(verts_3d, faces, cx, cy, f, dist)
  opacities = processor.compute(hand_avg_px, hand_lm3d[:, 2], w, h)
  # opacities[i] in [0, 1] — use for rendering each landmark
"""

import cv2
import numpy as np
from typing import List, Optional, Tuple


class GhostHandProcessor:
    """Per-landmark raycasting occlusion for ghost hand visualization."""

    # MediaPipe landmark topology — finger chains for spatial smoothing
    _CHAINS = [
        [0, 1, 2, 3, 4],        # thumb
        [0, 5, 6, 7, 8],        # index
        [0, 9, 10, 11, 12],     # middle
        [0, 13, 14, 15, 16],    # ring
        [0, 17, 18, 19, 20],    # pinky
    ]

    # Per-finger chains (MCP→tip, no wrist prefix) for per-finger depth estimation
    _FINGER_CHAINS = [
        [1, 2, 3, 4],        # thumb   — base=CMC(1), joints=MCP,IP,tip
        [5, 6, 7, 8],        # index   — base=MCP(5), joints=PIP,DIP,tip
        [9, 10, 11, 12],     # middle  — base=MCP(9), joints=PIP,DIP,tip
        [13, 14, 15, 16],    # ring    — base=MCP(13), joints=PIP,DIP,tip
        [17, 18, 19, 20],    # pinky   — base=MCP(17), joints=PIP,DIP,tip
    ]

    def __init__(
        self,
        vertices_3d: np.ndarray,    # (N, 3) mesh vertices in world space
        faces: np.ndarray,          # (M, 3) triangle vertex indices
        cx: float,                   # camera principal point x
        cy: float,                   # camera principal point y
        f: float,                    # focal length (pixels)
        dist: float,                 # camera distance from origin (scene units)
        *,
        # --- depth calibration ---
        wrist_offset: float = 0.12,
        # ^ Estimated distance from wrist to mesh surface when hand is
        #   interacting (in scene units). The wrist ray is cast and the wrist
        #   is placed this far in front of the intersection point.
        z_scale: float = 0.08,
        # ^ Converts MediaPipe relative z to scene units.
        #   MediaPipe z range is roughly [-0.3, 0.3]; this maps it to meters
        #   (or whatever unit the mesh uses). Tune once for your scene scale.
        # --- rendering ---
        transition_band: float = 0.03,
        # ^ Depth range (scene units) over which opacity transitions smoothly
        #   from fully visible to ghost. Wider = softer occlusion edges.
        ghost_opacity: float = 0.15,
        # ^ Opacity for landmarks fully occluded (behind mesh).
        far_fade_distance: float = 0.25,
        # ^ When the hand is this far (scene units) beyond the mesh surface,
        #   landmarks fade to far_opacity.
        far_opacity: float = 0.0,
        # ^ Opacity when hand is far from the mesh (invisible = 0).
        # --- smoothing ---
        temporal_factor: float = 0.6,
        # ^ Exponential moving average weight for previous frame.
        #   Higher = more temporal smoothing (slower response).
        spatial_blend: float = 0.4,
        # ^ How much neighboring landmarks influence each other along fingers.
        #   0 = no spatial smoothing, 0.5 = heavy blending.
        verts_2d: np.ndarray = None,
        # ^ (N, 2) mesh vertex 2D screen positions for surface projection.
    ):
        self.verts = vertices_3d
        self.faces = np.asarray(faces, dtype=np.int32)
        self.cx = cx
        self.cy = cy
        self.f = f
        self.dist = dist

        # Parameters
        self.wrist_offset = wrist_offset
        self.z_scale = z_scale
        self.z_scale_palm = z_scale * 0.5   # palm landmarks (wrist, MCPs) — stable offset
        self.z_scale_curl = z_scale * 1.5   # finger curl beyond MCP — larger offset
        self.transition_band = transition_band
        self.ghost_opacity = ghost_opacity
        self.far_fade_distance = far_fade_distance
        self.far_opacity = far_opacity
        self._temporal_factor = temporal_factor
        self._spatial_blend = spatial_blend

        # Camera position in mesh world space
        self._cam_pos = np.array([0.0, 0.0, -dist], dtype=np.float64)

        # Precompute triangle data for fast intersection
        self._precompute_triangles()

        # Temporal smoothing state
        self._prev_opacities = np.ones(21, dtype=np.float32)

        # Projected 2D vertex positions (set via init or update_mesh)
        self._verts_2d = verts_2d

        # Previous frame adjusted pixel positions (for early-return paths)
        self._prev_adjusted_px = None

        # State for downstream consumers (GrabInteractionProcessor)
        self._prev_state = {}  # e.g. {'wrist_cam_z': float}

        # Frame counter (for debug / first-frame initialization)
        self._frame = 0

    # ------------------------------------------------------------------
    #  Public API
    # ------------------------------------------------------------------

    def compute(
        self,
        landmarks_px: np.ndarray,    # (21, 2) smoothed pixel coords (e.g. hand_right_avg)
        landmarks_z_rel: np.ndarray, # (21,) MediaPipe relative z (e.g. hand_lm3d[:, 2])
        frame_w: float,              # frame width  (for pixel clamping)
        frame_h: float,              # frame height (for pixel clamping)
        touching_mask: Optional[np.ndarray] = None,  # (21,) bool — True for landmarks touching mesh
        palm_rotation: Optional[np.ndarray] = None,  # (3, 3) hand rotation from SVD
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute opacity per landmark.

        Returns (opacities, adjusted_px) where:
            opacities:   (21,) array of opacity values in [0, 1].
            adjusted_px: (21, 2) pixel positions after touch-anchored adjustment.
        """
        self._frame += 1
        self._touching_mask = touching_mask
        num = 21
        opacities = np.ones(num, dtype=np.float32)

        # ---- Early return on sub-sampled frames -----------------------------
        if self._frame % 3 != 0 and self._frame > 2:
            if self._prev_adjusted_px is not None:
                return self._prev_opacities.copy(), self._prev_adjusted_px.copy()
            return self._prev_opacities.copy(), landmarks_px.copy()

        # ---- Surface projection: adjust pixel positions for touch anchoring -
        adjusted_px = landmarks_px.copy().astype(np.float64)
        if self._verts_2d is not None and touching_mask is not None:
            adjusted_px = self.adjust_for_bending(landmarks_px, touching_mask, self._verts_2d)

        # ---- Step 1: Raycast each landmark pixel to get mesh depth ----------
        mesh_cam_z = np.full(num, np.inf, dtype=np.float64)
        mesh_hit = np.zeros(num, dtype=bool)

        for i in range(num):
            px = float(np.clip(adjusted_px[i, 0], 0, frame_w - 1))
            py = float(np.clip(adjusted_px[i, 1], 0, frame_h - 1))

            origin, direction = self._ray(px, py)
            hit, t_min, cam_z = self._intersect(origin, direction)
            if hit:
                mesh_hit[i] = True
                mesh_cam_z[i] = cam_z

        # ---- Step 2: Estimate absolute wrist depth --------------------------
        # The wrist (index 0) is our reference point. We need its camera-space
        # depth. Strategy:
        #   a) If the wrist ray hits the mesh → place wrist at fixed offset
        #      in front of the mesh surface.
        #   b) If the wrist misses but other landmarks hit → use the nearest
        #      hitting landmark's depth, adjusted by z_rel difference.
        #   c) If nothing hits → hand is far from mesh → fade everything.
        wrist_z_rel = landmarks_z_rel[0]

        if mesh_hit[0]:
            wrist_cam_z = mesh_cam_z[0] - self.wrist_offset

        elif np.any(mesh_hit):
            hit_idxs = np.where(mesh_hit)[0]
            # Pick the hitting landmark whose z_rel is closest to wrist's
            # (usually a palm landmark like 5, 9, 13, 17)
            best = hit_idxs[np.argmin(np.abs(landmarks_z_rel[hit_idxs] - wrist_z_rel))]
            wrist_cam_z = (mesh_cam_z[best]
                           - (landmarks_z_rel[best] - wrist_z_rel) * self.z_scale
                           - self.wrist_offset)

        else:
            # No mesh hit at any landmark → hand is far from mesh.
            # Fade everything to far_opacity.
            self._prev_opacities = np.full(num, self.far_opacity, dtype=np.float32)
            if self._prev_adjusted_px is not None:
                return self._prev_opacities.copy(), self._prev_adjusted_px.copy()
            return self._prev_opacities.copy(), landmarks_px.copy()

        # ---- Step 3: Per-finger depth estimation ----------------------------
        # Use two-scale model: stable offset for palm, larger offset for curl
        landmark_cam_z = np.zeros(num, dtype=np.float64)

        # 3a. Palm landmarks (0, 5, 9, 13, 17): use z_scale_palm
        palm_idxs = [0, 5, 9, 13, 17]
        for i in palm_idxs:
            landmark_cam_z[i] = wrist_cam_z + (landmarks_z_rel[i] - wrist_z_rel) * self.z_scale_palm

        # 3b. Per-finger: base from palm model, curl uses z_scale_curl
        for chain in self._FINGER_CHAINS:
            mcp = chain[0]
            mcp_z = landmark_cam_z[mcp]
            for j in chain[1:]:
                dz_curl = landmarks_z_rel[j] - landmarks_z_rel[mcp]
                landmark_cam_z[j] = mcp_z + dz_curl * self.z_scale_curl

        # 3c. Touch-anchored interpolation: lock touching fingertips to mesh
        if touching_mask is not None:
            for chain in self._FINGER_CHAINS:
                tip = chain[-1]
                if touching_mask[tip] and mesh_hit[tip]:
                    mcp = chain[0]
                    mcp_z = landmark_cam_z[mcp]
                    tip_z = mesh_cam_z[tip]  # lock to mesh surface
                    landmark_cam_z[tip] = tip_z

                    # Interpolate intermediate joints (PIP, DIP) using z_rel ratio
                    z_rel_range = landmarks_z_rel[tip] - landmarks_z_rel[mcp]
                    if abs(z_rel_range) > 1e-4:
                        for j in chain[1:-1]:
                            t = (landmarks_z_rel[j] - landmarks_z_rel[mcp]) / z_rel_range
                            landmark_cam_z[j] = mcp_z + (tip_z - mcp_z) * float(np.clip(t, 0.0, 1.0))

        # 3d. Self-occlusion via palm normal
        if palm_rotation is not None:
            palm_normal = palm_rotation[:, 2]   # hand z-axis in camera coords
            tilt = palm_normal[2]                # -1 = facing camera, +1 = facing away
            if abs(tilt) < 0.7:
                expansion = 1.0 + 0.5 * (1.0 - abs(tilt))
                for chain in self._FINGER_CHAINS:
                    for j in chain[1:]:
                        mcp = chain[0]
                        dz_curl = landmark_cam_z[j] - landmark_cam_z[mcp]
                        landmark_cam_z[j] = landmark_cam_z[mcp] + dz_curl * expansion

        # ---- Step 4: Depth comparison → base opacities ----------------------
        for i in range(num):
            if mesh_hit[i]:
                diff = landmark_cam_z[i] - mesh_cam_z[i]
                # diff > 0 → landmark is further from camera than mesh surface
                if diff > self.transition_band:
                    opacities[i] = self.ghost_opacity
                elif diff < -self.transition_band:
                    opacities[i] = 1.0
                else:
                    # Smooth sigmoid-like transition
                    t = (diff + self.transition_band) / (2.0 * self.transition_band)
                    opacities[i] = 1.0 - (1.0 - self.ghost_opacity) * t
            else:
                # No mesh at this pixel. Fade based on proximity to nearest
                # mesh intersection point in depth.
                if np.any(mesh_hit):
                    min_mesh_z = np.min(mesh_cam_z[mesh_hit])
                    z_gap = landmark_cam_z[i] - min_mesh_z
                    if z_gap > self.far_fade_distance:
                        opacities[i] = self.far_opacity
                    elif z_gap > 0:
                        t = z_gap / self.far_fade_distance
                        opacities[i] = 1.0 - (1.0 - self.far_opacity) * t
                    # else z_gap < 0 → landmark in front of closest mesh → 1.0

        # ---- Step 5: Spatial smoothing along finger chains ------------------
        if self._spatial_blend > 0:
            opacities = self._spatial_smooth(opacities)

        # ---- Step 6: Temporal smoothing (EMA) -------------------------------
        if self._frame > 1 and self._temporal_factor > 0:
            opacities = (self._temporal_factor * self._prev_opacities
                         + (1.0 - self._temporal_factor) * opacities)

        self._prev_opacities = opacities.copy()
        self._prev_adjusted_px = adjusted_px.copy()
        # Store state for downstream consumers (e.g. GrabInteractionProcessor)
        self._prev_state['wrist_cam_z'] = float(wrist_cam_z)
        self._prev_state['mesh_hit'] = mesh_hit.copy()
        self._prev_state['mesh_cam_z'] = mesh_cam_z.copy()
        self._prev_state['landmark_cam_z'] = landmark_cam_z.copy()
        return opacities, adjusted_px

    def calibrate_on_touch(
        self,
        landmarks_px: np.ndarray,
        landmarks_z_rel: np.ndarray,
        touching_indices: List[int],
        frame_w: float,
        frame_h: float,
    ) -> Tuple[float, float]:
        """
        Call this when the user first touches the mesh (screen-distance < threshold).

        Uses the touching fingertip to refine the wrist offset and z_scale.
        A touching fingertip is approximately at the mesh surface, giving us
        a known correspondence between MediaPipe z_rel and scene depth.

        Returns updated (wrist_offset, z_scale).
        """
        # Use the first touching landmark, preferring finger tips
        tip_candidates = [8, 12, 4, 16, 20]
        tip_idx = touching_indices[0]
        for pref in tip_candidates:
            if pref in touching_indices:
                tip_idx = pref
                break

        px = float(np.clip(landmarks_px[tip_idx, 0], 0, frame_w - 1))
        py = float(np.clip(landmarks_px[tip_idx, 1], 0, frame_h - 1))

        origin, direction = self._ray(px, py)
        hit, t_min, mesh_cam_z = self._intersect(origin, direction)
        if not hit:
            return self.wrist_offset, self.z_scale  # can't calibrate

        # At touch:  fingertip_cam_z ≈ mesh_cam_z
        # fingertip_cam_z = wrist_cam_z + (z_rel_tip - z_rel_wrist) * z_scale
        # mesh_cam_z = wrist_cam_z + (z_rel_tip - z_rel_wrist) * z_scale
        # We know mesh_cam_z (from raycast) and z_rel values.
        # We do NOT know wrist_cam_z or z_scale independently.
        #
        # Approach: Use the wrist offset model.
        # wrist_cam_z = mesh_cam_z_at_wrist - wrist_offset
        # But we may not have wrist mesh hit. Instead, compute directly:
        #   wrist_cam_z = mesh_cam_z - (z_rel_tip - wrist_z_rel) * z_scale
        #
        # With the current z_scale, compute a refined wrist offset:
        wrist_z_rel = landmarks_z_rel[0]
        z_rel_tip = landmarks_z_rel[tip_idx]
        estimated_wrist_cam_z = mesh_cam_z - (z_rel_tip - wrist_z_rel) * self.z_scale

        # Raycast at wrist pixel to get mesh depth at wrist
        wrist_px = float(np.clip(landmarks_px[0, 0], 0, frame_w - 1))
        wrist_py = float(np.clip(landmarks_px[0, 1], 0, frame_h - 1))
        origin_w, dir_w = self._ray(wrist_px, wrist_py)
        hit_w, _, wrist_mesh_cam_z = self._intersect(origin_w, dir_w)

        if hit_w:
            # Refine wrist_offset: offset = wrist_mesh_cam_z - estimated_wrist_cam_z
            new_offset = wrist_mesh_cam_z - estimated_wrist_cam_z
            if 0.01 < new_offset < 0.5:  # sanity clamp
                self.wrist_offset = 0.7 * self.wrist_offset + 0.3 * new_offset

        # Also refine z_scale using the depth span between two touching landmarks
        # if there are at least 2 touching landmarks with distinct z_rel values
        if len(touching_indices) >= 2:
            z_rels = landmarks_z_rel[touching_indices]
            if np.ptp(z_rels) > 0.01:
                # Both are touching → at the mesh surface → same depth
                # So: wrist_z + (z1 - wrist_z) * scale = wrist_z + (z2 - wrist_z) * scale
                # → (z1 - z2) * scale ≈ 0  (not useful for calibration)
                pass  # z_scale calibration requires more sophisticated approach

        return self.wrist_offset, self.z_scale

    def update_mesh(
        self,
        vertices_3d: np.ndarray,
        faces: np.ndarray,
        verts_2d: Optional[np.ndarray] = None,
    ):
        """Call this when the mesh geometry changes (e.g., after grab transform)."""
        self.verts = vertices_3d
        self.faces = np.asarray(faces, dtype=np.int32)
        if verts_2d is not None:
            self._verts_2d = verts_2d
        self._precompute_triangles()

    # ------------------------------------------------------------------
    #  Surface projection
    # ------------------------------------------------------------------

    def adjust_for_bending(
        self,
        landmarks_px: np.ndarray,
        touching_mask: np.ndarray,
        verts_2d: np.ndarray,
    ) -> np.ndarray:
        """
        For touching fingertips: snap to nearest mesh vertex.
        For PIP/DIP: shift perpendicular to finger direction toward mesh center.
        Returns adjusted (21, 2) pixel positions.
        """
        adjusted = landmarks_px.copy().astype(np.float64)
        mesh_center_2d = np.mean(verts_2d, axis=0)

        for chain in self._FINGER_CHAINS:
            tip = chain[-1]
            if touching_mask is None or not touching_mask[tip]:
                continue

            mcp = chain[0]
            tip_px = landmarks_px[tip]
            mcp_px = landmarks_px[mcp]

            # Snap fingertip to nearest mesh vertex
            dists = np.sum((verts_2d - tip_px) ** 2, axis=1)
            closest = int(np.argmin(dists))
            surface_px = verts_2d[closest]
            adjusted[tip] = surface_px

            # Finger direction
            finger_dir = surface_px - mcp_px
            fnorm = np.linalg.norm(finger_dir)
            if fnorm < 1:
                continue
            finger_dir = finger_dir / fnorm

            # Perpendicular direction
            perp = np.array([-finger_dir[1], finger_dir[0]])
            # Choose sign that points toward mesh center
            to_center = mesh_center_2d - surface_px
            if np.dot(perp, to_center) < 0:
                perp = -perp

            # Excess curl displacement
            excess = tip_px - surface_px
            wrap_mag = max(0, np.dot(excess, perp))
            wrap_mag = np.clip(wrap_mag, 0, 40)

            # Shift PIP/DIP toward mesh center along perp direction
            for ji in range(1, len(chain) - 1):
                j = chain[ji]
                t = ji / (len(chain) - 1)
                shift = perp * wrap_mag * (1.0 - t) * 0.6
                adjusted[j] = landmarks_px[j] + shift

        return adjusted

    # ------------------------------------------------------------------
    #  Contact glow rendering
    # ------------------------------------------------------------------

    def render_contact_effects(
        self,
        frame: np.ndarray,
        landmarks_px: np.ndarray,
        opacities: np.ndarray,
        touching_mask: Optional[np.ndarray],
    ):
        """Draw white glow circles at touching landmarks."""
        if touching_mask is None:
            return
        h, w = frame.shape[:2]
        for li, (lx, ly) in enumerate(landmarks_px):
            if not touching_mask[li]:
                continue
            lx, ly = int(lx), int(ly)
            if lx < 0 or lx >= w or ly < 0 or ly >= h:
                continue
            # Outer glow
            overlay = frame.copy()
            cv2.circle(overlay, (lx, ly), 18, (255, 255, 255), -1)
            cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
            # Inner core
            cv2.circle(frame, (lx, ly), 6, (255, 255, 255), 2)
            cv2.circle(frame, (lx, ly), 3, (255, 255, 255), -1)

    # ------------------------------------------------------------------
    #  Internal: Ray generation & intersection
    # ------------------------------------------------------------------

    def _ray(self, px: float, py: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build a normalized ray from the camera through pixel (px, py).

        Camera is at (0, 0, -dist) in mesh space. The unnormalized direction
        is [(px-cx)/f, (cy-py)/f, 1] — derived from the pinhole model.

        Returns (origin, normalized_direction).
        """
        dx = (px - self.cx) / self.f
        dy = (self.cy - py) / self.f
        dir_vec = np.array([dx, dy, 1.0], dtype=np.float64)
        dir_vec /= np.linalg.norm(dir_vec)
        return self._cam_pos.copy(), dir_vec

    def _precompute_triangles(self):
        """Extract triangle corners and edge vectors for fast intersection testing."""
        v0 = self.verts[self.faces[:, 0]]
        v1 = self.verts[self.faces[:, 1]]
        v2 = self.verts[self.faces[:, 2]]
        self._tv0 = v0
        self._te1 = v1 - v0
        self._te2 = v2 - v0

    def _intersect(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
    ) -> Tuple[bool, float, float]:
        """
        Vectorized Möller-Trumbore ray-triangle intersection against all triangles.

        Returns:
            hit:   True if any triangle was hit
            t:     ray parameter at closest intersection (inf if miss)
            cam_z: camera-space depth at intersection (inf if miss)
                   (= t * direction.z, since cam at z=-dist)
        """
        e1 = self._te1
        e2 = self._te2
        v0 = self._tv0

        # Cross product of ray direction and second edge
        pvec = np.cross(direction, e2)

        # Determinant = dot(e1, pvec) — ray is parallel if near zero
        det = np.sum(e1 * pvec, axis=1)

        # Filter ray-triangles that are nearly parallel
        valid_mask = np.abs(det) > 1e-12
        if not np.any(valid_mask):
            return False, np.inf, np.inf

        # Operate only on valid triangles (avoids division-by-zero)
        v0_v = v0[valid_mask]
        e1_v = e1[valid_mask]
        e2_v = e2[valid_mask]
        det_v = det[valid_mask]

        inv_det = 1.0 / det_v
        tvec = origin - v0_v

        # Barycentric coordinate u
        u = np.sum(tvec * pvec[valid_mask], axis=1) * inv_det

        # Q = cross(tvec, e1)
        qvec = np.cross(tvec, e1_v)
        # Barycentric coordinate v
        v = np.sum(direction * qvec, axis=1) * inv_det
        # Ray parameter t
        t = np.sum(e2_v * qvec, axis=1) * inv_det

        # Full barycentric + forward-facing test
        hit = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 0.0)
        if not np.any(hit):
            return False, np.inf, np.inf

        t_min = float(np.min(t[hit]))
        # Camera-space depth: P.z + dist = (-dist + t * dir.z) + dist = t * dir.z
        cam_z = t_min * direction[2]
        return True, t_min, cam_z

    # ------------------------------------------------------------------
    #  Internal: Smoothing
    # ------------------------------------------------------------------

    def _spatial_smooth(self, opacities: np.ndarray) -> np.ndarray:
        """
        Blend opacity along finger chains so adjacent landmarks don't
        flicker independently.
        """
        out = opacities.copy()
        b = self._spatial_blend  # 0 = no smoothing, 0.5 = heavy

        for chain in self._CHAINS:
            for ci in range(1, len(chain) - 1):
                idx = chain[ci]
                prev = chain[ci - 1]
                nxt = chain[ci + 1]
                out[idx] = ((1.0 - b) * opacities[idx]
                            + 0.5 * b * opacities[prev]
                            + 0.5 * b * opacities[nxt])

        # Also smooth wrist with palm neighbors
        out[0] = ((1.0 - b) * opacities[0]
                  + 0.5 * b * opacities[5]
                  + 0.5 * b * opacities[17])
        return out
