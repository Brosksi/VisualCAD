"""
Ghost Hand Grab — enhanced ghost hand with surface-aware finger bending,
per-finger depth calibration, contact effects, and per-finger articulation.

Extends GhostHandProcessor with grab-specific enhancements.

Usage:
  from ghost_hand_grab import GrabInteractionProcessor
  
  gip = GrabInteractionProcessor(ghost_proc, verts_2d, verts_3d, faces_arr)
  
  # Each frame:
  gip.update_mesh(verts_2d, verts_3d, faces_arr)  # if mesh changed
  
  # Preprocess: adjust landmark positions for finger bending
  adjusted_px = gip.project_surface(pts_np, lm3d, touching_mask)
  
  # Standard opacity computation with adjusted landmarks
  opacities = ghost_proc.compute(adjusted_px, lm3d[:, 2], w, h)
  
  # Postprocess: apply per-finger articulation biases
  opacities = gip.articulate_opacities(opacities, lm3d, touching_mask)
  
  # Render contact effects
  gip.render_contacts(frame, adjusted_px, opacities, touching_mask)
"""

import numpy as np
import cv2
from typing import List, Tuple, Optional


# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

FINGER_TIPS = np.array([4, 8, 12, 16, 20], dtype=np.int32)
FINGER_MCPS = np.array([2, 5, 9, 13, 17], dtype=np.int32)
# Finger chains (indices into 21 landmark array), MCP → tip
FINGER_CHAINS = [
    [2, 3, 4],      # thumb: CMC→MCP→IP→tip  (index 0=wrist, 1=CMC)
    [5, 6, 7, 8],   # index
    [9, 10, 11, 12],# middle
    [13, 14, 15, 16],# ring
    [17, 18, 19, 20],# pinky
]

# Each finger's baseline opacity bias during a grab
#   thumb opposes, index aims/points, middle leads the grip,
#   ring and pinky curl behind → more ghosted
GRAB_OPACITY_BIAS = np.array([-0.05, 0.0, 0.0, -0.15, -0.30], dtype=np.float32)


# ---------------------------------------------------------------------------
#  1. Per-Finger Depth Estimator
# ---------------------------------------------------------------------------

class PerFingerDepthEstimator:
    """
    Per-finger calibrated depth estimation with cosine-law correction for
    finger orientation.

    The core idea: each finger has its own z_scale factor because
    MediaPipe's relative z accuracy varies along the hand (thumb is
    noisier, pinky has a different perspective baseline, etc.).

    Calibration happens automatically when a fingertip first contacts
    the mesh surface — at that moment we know the true surface depth
    (from raycasting), and we can solve for that finger's scale factor.

    Additionally, when a finger points toward/away from the camera,
    the effective depth-per-z_rel changes. We correct for this using
    the angle between the finger direction and the camera view axis.
    """

    def __init__(self, base_z_scale: float = 0.08, wrist_offset: float = 0.12):
        self.base_z_scale = base_z_scale
        self.wrist_offset = wrist_offset

        # Per-finger z_scale, initialized to base
        self.finger_z_scale = np.full(5, base_z_scale, dtype=np.float32)

        # Per-finger offset bias (small residual correction)
        self.finger_offset = np.zeros(5, dtype=np.float32)

        # Calibration state: which fingers have been calibrated at least once
        self.calibrated = np.zeros(5, dtype=bool)

        # Smoothing for calibration values
        self._ema_factor = 0.7

    def calibrate_on_touch(
        self,
        finger_idx: int,
        tip_cam_z: float,       # surface depth from raycast at fingertip
        wrist_cam_z: float,     # estimated wrist depth
        z_rel_tip: float,
        z_rel_wrist: float,
    ):
        """
        Called when a fingertip contacts the mesh.

        At contact:  tip_cam_z ≈ wrist_cam_z + (z_rel_tip - z_rel_wrist) * scale
        Solve for scale: scale = (tip_cam_z - wrist_cam_z) / (z_rel_tip - z_rel_wrist)
        """
        delta_z_rel = z_rel_tip - z_rel_wrist
        if abs(delta_z_rel) < 1e-6:
            return

        new_scale = (tip_cam_z - wrist_cam_z) / delta_z_rel

        # Sanity clamp: must be positive and in a reasonable range
        if new_scale < 0.005 or new_scale > 0.5:
            return

        # EMA blend to avoid jittery calibration
        if self.calibrated[finger_idx]:
            self.finger_z_scale[finger_idx] = (
                self._ema_factor * self.finger_z_scale[finger_idx]
                + (1.0 - self._ema_factor) * new_scale
            )
        else:
            self.finger_z_scale[finger_idx] = new_scale
            self.calibrated[finger_idx] = True

    def estimate_depth(
        self,
        wrist_cam_z: float,
        landmark_idx: int,
        landmarks_z_rel: np.ndarray,   # (21,)
        wrist_z_rel: float,
        finger_dirs_3d: Optional[np.ndarray] = None,  # (5, 3) finger direction vectors
    ) -> float:
        """
        Estimate absolute camera-space depth for a single landmark.

        Applies:
          1. Per-finger z_scale
          2. Cosine-law correction (finger orientation relative to camera)
          3. Per-finger offset bias
        """
        fi = self._finger_of_landmark(landmark_idx)
        z_scale = self.finger_z_scale[fi]

        # Base estimation
        depth = wrist_cam_z + (landmarks_z_rel[landmark_idx] - wrist_z_rel) * z_scale

        # Cosine-law correction
        if finger_dirs_3d is not None and landmark_idx in FINGER_TIPS:
            # The MediaPipe z axis points toward camera. When a finger
            # points along the view direction, small changes in MediaPipe
            # z correspond to larger changes in actual depth.
            view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            cos_angle = abs(np.dot(finger_dirs_3d[fi], view_dir))
            if cos_angle > 0.15:  # avoid singularity at 90°
                # Effective scale = z_scale / cos(angle)
                # This pulls landmarks closer when finger points at camera,
                # and pushes them back when pointing away.
                correction = 1.0 / cos_angle
                depth = wrist_cam_z + (
                    landmarks_z_rel[landmark_idx] - wrist_z_rel
                ) * z_scale * correction

        # Per-finger offset bias (small residual correction)
        depth += self.finger_offset[fi]

        return depth

    @staticmethod
    def _finger_of_landmark(landmark_idx: int) -> int:
        """Map any MediaPipe landmark index to finger index 0-4."""
        if landmark_idx <= 4:
            return 0  # thumb
        elif landmark_idx <= 8:
            return 1  # index
        elif landmark_idx <= 12:
            return 2  # middle
        elif landmark_idx <= 16:
            return 3  # ring
        else:
            return 4  # pinky


# ---------------------------------------------------------------------------
#  2. Surface Projector — finger bending on contact
# ---------------------------------------------------------------------------

class SurfaceProjector:
    """
    Projects finger joints onto the mesh surface when touching,
    creating the illusion of fingers wrapping around the object.

    How it works:
      When a fingertip contacts the mesh surface and the user continues
      curling the finger, the real landmark position moves "past" the
      surface (into occlusion). Instead of rendering the finger as
      penetrating the mesh, we:

      1. Snap the fingertip position to the nearest mesh surface point.
      2. Compute the displacement between the real fingertip and the
         surface point — this represents "excess curl."
      3. Convert that excess curl into a lateral shift of the PIP and
         DIP joints along the mesh surface contour direction, making
         the finger appear to wrap around.

    The wrap direction is the component of "toward mesh center" that is
    perpendicular to the finger axis — this naturally curves the finger
    around the object's silhouette.
    """

    def __init__(self, verts_2d: np.ndarray, verts_3d: np.ndarray, faces: np.ndarray):
        # Mesh geometry
        self.verts_2d = verts_2d
        self.verts_3d = verts_3d
        self.faces = faces

        # Precomputed vertex normals (recomputed on mesh update)
        self.vertex_normals = self._compute_vertex_normals()

        # Per-finger contact state: snapshot of initial touch for each finger
        # Stores the first-contact surface position, finger direction, etc.
        self._contact_state: List[Optional[dict]] = [None] * 5

        # Nearest-vertex cache: precomputed KD-tree-like mapping from
        # landmark pixel positions to nearest mesh vertex. We use a
        # simple iterative scan since N ≈ 400.
        self._mesh_center_2d = np.mean(verts_2d, axis=0)

    def update_mesh(self, verts_2d, verts_3d, faces):
        """Call when mesh geometry changes."""
        self.verts_2d = verts_2d
        self.verts_3d = verts_3d
        self.faces = faces
        self.vertex_normals = self._compute_vertex_normals()
        self._mesh_center_2d = np.mean(verts_2d, axis=0)

    def project(
        self,
        landmarks_px: np.ndarray,     # (21, 2) smoothed pixel coords
        landmarks_3d: np.ndarray,     # (21, 3) MediaPipe normalized xyz
        touching_mask: np.ndarray,    # (21,) bool mask
    ) -> np.ndarray:
        """
        Returns adjusted pixel positions with fingers bent around the mesh surface.

        Only modifies landmarks whose fingertip is touching the mesh.
        Non-touching landmarks are returned unchanged.
        """
        adjusted = landmarks_px.copy().astype(np.float64)
        mesh_px = self.verts_2d  # (N, 2) screen coords of all mesh vertices

        for fi, chain in enumerate(FINGER_CHAINS):
            tip_idx = chain[-1]
            if not touching_mask[tip_idx]:
                # Reset contact state when finger lifts off
                self._contact_state[fi] = None
                continue

            mcp_idx = chain[0]
            mcp_px = landmarks_px[mcp_idx].astype(np.float64)
            tip_px = landmarks_px[tip_idx].astype(np.float64)

            # ── Find closest mesh vertex to fingertip ──────────────
            dists = np.sum((mesh_px - tip_px) ** 2, axis=1)
            closest_vidx = int(np.argmin(dists))
            surface_px = mesh_px[closest_vidx].astype(np.float64)

            # ── Snap fingertip to mesh surface ─────────────────────
            adjusted[tip_idx] = surface_px

            # ── Finger direction (MCP → surface point) ─────────────
            finger_dir = surface_px - mcp_px
            finger_len = max(np.linalg.norm(finger_dir), 1.0)
            finger_dir /= finger_len

            # ── Excess curl = real tip displacement past surface ───
            displacement = tip_px - surface_px

            # ── Wrap direction: component of "toward mesh center"
            #    that is perpendicular to the finger axis ────────────
            to_mesh = self._mesh_center_2d - surface_px
            wrap_dir = to_mesh - np.dot(to_mesh, finger_dir) * finger_dir
            wrap_norm = np.linalg.norm(wrap_dir)
            if wrap_norm > 1.0:
                wrap_dir /= wrap_norm
            else:
                # Fallback: use the perpendicular direction to finger
                wrap_dir = np.array([-finger_dir[1], finger_dir[0]])

            # ── Amount of wrap (how much the finger curls around) ──
            # The component of the displacement perpendicular to the
            # finger direction, projected onto the wrap direction.
            perp_comp = displacement - np.dot(displacement, finger_dir) * finger_dir
            wrap_mag = np.dot(perp_comp, wrap_dir)

            # Only positive wrap (curling around, not pulling away)
            wrap_mag = max(0.0, wrap_mag)

            # Clamp to a believable pixel range
            wrap_mag = np.clip(wrap_mag, 0.0, 40.0)

            # ── Apply wrap to PIP and DIP joints ───────────────────
            # Joints closer to the tip wrap more; MCP stays fixed.
            for ji in range(1, len(chain) - 1):
                joint_idx = chain[ji]
                joint_px = landmarks_px[joint_idx].astype(np.float64)

                # t = 0 at tip (full shift), t = 1 at MCP (no shift)
                t = ji / (len(chain) - 1)
                shift = wrap_dir * wrap_mag * (1.0 - t) * 0.6

                adjusted[joint_idx] = joint_px + shift

            # ── Store contact state for temporal coherence ─────────
            self._contact_state[fi] = {
                'surface_px': surface_px.copy(),
                'finger_dir': finger_dir.copy(),
                'wrap_dir': wrap_dir.copy(),
            }

        return adjusted

    def _compute_vertex_normals(self) -> np.ndarray:
        """Compute per-vertex normals by averaging adjacent face normals."""
        normals = np.zeros((self.verts_3d.shape[0], 3), dtype=np.float64)

        for i0, i1, i2 in self.faces:
            v0 = self.verts_3d[i0]
            v1 = self.verts_3d[i1]
            v2 = self.verts_3d[i2]

            edge1 = v1 - v0
            edge2 = v2 - v0
            fn = np.cross(edge1, edge2)
            fn_len = np.linalg.norm(fn)
            if fn_len > 1e-12:
                fn /= fn_len
                normals[i0] += fn
                normals[i1] += fn
                normals[i2] += fn

        # Normalize
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return normals / norms


# ---------------------------------------------------------------------------
#  3. Finger Articulator — per-finger grab analysis
# ---------------------------------------------------------------------------

class FingerArticulator:
    """
    Analyzes each finger's pose during a grab interaction.

    Computes per-finger:
    - curl_angle:    0 = straight, 1 = fully curled (relative to palm)
    - grab_strength: how much the finger is actively gripping
    - opacity_bias:  how much to reduce opacity based on finger role

    The five fingers have distinct roles during a grab:
      Thumb  (fi=0): opposes other fingers, often wraps behind
      Index  (fi=1): points or touches, stays visible
      Middle (fi=2): strongest grip, leads contact
      Ring   (fi=3): often curls behind → more ghosted
      Pinky  (fi=4): weakest, most often occluded → most ghosted
    """

    def __init__(self):
        # Per-finger smooth state
        self.smoothed_curl = np.zeros(5, dtype=np.float32)
        self.smoothed_grab = np.zeros(5, dtype=np.float32)
        self._ema = 0.65

    def compute(
        self,
        landmarks_3d: np.ndarray,   # (21, 3) MediaPipe normalized
        finger_dirs_3d: np.ndarray, # (5, 3) finger direction vectors in MP space
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (curl_angles, grab_strengths, opacity_biases) each shape (5,).

        curl_angles[fi]:  0–1, how curled the finger is
        grab_strengths[fi]: 0–1, how actively the finger is gripping
        opacity_biases[fi]: opacity adjustment for this finger (-1 to 0)
        """
        # ── Palm plane normal via PCA on palm landmarks ────────────
        palm_idxs = [0, 5, 9, 13, 17]
        palm_pts = landmarks_3d[palm_idxs]
        centroid = palm_pts.mean(axis=0)
        centered = palm_pts - centroid
        _, _, Vt = np.linalg.svd(centered, full_matrices=False)
        palm_normal = Vt[2]
        # Ensure it points toward the camera (positive z direction)
        if palm_normal[2] < 0:
            palm_normal = -palm_normal

        curls = np.zeros(5, dtype=np.float32)
        grabs = np.zeros(5, dtype=np.float32)
        biases = GRAB_OPACITY_BIAS.copy().astype(np.float32)

        for fi in range(5):
            mcp = landmarks_3d[FINGER_MCPS[fi]]
            tip = landmarks_3d[FINGER_TIPS[fi]]

            # ── Curl angle ─────────────────────────────────────────
            finger_vec = tip - mcp
            finger_len = np.linalg.norm(finger_vec)
            if finger_len > 1e-6:
                # Project finger direction onto palm normal
                # sin(angle): 0 when finger lies in palm plane,
                # 1 when finger points perpendicular to palm.
                proj = abs(np.dot(finger_vec / finger_len, palm_normal))
                curls[fi] = np.clip(proj, 0.0, 1.0)

            # ── Grab strength ──────────────────────────────────────
            # Combines curl angle with finger shortening.
            # A curled finger is shorter from MCP to tip than a straight one.
            mcp_to_tip_len = finger_len

            # Estimate rest length from the landmark data
            # (approximate: use max observed length as rest length)
            # Simpler: use the length ratio compared to the max across fingers
            rest_len = np.linalg.norm(
                landmarks_3d[FINGER_MCPS[fi]] - landmarks_3d[FINGER_TIPS[fi]]
            )

            # If the current length is significantly shorter, the finger
            # is curled (compressed in projection).
            shortening = 0.0
            if rest_len > 1e-6:
                # Normalize by finger index difference — thumb is shorter
                normalized_len = mcp_to_tip_len / rest_len
                shortening = max(0.0, 1.0 - normalized_len) * 0.5

            grabs[fi] = np.clip(0.7 * curls[fi] + 0.3 * shortening, 0.0, 1.0)

            # ── Opacity bias ───────────────────────────────────────
            # Additional bias based on how much the finger is curling
            # behind the mesh (estimated from view direction alignment).
            if fi < len(finger_dirs_3d):
                view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                dot_view = np.dot(finger_dirs_3d[fi], view_dir)
                # Negative dot → finger pointing away from camera → behind mesh
                if dot_view < 0:
                    behind_amount = min(1.0, -dot_view * 2.0)
                    biases[fi] -= behind_amount * 0.3

        # ── Temporal smoothing ─────────────────────────────────────
        self.smoothed_curl = (
            self._ema * self.smoothed_curl + (1.0 - self._ema) * curls
        )
        self.smoothed_grab = (
            self._ema * self.smoothed_grab + (1.0 - self._ema) * grabs
        )

        return self.smoothed_curl, self.smoothed_grab, biases

    @staticmethod
    def bias_for_landmark(landmark_idx: int, biases: np.ndarray) -> float:
        """Get the opacity bias for a specific landmark index."""
        if landmark_idx <= 4:
            return biases[0]
        elif landmark_idx <= 8:
            return biases[1]
        elif landmark_idx <= 12:
            return biases[2]
        elif landmark_idx <= 16:
            return biases[3]
        else:
            return biases[4]


# ---------------------------------------------------------------------------
#  4. Contact Renderer — visual effects at touch points
# ---------------------------------------------------------------------------

class ContactRenderer:
    """
    Renders visual feedback at points where the ghost hand contacts the mesh.

    Effects:
      - **Outer glow**: soft white halo around contact points
      - **Pulse ring**: slowly expanding/contracting ring at each fingertip
      - **Bright core**: small white dot at the exact contact point
      - **Compression ring**: subtle ring showing pressure
      - **Contact spark**: brief flash on initial contact

    All effects are modulated by `grab_intensity` (0–1) so they fade in
    smoothly as the hand transitions from open to grabbing.
    """

    def __init__(self):
        self._frame = 0

        # Spark state: tracks which fingertips just made contact
        self._prev_touching = np.zeros(21, dtype=bool)
        self._spark_timer = np.zeros(21, dtype=np.float32)  # counts down from 1.0

    def render(
        self,
        frame: np.ndarray,
        landmarks_px: np.ndarray,    # (21, 2) pixel positions (already adjusted)
        opacities: np.ndarray,       # (21,) opacity values
        touching_mask: np.ndarray,   # (21,) bool
        grab_intensity: float,       # 0.0 = open hand, 1.0 = full grab
    ):
        """Draw contact effects onto the frame."""
        self._frame += 1
        h, w = frame.shape[:2]

        # ── Detect new contacts ────────────────────────────────────
        new_touches = touching_mask & ~self._prev_touching
        self._prev_touching = touching_mask.copy()

        # Initialize sparks on new touches
        self._spark_timer[new_touches] = 1.0

        # Decay all sparks
        self._spark_timer[touching_mask] = np.maximum(
            0.0, self._spark_timer[touching_mask] - 0.05
        )
        self._spark_timer[~touching_mask] = 0.0

        # ── Render effects per touching landmark ───────────────────
        for li in range(21):
            if not touching_mask[li]:
                continue

            lx, ly = int(landmarks_px[li, 0]), int(landmarks_px[li, 1])

            # Clamp to frame bounds
            lx = np.clip(lx, 0, w - 1)
            ly = np.clip(ly, 0, h - 1)

            is_tip = li in [4, 8, 12, 16, 20]
            opacity = opacities[li]
            spark = self._spark_timer[li]
            intensity = grab_intensity * opacity

            # ── Fingertip glow ─────────────────────────────────────
            if is_tip and intensity > 0.05:
                # Outer glow (soft, large)
                glow_radius = 18 + int(8 * intensity)
                overlay = frame.copy()
                cv2.circle(
                    overlay, (lx, ly), glow_radius,
                    (255, 255, 255), -1
                )
                cv2.addWeighted(
                    overlay, 0.12 * intensity,
                    frame, 1.0 - 0.12 * intensity,
                    0, frame
                )

                # Pulse ring (slow oscillation)
                pulse = 0.5 + 0.5 * np.sin(self._frame * 0.08)
                ring_radius = 12 + int(8 * pulse * intensity)
                ring_brightness = int(140 + 115 * intensity)
                cv2.circle(
                    frame, (lx, ly), ring_radius,
                    (ring_brightness, ring_brightness, 255),
                    1
                )

                # Bright core
                core_radius = max(2, int(4 * intensity))
                cv2.circle(frame, (lx, ly), core_radius, (255, 255, 255), -1)

            # ── Compression ring (any touching joint) ──────────────
            if intensity > 0.1:
                cv2.circle(
                    frame, (lx, ly), 10,
                    (100, 200, 255), 1
                )

            # ── Spark on initial contact ───────────────────────────
            if spark > 0.0 and is_tip:
                spark_radius = int(6 + 20 * spark)
                spark_brightness = int(255 * spark)
                cv2.circle(
                    frame, (lx, ly), spark_radius,
                    (spark_brightness, spark_brightness, 255),
                    2
                )
                # Inner white flash
                cv2.circle(
                    frame, (lx, ly), max(1, int(4 * spark)),
                    (255, 255, 255), -1
                )


# ---------------------------------------------------------------------------
#  5. GrabInteractionProcessor — main orchestrator
# ---------------------------------------------------------------------------

class GrabInteractionProcessor:
    """
    Orchestrates all grab-specific ghost hand enhancements.

    Usage:
      gip = GrabInteractionProcessor(ghost_proc, verts_2d, verts_3d, faces_arr)

      # Each frame:
      gip.update_mesh(verts_2d, verts_3d, faces_arr)  # if mesh changed

      adjusted_px = gip.project_surface(pts_np, lm3d, touching_mask)
      opacities = ghost_proc.compute(adjusted_px, lm3d[:, 2], w, h)
      opacities = gip.articulate_opacities(opacities, lm3d, touching_mask)
      gip.render_contacts(frame, adjusted_px, opacities, touching_mask)
    """

    def __init__(
        self,
        ghost_proc,                    # GhostHandProcessor instance
        verts_2d: np.ndarray,          # (N, 2) mesh screen coords
        verts_3d: np.ndarray,          # (N, 3) mesh world coords
        faces: np.ndarray,             # (M, 3) triangle indices
        *,
        # Depth estimation
        base_z_scale: float = 0.08,
        wrist_offset: float = 0.12,
        # Smoothing
        temporal_alpha: float = 0.7,
    ):
        self.ghost_proc = ghost_proc

        # Sub-components
        self.depth_estimator = PerFingerDepthEstimator(base_z_scale, wrist_offset)
        self.surface_projector = SurfaceProjector(verts_2d, verts_3d, faces)
        self.articulator = FingerArticulator()
        self.contact_renderer = ContactRenderer()

        # State
        self._temporal_alpha = temporal_alpha
        self._grab_intensity = 0.0
        self._finger_dirs_3d = np.zeros((5, 3), dtype=np.float64)
        self._prev_opacities = np.ones(21, dtype=np.float32)

    def update_mesh(self, verts_2d, verts_3d, faces):
        """Call when mesh geometry changes."""
        self.surface_projector.update_mesh(verts_2d, verts_3d, faces)

    def project_surface(
        self,
        landmarks_px: np.ndarray,
        landmarks_3d: np.ndarray,
        touching_mask: np.ndarray,
    ) -> np.ndarray:
        """
        Step 1: Adjust landmark positions for finger bending around the surface.

        Returns adjusted (21, 2) pixel positions.
        """
        return self.surface_projector.project(landmarks_px, landmarks_3d, touching_mask)

    def compute_finger_directions(self, landmarks_3d: np.ndarray):
        """
        Compute 3D finger direction vectors in MediaPipe normalized space.
        """
        for fi in range(5):
            mcp = landmarks_3d[FINGER_MCPS[fi]]
            tip = landmarks_3d[FINGER_TIPS[fi]]
            vec = tip - mcp
            norm = np.linalg.norm(vec)
            if norm > 1e-6:
                self._finger_dirs_3d[fi] = vec / norm
            else:
                self._finger_dirs_3d[fi] = np.array([0.0, 0.0, 1.0])

    def calibrate_depth_on_touch(
        self,
        landmarks_px: np.ndarray,
        landmarks_z_rel: np.ndarray,
        wrist_z_rel: float,
        wrist_cam_z: float,
        touching_mask: np.ndarray,
        frame_w: float,
        frame_h: float,
    ):
        """
        Step 1b: Calibrate per-finger depth estimation when fingertips touch.

        Uses raycasting through GhostHandProcessor to get the true surface
        depth at the fingertip, then solves for that finger's z_scale.

        Call THIS AFTER ghost_proc.compute() so wrist_cam_z is available
        from ghost_proc._prev_state['wrist_cam_z'].
        """
        for fi, tip_idx in enumerate(FINGER_TIPS):
            if not touching_mask[tip_idx]:
                continue

            # Raycast at the fingertip pixel to get true surface depth
            px = float(np.clip(landmarks_px[tip_idx, 0], 0, frame_w - 1))
            py = float(np.clip(landmarks_px[tip_idx, 1], 0, frame_h - 1))

            origin, direction = self.ghost_proc._ray(px, py)
            hit, _, mesh_cam_z = self.ghost_proc._intersect(origin, direction)
            if not hit:
                continue

            tip_z_rel = landmarks_z_rel[tip_idx]
            self.depth_estimator.calibrate_on_touch(
                fi, mesh_cam_z, wrist_cam_z, tip_z_rel, wrist_z_rel
            )

    def articulate_opacities(
        self,
        opacities: np.ndarray,       # (21,) from GhostHandProcessor.compute()
        landmarks_3d: np.ndarray,    # (21, 3) MediaPipe normalized
        touching_mask: np.ndarray,   # (21,) bool
    ) -> np.ndarray:
        """
        Step 2: Modify opacities based on per-finger articulation.

        - Reduces opacity for fingers that are curled behind the mesh
        - Applies per-finger bias (ring/pinky more ghosted)
        - Smooths the transition during grab
        """
        self.compute_finger_directions(landmarks_3d)
        curls, grabs, biases = self.articulator.compute(
            landmarks_3d, self._finger_dirs_3d
        )

        # Compute grab intensity from number of touching landmarks
        num_touching = int(np.sum(touching_mask))
        # Ramp from 2 touching fingers → grab starts, 5+ → full grab
        target_grab = np.clip((num_touching - 2) / 3.0, 0.0, 1.0)
        self._grab_intensity = (
            self._temporal_alpha * self._grab_intensity
            + (1.0 - self._temporal_alpha) * target_grab
        )

        # Apply per-landmark adjustments
        adjusted = opacities.copy()
        for li in range(21):
            fi = self._finger_of_landmark(li)

            # Per-finger opacity bias (blended by grab intensity)
            bias = biases[fi]
            adjusted[li] += bias * self._grab_intensity

            # Curl penalty: more curled → more ghosted (behind mesh)
            curl_penalty = -curls[fi] * 0.2 * self._grab_intensity
            adjusted[li] += curl_penalty

            # Clamp
            adjusted[li] = np.clip(adjusted[li], 0.0, 1.0)

        # Temporal smoothing
        adjusted = (
            self._temporal_alpha * self._prev_opacities
            + (1.0 - self._temporal_alpha) * adjusted
        )
        self._prev_opacities = adjusted.copy()

        return adjusted

    def render_contacts(
        self,
        frame: np.ndarray,
        landmarks_px: np.ndarray,
        opacities: np.ndarray,
        touching_mask: np.ndarray,
    ):
        """Step 3: Draw glow/compression effects at contact points."""
        self.contact_renderer.render(
            frame, landmarks_px, opacities, touching_mask,
            self._grab_intensity
        )

    @property
    def grab_intensity(self) -> float:
        """Current grab intensity, 0.0 (open) to 1.0 (full grab)."""
        return self._grab_intensity

    @staticmethod
    def _finger_of_landmark(landmark_idx: int) -> int:
        if landmark_idx <= 4:
            return 0
        elif landmark_idx <= 8:
            return 1
        elif landmark_idx <= 12:
            return 2
        elif landmark_idx <= 16:
            return 3
        else:
            return 4
