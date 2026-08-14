"""
hand_mesh.py — build a real 3D hand mesh from MediaPipe landmarks and place it
into the scene so it can be rendered in the SAME depth-sorted pass as the object.

Design:
  * SHAPE / ROTATION come from MediaPipe `hand_world_landmarks` (metric, centered,
    well-formed 3D) — this is what makes the rendered hand rotate like a real hand.
  * SCREEN POSITION + SIZE come from `hand_landmarks` (image-normalized) so the
    rendered hand overlays the user's real hand at the right place and scale.
  * DEPTH is anchored to the object's depth when hovering near it, so grabbing
    interleaves correctly in the unified painter's sort.

The hand is built as tapered hexagonal tubes through each finger's joint chain
plus a thin palm slab — ~260 triangles, cheap to render.
"""

from __future__ import annotations

import numpy as np

import geom


# MediaPipe finger joint chains (indices into the 21 landmarks)
FINGER_CHAINS = [
    [1, 2, 3, 4],         # thumb  (cmc, mcp, ip, tip)
    [5, 6, 7, 8],         # index
    [9, 10, 11, 12],      # middle
    [13, 14, 15, 16],     # ring
    [17, 18, 19, 20],     # pinky
]
PALM_OUTLINE = [0, 1, 5, 9, 13, 17]   # loop around the palm boundary

# Per-finger radius as a fraction of L (wrist→middle-MCP distance):
# (base_fraction, tip_fraction). Thumb is chunkier, pinky thinner.
FINGER_RADII = [
    (0.150, 0.095),   # thumb
    (0.115, 0.060),   # index
    (0.120, 0.062),   # middle
    (0.110, 0.058),   # ring
    (0.095, 0.050),   # pinky
]
PALM_THICKNESS_FRAC = 0.44
RING_SIDES = 8
KNUCKLE_BULGE = 1.16       # radius multiplier at interior finger joints
NAIL_SIDE = 1.0            # which side of the palm normal nails sit on (flip if wrong)

SKIN_ALBEDO = np.array([150.0, 178.0, 212.0])   # BGR natural skin (RGB 212,178,150)
NAIL_ALBEDO = np.array([200.0, 210.0, 228.0])   # BGR pale nail


# ── tube + palm primitives ───────────────────────────────────────────────────

def _perp(axis, ref):
    """A unit vector perpendicular to `axis`, derived from `ref` (minimizes twist)."""
    u = ref - np.dot(ref, axis) * axis
    n = np.linalg.norm(u)
    if n < 1e-6:
        # ref nearly parallel to axis — pick any perpendicular
        alt = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = alt - np.dot(alt, axis) * axis
        n = np.linalg.norm(u)
    return u / n


def _ring(center, axis, ref, radius, k):
    u = _perp(axis, ref)
    v = np.cross(axis, u)
    angs = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False)
    return center[None, :] + radius * (np.cos(angs)[:, None] * u[None, :]
                                       + np.sin(angs)[:, None] * v[None, :])


def _build_tube(joints, radii, ref, k=RING_SIDES):
    """Tube through a polyline `joints` (J,3) with per-joint `radii`. Returns verts,faces.
    Interior joints are bulged slightly to suggest knuckles."""
    J = len(joints)
    radii = np.asarray(radii, dtype=np.float64).copy()
    if J > 2:
        radii[1:-1] *= KNUCKLE_BULGE
    rings = []
    for j in range(J):
        if j == 0:
            axis = joints[1] - joints[0]
        elif j == J - 1:
            axis = joints[-1] - joints[-2]
        else:
            axis = joints[j + 1] - joints[j - 1]
        n = np.linalg.norm(axis)
        axis = axis / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])
        rings.append(_ring(joints[j], axis, ref, radii[j], k))

    verts = np.concatenate(rings, axis=0)            # (J*k, 3)
    faces = []
    for j in range(J - 1):
        a = j * k
        b = (j + 1) * k
        for i in range(k):
            i2 = (i + 1) % k
            faces.append([a + i, a + i2, b + i2])
            faces.append([a + i, b + i2, b + i])

    # end caps (tip + base) so the tube reads as solid under translucency
    base_c = len(verts)
    verts = np.vstack([verts, joints[0][None, :]])
    for i in range(k):
        faces.append([base_c, (i + 1) % k, i])
    tip_c = len(verts)
    verts = np.vstack([verts, joints[-1][None, :]])
    off = (J - 1) * k
    for i in range(k):
        faces.append([tip_c, off + i, off + (i + 1) % k])

    return verts, np.array(faces, dtype=np.int32)


def _build_palm(pts3d, normal, thickness):
    outline = pts3d[PALM_OUTLINE].astype(np.float64)   # (P,3)
    # expand outward from the palm centre so finger roots sit within the palm
    pc = outline.mean(axis=0)
    outline = pc + (outline - pc) * 1.14
    P = len(outline)
    top = outline + normal * (thickness * 0.5)
    bot = outline - normal * (thickness * 0.5)
    verts = np.vstack([top, bot])                    # top 0..P-1, bottom P..2P-1
    faces = []
    # top & bottom fans (from vertex 0 of each layer)
    for i in range(1, P - 1):
        faces.append([0, i, i + 1])                  # top
        faces.append([P, P + i + 1, P + i])          # bottom (reversed winding)
    # side quads around the loop
    for i in range(P):
        i2 = (i + 1) % P
        faces.append([i, i2, P + i2])
        faces.append([i, P + i2, P + i])
    return verts, np.array(faces, dtype=np.int32)


def _build_nail(tip, dip, normal, r):
    """A small domed oval fan on the dorsal side near the fingertip. Returns verts,faces."""
    axis = tip - dip
    al = np.linalg.norm(axis)
    axis = axis / al if al > 1e-6 else np.array([0.0, 1.0, 0.0])
    side = np.cross(normal, axis)
    sl = np.linalg.norm(side)
    side = side / sl if sl > 1e-6 else np.array([1.0, 0.0, 0.0])
    nrm = normal * NAIL_SIDE

    center_on = dip + 0.72 * (tip - dip)
    surf = center_on + nrm * (r * 0.92)
    length, width = r * 1.15, r * 0.78

    k = 8
    angs = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False)
    ring = (surf[None, :]
            + (length * np.cos(angs))[:, None] * axis[None, :]
            + (width * np.sin(angs))[:, None] * side[None, :])
    dome = surf + nrm * (r * 0.18)                    # slight bulge at center
    verts = np.vstack([dome[None, :], ring])          # 0=center, 1..k=ring
    faces = [[0, (i % k) + 1, ((i + 1) % k) + 1] for i in range(k)]
    return verts, np.array(faces, dtype=np.int32)


# ── full hand assembly ───────────────────────────────────────────────────────

def build_hand_mesh(pts3d):
    """
    Build the hand mesh from 21 scene-space landmark positions `pts3d` (21,3).
    Returns (verts (N,3), faces (M,3), albedo (N,3) per-vertex BGR).
    """
    L = float(np.linalg.norm(pts3d[9] - pts3d[0]))   # palm length reference
    if L < 1e-6:
        L = 1e-3
    normal = geom.palm_plane_rotation(pts3d)[:, 2]   # palm plane normal

    all_v, all_f, all_a = [], [], []
    offset = 0

    def add(v, f, albedo):
        nonlocal offset
        all_v.append(v)
        all_f.append(f + offset)
        all_a.append(np.broadcast_to(albedo, (len(v), 3)).copy())
        offset += len(v)

    wrist = pts3d[0]
    for chain, (rb, rt) in zip(FINGER_CHAINS, FINGER_RADII):
        mcp = pts3d[chain[0]]
        # Root each finger a bit INTO the palm so the tube base overlaps the palm
        # volume — this is what keeps fingers from looking detached.
        root = mcp + (wrist - mcp) * 0.32
        joints = np.vstack([root[None, :], pts3d[chain]])           # [root, mcp..tip]
        radii = np.concatenate([[rb * 1.25],
                                np.linspace(rb, rt, len(chain))]) * L
        v, f = _build_tube(joints, radii, normal)
        add(v, f, SKIN_ALBEDO)
        nv, nf = _build_nail(pts3d[chain[-1]], pts3d[chain[-2]], normal, rt * L)
        add(nv, nf, NAIL_ALBEDO)

    v, f = _build_palm(pts3d, normal, PALM_THICKNESS_FRAC * L)
    add(v, f, SKIN_ALBEDO)

    return (np.concatenate(all_v, axis=0),
            np.concatenate(all_f, axis=0),
            np.concatenate(all_a, axis=0))


# ── posing: MediaPipe space -> scene space ───────────────────────────────────

def pose_landmarks(image_px, world_lm, cam, scene_depth, scale_w2s,
                   flips=(1.0, -1.0, -1.0)):
    """
    Map MediaPipe landmarks into scene space.

    image_px:    (21,2) image-landmark pixel positions (already flipped/averaged).
    world_lm:    (21,3) metric world landmarks (shape + rotation).
    cam:         geom.Camera
    scene_depth: world z to place the hand centroid at (controls how deep into the
                 scene the hand sits — see depth_from_proxy()).
    scale_w2s:   world -> scene size factor (CONSTANT per object, independent of
                 the real hand's distance) so the on-screen size changes ONLY via
                 perspective at scene_depth, not by apparent-size matching.
    flips:       per-axis sign converting MediaPipe world axes -> scene axes
                 (x right, y up, z into screen). (1,-1,-1) is a proper 180-degree
                 rotation about X: y-down -> y-up and palm faces into the screen,
                 chirality preserved.

    Returns scene-space (21,3) landmark positions. The hand keeps a fixed physical
    size in the scene and only its DEPTH tracks the real hand's distance, so moving
    the real hand toward the camera pushes the virtual hand deeper (smaller), and
    pulling back brings it toward the viewer (larger) — the "reach into the screen"
    model.
    """
    flips = np.asarray(flips, dtype=np.float64)
    wl = (world_lm - world_lm.mean(axis=0)) * flips      # centered, axis-corrected
    img_centroid = image_px.mean(axis=0)
    center = cam.back_project(img_centroid[0], img_centroid[1], scene_depth)
    return center[None, :] + scale_w2s * wl


def depth_from_proxy(image_px, world_lm, obj_center_z, obj_radius, ref,
                     gain=3.0, max_rel=1.4):
    """
    Map the real hand's distance-from-camera to a SCENE depth.

    The real distance is inferred from apparent size: world_bone is metric
    (constant), img_bone shrinks with distance, so proxy = world_bone / img_bone
    grows as the hand moves away. We want:
        real hand CLOSER (proxy small) -> DEEPER in scene  -> smaller on screen
        real hand FARTHER (proxy large) -> NEARER the viewer -> larger on screen
    `ref` is a slowly-adapting neutral proxy (so the object depth is the rest
    position). Returns scene_depth. Caller maintains/updates `ref`.
    """
    img_bone = max(float(np.linalg.norm(image_px[9] - image_px[0])), 1e-6)
    world_bone = max(float(np.linalg.norm(world_lm[9] - world_lm[0])), 1e-9)
    proxy = world_bone / img_bone
    rel = np.clip((ref - proxy) / max(ref, 1e-9), -max_rel, max_rel)
    return obj_center_z + gain * obj_radius * rel, proxy


def hand_world_span(world_lm):
    """Max metric extent of the world-landmark hand (for constant-size scaling)."""
    lo, hi = world_lm.min(axis=0), world_lm.max(axis=0)
    return float(np.max(hi - lo))


def hover_alpha(pts3d, obj_center, obj_radius, near=1.3, far=3.2, peak=0.9):
    """
    Fade the hand in as it approaches the object. Returns alpha in [0, peak].
    `near`/`far` are multiples of obj_radius (centroid distance).
    """
    d = float(np.linalg.norm(pts3d.mean(axis=0) - obj_center))
    nr, fr = near * obj_radius, far * obj_radius
    if d <= nr:
        return peak
    if d >= fr:
        return 0.0
    t = (d - nr) / (fr - nr)
    return peak * (1.0 - t)
