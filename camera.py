"""
VisualCAD v1 — hand-tracked 3D CAD with a real (exact) geometry kernel.

The object is a live editable SOLID built from a CSG stack of exact primitives
(kernel.py, SDF + surface nets). You build it up and manipulate it with your hands:
    * curl a hand near the object to grab it; one hand rotates + moves it,
    * two hands scale it,
    * keys add/combine exact primitives:  b/s/c add box/sphere/cylinder,
      x toggles cut (subtract) mode, z undo, r reset.

Dimensions are exact (shown in the readout); only the display tessellation is
approximate. The webcam is input only — you never see yourself.

Usage:
    python camera.py                 # start with an editable box
    python camera.py model.obj|stl|off|ply   # load a static mesh instead
"""

from __future__ import annotations

import os
import sys
import numpy as np
import cv2
import mediapipe as mp

import geom
import mesh_io
import renderer
import hand_mesh
import interaction
import effects
import kernel


FRAME_W, FRAME_H = 1280, 720
HAND_MODEL = "thing/hand_landmarker.task"
SMOOTH_FRAMES = 5       # temporal landmark averaging window (higher = less jitter)
MODEL_RES = 44          # surface-nets resolution (mesh detail; remesh is cached)
PRIM_DIMS = {"box": [0.5, 0.5, 0.5], "sphere": [0.34], "cylinder": [0.3, 0.75]}


# ── app assembly ─────────────────────────────────────────────────────────────

def build_app(model_path=None):
    model = None
    if model_path and os.path.exists(model_path):                 # static loaded mesh
        verts, faces = mesh_io.load(model_path)
        verts = mesh_io.center_and_normalize(verts, target_size=1.0)
        verts, faces = mesh_io.decimate(verts, faces, target_faces=1200)
    else:                                                         # editable kernel solid
        model = kernel.Model()
        model.add(kernel.Primitive("box", [0.7, 0.7, 0.7]))
        verts, faces = kernel.surface_nets(model, MODEL_RES)

    groups = renderer.smoothing_groups(verts, faces)
    cam = geom.compute_camera(FRAME_W, FRAME_H,
                              np.array([[-0.7, -0.7, -0.7], [0.7, 0.7, 0.7]]), fill=0.6)
    scene = renderer.Scene(cam)
    inter = interaction.Interaction(verts, faces, cam)
    fx = effects.Effects()

    base_options = mp.tasks.BaseOptions(model_asset_path=HAND_MODEL)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options, num_hands=2)
    detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    return {
        "model": model, "verts": verts, "faces": faces, "groups": groups,
        "cam": cam, "scene": scene, "inter": inter, "fx": fx, "detector": detector,
        "buf_px": {}, "buf_world": {}, "alpha_sm": {}, "hover_sm": {},
        "cut_mode": False, "status_msg": "box",
    }


def remesh(app):
    """Re-tessellate the kernel solid and refresh dependent state (cached render)."""
    if app["model"] is None:
        return
    v, f = kernel.surface_nets(app["model"], MODEL_RES)
    if len(v) == 0:
        return
    app["verts"], app["faces"] = v, f
    app["groups"] = renderer.smoothing_groups(v, f)
    app["inter"].set_base(v, f)
    app["scene"]._obj_cache = None
    app["scene"]._last_verts = None


def add_primitive(app, kind):
    """Add an exact primitive to the CSG solid (union, or cut if cut_mode)."""
    if app["model"] is None:
        return
    op = "subtract" if app["cut_mode"] else "union"
    dims = list(PRIM_DIMS[kind])
    # cutters punch all the way through
    if op == "subtract" and kind == "cylinder":
        dims[1] = 2.0
    app["model"].add(kernel.Primitive(kind, dims, op=op))
    remesh(app)
    d = " x ".join(f"{x:.2f}" for x in dims)
    app["status_msg"] = f"{'cut ' if op == 'subtract' else ''}{kind}  {d}"


def undo(app):
    if app["model"] is not None and len(app["model"].prims) > 1:
        app["model"].prims.pop()
        remesh(app)
        app["status_msg"] = "undo"


def reset(app):
    if app["model"] is not None:
        app["model"] = kernel.Model()
        app["model"].add(kernel.Primitive("box", [0.7, 0.7, 0.7]))
        remesh(app)
        app["status_msg"] = "reset"


# ── per-frame pipeline (camera-independent for testability) ──────────────────

def detect_hands(app, frame_bgr):
    """Run MediaPipe + temporal averaging. Returns {handed: {image_px, world_lm}}."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = app["detector"].detect(mp_image)

    hands = {}
    seen = set()
    if res.hand_landmarks:
        for lms, wlms, handed in zip(res.hand_landmarks,
                                     res.hand_world_landmarks, res.handedness):
            name = handed[0].display_name  # stable per physical hand
            if name in seen:               # both hands classified the same — disambiguate
                name = name + "#2"
            seen.add(name)
            px = np.array([[lm.x * FRAME_W, lm.y * FRAME_H] for lm in lms],
                          dtype=np.float64)
            world = np.array([[w.x, w.y, w.z] for w in wlms], dtype=np.float64)

            # temporal averaging (3-frame) to cut jitter
            bpx = app["buf_px"].setdefault(name, [])
            bw = app["buf_world"].setdefault(name, [])
            bpx.append(px); bw.append(world)
            if len(bpx) > SMOOTH_FRAMES:
                bpx.pop(0); bw.pop(0)
            hands[name] = {
                "image_px": np.mean(bpx, axis=0),
                "world_lm": np.mean(bw, axis=0),
            }

    # drop buffers for hands no longer visible
    for name in list(app["buf_px"]):
        if name not in seen:
            app["buf_px"].pop(name, None)
            app["buf_world"].pop(name, None)
    return hands


def step(app, hands):
    """Advance interaction + render the scene + overlays. Returns BGR canvas."""
    cam, scene, inter, fx = app["cam"], app["scene"], app["inter"], app["fx"]

    status = inter.update(hands)
    for ev in inter.events:
        fx.trigger(ev)
    fx.step()

    obj_world = inter.world_verts()
    obj_geo = renderer.Geo(obj_world, app["faces"], renderer.OBJECT_COLOR, 1.0,
                           shading="lambert", groups=app["groups"])
    obj_center = inter.object_center()
    obj_r = inter.object_scene_radius()
    obj_c_px = cam.project(obj_center[None, :])[0]
    obj_r_px = obj_r * cam.f / (obj_center[2] + cam.dist)

    alpha_sm = app["alpha_sm"]
    hover_sm = app["hover_sm"]
    z_front = float(obj_world[:, 2].min())     # object's nearest-to-camera depth
    hand_geos, overlay_info = [], []
    for name, data in hands.items():
        image_px, world_lm = data["image_px"], data["world_lm"]
        grabbing = status.get(name, {}).get("grabbing", False)

        # Depth: hover clearly in FRONT of the object's near surface (fully visible);
        # on grab move the hand centroid TO the near surface so the hand straddles it
        # -> parts in front are drawn, parts that dip behind the surface are hidden,
        # which reads as wrapping/grabbing (and never passes visibly through).
        target_margin = 0.0 if grabbing else 0.45 * obj_r
        margin = 0.8 * hover_sm.get(name, target_margin) + 0.2 * target_margin
        hover_sm[name] = margin
        z = z_front - margin

        # Size: match the REAL hand's on-screen apparent size at depth z, so the
        # hand is proportional to the actual hand and INDEPENDENT of object size.
        img_bone = float(np.linalg.norm(image_px[9] - image_px[0]))
        world_bone = float(np.linalg.norm(world_lm[9] - world_lm[0]))
        scene_bone = img_bone * (z + cam.dist) / cam.f
        scale_w2s = scene_bone / max(world_bone, 1e-9)

        try:
            pts = hand_mesh.pose_landmarks(image_px, world_lm, cam, z, scale_w2s)
            hv, hf, halbedo = hand_mesh.build_hand_mesh(pts)
        except Exception:
            continue

        # hover fade by SCREEN proximity (depth-independent so reaching in won't fade)
        hand_c_px = cam.project(pts.mean(axis=0)[None, :])[0]
        ratio = np.linalg.norm(hand_c_px - obj_c_px) / max(obj_r_px, 1.0)
        a_target = 0.92 * float(np.clip((3.4 - ratio) / (3.4 - 1.5), 0.0, 1.0))
        if grabbing:
            a_target = max(a_target, 0.95)
        a = 0.6 * alpha_sm.get(name, 0.0) + 0.4 * a_target   # smooth fade
        alpha_sm[name] = a
        if a <= 0.02:
            continue
        hand_geos.append(renderer.Geo(hv, hf, halbedo, a, shading="skin"))
        overlay_info.append({"handed": name, "pts": pts,
                             "grabbing": grabbing, "alpha": a})

    # forget smoothing state for hands no longer present
    for name in list(alpha_sm):
        if name not in hands:
            alpha_sm[name] *= 0.5
            if alpha_sm[name] < 0.02:
                alpha_sm.pop(name, None)
                hover_sm.pop(name, None)

    canvas = scene.render(obj_geo, hand_geos)
    fx.draw(canvas, overlay_info, cam, obj_world, obj_r)
    renderer.draw_gnomon(canvas, inter.R)
    _hud(canvas, app)
    return canvas


def _hud(canvas, app):
    cut = "  [CUT MODE]" if app.get("cut_mode") else ""
    line1 = "grab+rotate/move: one hand   scale: two hands   add: b box  s sphere  c cyl"
    line2 = f"x cut{cut}   z undo   r reset   q quit      built: {app.get('status_msg','')}"
    for i, txt in enumerate((line1, line2)):
        y = FRAME_H - 44 + i * 22
        cv2.putText(canvas, txt, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (20, 20, 22), 2, cv2.LINE_AA)
        col = (120, 160, 240) if (i == 1 and app.get("cut_mode")) else (150, 152, 156)
        cv2.putText(canvas, txt, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)


def handle_key(app, key):
    """Keyboard create/combine controls. Returns False to quit."""
    k = chr(key & 0xFF).lower() if key != -1 else ""
    if k == "q":
        return False
    if k in ("b", "s", "c"):
        add_primitive(app, {"b": "box", "s": "sphere", "c": "cylinder"}[k])
    elif k == "x":
        app["cut_mode"] = not app["cut_mode"]
    elif k == "z":
        undo(app)
    elif k == "r":
        reset(app)
    return True


# ── main loop ────────────────────────────────────────────────────────────────

def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else None
    app = build_app(model_path)
    print(f"VisualCAD v1 ready: {len(app['verts'])} verts, {len(app['faces'])} faces")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cv2.namedWindow("VisualCAD", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("VisualCAD", FRAME_W, FRAME_H)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        hands = detect_hands(app, frame)
        canvas = step(app, hands)
        cv2.imshow("VisualCAD", canvas)
        if not handle_key(app, cv2.waitKey(1)):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
