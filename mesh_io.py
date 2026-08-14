"""
mesh_io.py — load 3D meshes into numpy with no external mesh libraries.

Supports ASCII .obj / .off / .stl / .ply (the common hobbyist export formats).
Returns (verts (N,3) float64, faces (M,3) int32) with faces triangulated.

Also provides center_and_normalize() and a simple vertex-clustering decimate()
that replaces the libigl dependency for keeping large meshes interactive.
"""

from __future__ import annotations

import os
import numpy as np


# ── Format parsers ───────────────────────────────────────────────────────────

def _triangulate(face):
    """Fan-triangulate a polygon given as a list of vertex indices."""
    return [(face[0], face[i], face[i + 1]) for i in range(1, len(face) - 1)]


def load_obj(path):
    verts, faces = [], []
    with open(path, "r") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("f "):
                # tokens may be  i  /  i/j  /  i/j/k  /  i//k  — take the vertex idx
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                # OBJ is 1-indexed; negatives are relative-to-end
                idx = [(i - 1) if i > 0 else (len(verts) + i) for i in idx]
                faces.extend(_triangulate(idx))
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32)


def load_off(path):
    with open(path, "r") as fh:
        tokens = []
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tokens.append(line)
    # first token line is "OFF" (possibly with counts appended)
    first = tokens[0]
    if first.upper().startswith("OFF") and len(first) > 3:
        counts = first[3:].split()
        body = tokens[1:]
    else:
        counts = tokens[1].split()
        body = tokens[2:]
    nv, nf = int(counts[0]), int(counts[1])

    verts = np.array([[float(x) for x in body[i].split()[:3]] for i in range(nv)],
                     dtype=np.float64)
    faces = []
    for i in range(nv, nv + nf):
        vals = [int(float(x)) for x in body[i].split()]
        faces.extend(_triangulate(vals[1:1 + vals[0]]))
    return verts, np.array(faces, dtype=np.int32)


def load_stl_ascii(path):
    verts, faces = [], []
    cur = []
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("vertex"):
                parts = line.split()
                cur.append((float(parts[1]), float(parts[2]), float(parts[3])))
                if len(cur) == 3:
                    base = len(verts)
                    verts.extend(cur)
                    faces.append((base, base + 1, base + 2))
                    cur = []
    return np.array(verts, dtype=np.float64), np.array(faces, dtype=np.int32)


def load_ply_ascii(path):
    with open(path, "r") as fh:
        lines = fh.read().splitlines()
    nv = nf = 0
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln.startswith("element vertex"):
            nv = int(ln.split()[2])
        elif ln.startswith("element face"):
            nf = int(ln.split()[2])
        elif ln == "end_header":
            i += 1
            break
        i += 1
    verts = np.array([[float(x) for x in lines[i + j].split()[:3]] for j in range(nv)],
                     dtype=np.float64)
    faces = []
    for j in range(nf):
        vals = [int(x) for x in lines[i + nv + j].split()]
        faces.extend(_triangulate(vals[1:1 + vals[0]]))
    return verts, np.array(faces, dtype=np.int32)


_LOADERS = {
    ".obj": load_obj,
    ".off": load_off,
    ".stl": load_stl_ascii,
    ".ply": load_ply_ascii,
}


def load(path):
    """Load a mesh by extension. Returns (verts (N,3), faces (M,3))."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in _LOADERS:
        raise ValueError(f"Unsupported mesh format: {ext} (have {list(_LOADERS)})")
    verts, faces = _LOADERS[ext](path)
    if len(verts) == 0 or len(faces) == 0:
        raise ValueError(f"Mesh {path} parsed to {len(verts)} verts / {len(faces)} faces")
    return verts, faces


# ── Normalization & decimation ───────────────────────────────────────────────

def center_and_normalize(verts, target_size=1.0):
    """Center on bbox midpoint and scale so the largest extent == target_size."""
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    center = (lo + hi) / 2.0
    out = verts - center
    extent = float(np.max(hi - lo))
    if extent > 1e-9:
        out *= (target_size / extent)
    return out


def feature_edges(verts, faces, angle_deg=18.0):
    """
    Find the "real" CAD edges to outline: boundary edges (one adjacent face) and
    crease edges where the two adjacent faces' normals differ by more than
    `angle_deg`. Coplanar triangulation edges are skipped, so a cube shows 12
    clean edges and a smooth sphere shows almost none — the FreeCAD look.

    Returns (edges (E,2) vertex indices, edge_faces (E,2) adjacent face indices;
    second entry is -1 for boundary edges).
    """
    fv = faces
    v0, v1, v2 = verts[fv[:, 0]], verts[fv[:, 1]], verts[fv[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    nl = np.linalg.norm(n, axis=1)
    nl[nl < 1e-12] = 1e-12
    n /= nl[:, None]

    edict = {}
    for fi in range(len(fv)):
        a, b, c = int(fv[fi, 0]), int(fv[fi, 1]), int(fv[fi, 2])
        for u, w in ((a, b), (b, c), (c, a)):
            edict.setdefault((u, w) if u < w else (w, u), []).append(fi)

    cos_t = np.cos(np.radians(angle_deg))
    edges, efaces = [], []
    for (a, b), fl in edict.items():
        if len(fl) == 1:
            edges.append((a, b)); efaces.append((fl[0], -1))
        else:
            if abs(float(np.dot(n[fl[0]], n[fl[1]]))) < cos_t:
                edges.append((a, b)); efaces.append((fl[0], fl[1]))
    return (np.array(edges, dtype=np.int32).reshape(-1, 2),
            np.array(efaces, dtype=np.int32).reshape(-1, 2))


def decimate(verts, faces, target_faces=3000):
    """
    Simple vertex-clustering decimation. Snaps vertices onto a grid whose
    resolution is chosen to roughly hit `target_faces`, merges coincident
    vertices, then drops degenerate/duplicate triangles. Lower quality than a
    quadric collapse but plenty for real-time display, and dependency-free.
    """
    if len(faces) <= target_faces:
        return verts, faces

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    diag = hi - lo
    diag[diag < 1e-9] = 1e-9

    # Grid resolution: scale until the cluster count is in range. Start from a
    # cube-root estimate of how many cells we need and shrink the mesh from there.
    ratio = (target_faces / len(faces)) ** 0.5
    res = max(4, int(round((len(verts) ** (1.0 / 3.0)) * ratio * 2)))

    cell = diag / res
    keys = np.floor((verts - lo) / cell).astype(np.int64)
    # unique cell -> representative (mean position of members)
    _, inverse, _ = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    n_clusters = inverse.max() + 1

    new_verts = np.zeros((n_clusters, 3), dtype=np.float64)
    counts = np.zeros(n_clusters, dtype=np.int64)
    np.add.at(new_verts, inverse, verts)
    np.add.at(counts, inverse, 1)
    new_verts /= counts[:, None]

    remapped = inverse[faces]
    # drop faces that collapsed to a line/point
    good = (
        (remapped[:, 0] != remapped[:, 1])
        & (remapped[:, 1] != remapped[:, 2])
        & (remapped[:, 0] != remapped[:, 2])
    )
    new_faces = remapped[good]

    # dedupe identical triangles (ignoring winding) to trim further
    sorted_tris = np.sort(new_faces, axis=1)
    _, uniq_idx = np.unique(sorted_tris, axis=0, return_index=True)
    new_faces = new_faces[np.sort(uniq_idx)]

    return new_verts, new_faces.astype(np.int32)
