"""
pipeline.py – Processing helpers for FractureVision.

Every public function used by main.py is defined here.
Logic is ported verbatim from the legacy monolithic script
(deployable_3 (1).py) with minimal changes for modularity.
"""

import os
import re
import json
import math
import copy
import tempfile
from typing import Dict, List, Tuple, Optional, Any

import cv2
import numpy as np
import open3d as o3d
import trimesh
import faiss
import requests

# ────────────────────────────────────────────────────────────────
#  CONSTANTS
# ────────────────────────────────────────────────────────────────
PATCH_SCALE = 0.5  # smaller = tighter fracture image patch


# ════════════════════════════════════════════════════════════════
#  1. MESH I/O & PRE-PROCESSING
# ════════════════════════════════════════════════════════════════

def load_and_preprocess_mesh(path: str) -> o3d.geometry.TriangleMesh:
    """Load a GLB/PLY mesh, clean it, normalise scale & orientation."""
    mesh = o3d.io.read_triangle_mesh(path)
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()

    mesh.scale(
        1 / np.max(mesh.get_max_bound() - mesh.get_min_bound()),
        center=mesh.get_center(),
    )
    mesh.translate(-mesh.get_center())
    mesh.compute_vertex_normals()

    R2 = mesh.get_rotation_matrix_from_axis_angle([0, -np.pi / 2, 0])
    mesh.rotate(R2, center=(0, 0, 0))
    return mesh


def split_mesh(
    mesh: o3d.geometry.TriangleMesh,
) -> Tuple[o3d.geometry.TriangleMesh, o3d.geometry.TriangleMesh]:
    """Split the forearm mesh into ulna and radius using a tilted plane."""
    bbox = mesh.get_axis_aligned_bounding_box()
    min_bound = bbox.get_min_bound()
    max_bound = bbox.get_max_bound()
    size = max_bound - min_bound

    plane_height, plane_depth = size[1], size[2]
    plane_thickness = 0.001

    vertical_plane = o3d.geometry.TriangleMesh.create_box(
        width=plane_thickness, height=plane_height, depth=plane_depth
    )
    vertical_plane.translate(
        (-plane_thickness / 2, -plane_height / 2, -plane_depth / 2)
    )

    center_x = (min_bound[0] + max_bound[0]) / 2
    vertical_plane.translate((center_x, 0, 0))

    angle_from_x = 94.11222884471846
    tilt_angle = angle_from_x - 90
    angle_rad = np.deg2rad(-tilt_angle)

    R = vertical_plane.get_rotation_matrix_from_axis_angle([0, 0, angle_rad])
    vertical_plane.rotate(R, center=vertical_plane.get_center())
    vertical_plane.translate((-0.015, 0, 0))

    plane_normal = R @ np.array([1.0, 0.0, 0.0])
    plane_normal /= np.linalg.norm(plane_normal)
    plane_center = vertical_plane.get_center()

    points = np.asarray(mesh.vertices)
    signed_dists = np.dot(points - plane_center, plane_normal)
    mask_above = signed_dists > 0
    mask_below = signed_dists <= 0

    mesh_ulna = mesh.select_by_index(np.where(mask_above)[0].tolist())
    mesh_radius = mesh.select_by_index(np.where(mask_below)[0].tolist())

    mesh_ulna.paint_uniform_color([0.2, 0.8, 1.0])
    mesh_radius.paint_uniform_color([1.0, 0.4, 0.4])
    return mesh_ulna, mesh_radius


# ════════════════════════════════════════════════════════════════
#  2. YOLO FRACTURE DETECTION
# ════════════════════════════════════════════════════════════════

def get_fractures_with_crops(working_img, model):
    """Run YOLO on *working_img* and return break dict + crops."""
    results = model(working_img)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    h, w = working_img.shape[:2]
    cx = w // 2

    Xray_breaks: Dict[str, Dict] = {}
    ulna_crop = None
    radius_crop = None

    if len(boxes) == 0:
        print("❌ No fractures detected.")
        return Xray_breaks, ulna_crop, radius_crop

    for box in boxes:
        x1, y1, x2, y2 = map(int, box)

        fracture_w = x2 - x1
        fracture_h = y2 - y1
        fracture_size = (fracture_w, fracture_h)

        x_center = (x1 + x2) / 2
        y_center = (y1 + y2) / 2

        centered_pt = (int(x_center - cx), int((h // 2) - y_center))

        pad = 15
        x1p = max(0, x1 - pad)
        y1p = max(0, y1 - pad)
        x2p = min(w, x2 + pad)
        y2p = min(h, y2 + pad)
        crop = working_img[y1p:y2p, x1p:x2p]

        if x_center < cx:
            if "radius break" not in Xray_breaks:
                Xray_breaks["radius break"] = {
                    "center": centered_pt,
                    "size": fracture_size,
                }
                radius_crop = crop
                print("→ radius fracture")
        else:
            if "ulna break" not in Xray_breaks:
                Xray_breaks["ulna break"] = {
                    "center": centered_pt,
                    "size": fracture_size,
                }
                ulna_crop = crop
                print("→ ulna fracture")

    return Xray_breaks, ulna_crop, radius_crop


# ════════════════════════════════════════════════════════════════
#  3. GEOMETRY HELPERS
# ════════════════════════════════════════════════════════════════

def get_split_ratio(point_top, point_bottom, split_point) -> float:
    y_top, y_bottom, y_split = point_top[1], point_bottom[1], split_point[1]
    if y_top < y_bottom:
        y_top, y_bottom = y_bottom, y_top
    total = y_top - y_bottom
    if total == 0:
        return 0.5
    return 1 - (y_top - y_split) / total


def angle_from_negative_x(p1, p2, center=(0, 0)) -> float:
    """Angle (degrees) between line p1→p2 and negative X axis."""
    x1, y1 = p1[0] - center[0], p1[1] - center[1]
    x2, y2 = p2[0] - center[0], p2[1] - center[1]
    dx, dy = x2 - x1, y2 - y1
    angle_rad = math.atan2(dy, dx)
    angle_deg = math.degrees(angle_rad) % 360
    angle_from_neg_x = (angle_deg - 180) % 360

    if angle_from_neg_x <= 90:
        return -(90 - angle_from_neg_x)
    elif angle_from_neg_x <= 180:
        return angle_from_neg_x - 90
    elif angle_from_neg_x <= 270:
        return 270 - angle_from_neg_x
    return 360 - angle_from_neg_x


def get_bone_region_size_px(head_pt, tail_pt):
    x1, y1 = head_pt
    x2, y2 = tail_pt
    return abs(x2 - x1), abs(y2 - y1)


def get_patch_size_from_bone_region(head_pt, tail_pt, fracture_size_px, mesh):
    bone_w_px, bone_h_px = get_bone_region_size_px(head_pt, tail_pt)
    frac_w, frac_h = fracture_size_px
    if bone_w_px == 0 or bone_h_px == 0:
        return 0.01, 0.01

    bbox = mesh.get_axis_aligned_bounding_box()
    min_b = bbox.get_min_bound()
    max_b = bbox.get_max_bound()
    mesh_w = max_b[0] - min_b[0]
    mesh_h = max_b[1] - min_b[1]

    rx = frac_w / bone_w_px
    ry = frac_h / bone_h_px
    return mesh_w * rx, mesh_h * ry


def point_to_line_distance(pt, line_pt1, line_pt2):
    """Distance from point to line segment."""
    x0, y0 = pt
    x1, y1 = line_pt1
    x2, y2 = line_pt2
    numerator = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1)
    denominator = math.sqrt((y2 - y1) ** 2 + (x2 - x1) ** 2)
    if denominator == 0:
        return float("inf")
    return numerator / denominator


# ════════════════════════════════════════════════════════════════
#  4. MESH MANIPULATION
# ════════════════════════════════════════════════════════════════

def create_angle_mesh(mesh, angles, split_ratio):
    """
    Split mesh at *split_ratio* (along Y) and rotate the two halves
    by *angles* (degrees) around Z.
    """
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)

    min_y = vertices[:, 1].min()
    max_y = vertices[:, 1].max()
    mid_y = min_y + (max_y - min_y) * split_ratio

    top_mask = vertices[:, 1] >= mid_y
    bottom_mask = ~top_mask

    def rotate_part(mask, angle_deg, center_y):
        idx = np.where(mask)[0]
        sub_verts = np.copy(vertices[idx])
        idx_map = -np.ones(len(vertices), dtype=int)
        idx_map[idx] = np.arange(len(idx))

        tri_mask = np.all(mask[triangles], axis=1)
        sub_tris = triangles[tri_mask]
        mapped_tris = idx_map[sub_tris]

        angle_rad = np.radians(angle_deg)
        R = mesh.get_rotation_matrix_from_axis_angle([0, 0, angle_rad])
        center = [sub_verts[:, 0].mean(), center_y, sub_verts[:, 2].mean()]
        rotated = (R @ (sub_verts - center).T).T + center

        sub_mesh = o3d.geometry.TriangleMesh()
        sub_mesh.vertices = o3d.utility.Vector3dVector(rotated)
        sub_mesh.triangles = o3d.utility.Vector3iVector(mapped_tris)
        sub_mesh.compute_vertex_normals()
        return sub_mesh

    top_mesh = rotate_part(top_mask, angles[0], mid_y)
    bottom_mesh = rotate_part(bottom_mask, angles[1], mid_y)
    return top_mesh + bottom_mesh


def make_fracture_image_patch(
    mesh,
    split_ratio,
    fracture_size_px,
    head_pt,
    tail_pt,
    fracture_img,
    texture_resolution=256,
):
    """Build a textured quad sitting on the fracture site."""
    patch_w, patch_h = get_patch_size_from_bone_region(
        head_pt, tail_pt, fracture_size_px, mesh
    )
    patch_w *= PATCH_SCALE
    patch_h *= PATCH_SCALE

    bbox = mesh.get_axis_aligned_bounding_box()
    min_b = bbox.get_min_bound()
    max_b = bbox.get_max_bound()

    y = min_b[1] + split_ratio * (max_b[1] - min_b[1])
    x = (min_b[0] + max_b[0]) / 2
    z = max_b[2] + 0.002

    hw, hh = patch_w / 2, patch_h / 2

    vertices = np.array(
        [
            [x - hw, y - hh, z],
            [x + hw, y - hh, z],
            [x + hw, y + hh, z],
            [x - hw, y + hh, z],
        ],
        dtype=np.float64,
    )
    triangles_arr = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    uvs = np.array(
        [
            [0.0, 1.0], [1.0, 1.0], [1.0, 0.0],
            [0.0, 1.0], [1.0, 0.0], [0.0, 0.0],
        ],
        dtype=np.float64,
    )

    patch = o3d.geometry.TriangleMesh()
    patch.vertices = o3d.utility.Vector3dVector(vertices)
    patch.triangles = o3d.utility.Vector3iVector(triangles_arr)
    patch.triangle_uvs = o3d.utility.Vector2dVector(uvs)
    patch.triangle_material_ids = o3d.utility.IntVector([0, 0])
    patch.compute_vertex_normals()

    tex = cv2.resize(
        fracture_img,
        (texture_resolution, texture_resolution),
        interpolation=cv2.INTER_LINEAR,
    )
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(tmp.name, tex)
    tmp.close()
    patch.textures = [o3d.io.read_image(tmp.name)]
    os.unlink(tmp.name)

    return patch


def make_solid(mesh, points=20000, depth=10):
    """Convert mesh to watertight solid via Poisson reconstruction."""
    pcd = mesh.sample_points_poisson_disk(points)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30)
    )
    pcd.orient_normals_consistent_tangent_plane(100)

    solid, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=depth
    )
    densities_np = np.asarray(densities)
    mask = densities_np < densities_np.mean() * 0.5
    solid.remove_vertices_by_mask(mask)

    solid.remove_duplicated_vertices()
    solid.remove_degenerate_triangles()
    solid.remove_non_manifold_edges()
    solid.remove_unreferenced_vertices()
    solid.compute_vertex_normals()
    return solid


def remove_nonblack_points_from_mesh(mesh, patch, black_threshold=30):
    """Remove mesh vertices that sit under non-black regions of *patch* texture."""
    if not hasattr(patch, "textures") or len(patch.textures) == 0:
        return mesh

    texture = patch.textures[0]
    tex_img = np.asarray(texture)

    if len(tex_img.shape) == 3:
        nonblack_mask = np.any(tex_img > black_threshold, axis=2)
    else:
        nonblack_mask = tex_img > black_threshold

    patch_verts = np.asarray(patch.vertices)
    min_xy = patch_verts[:, :2].min(axis=0)
    max_xy = patch_verts[:, :2].max(axis=0)
    h, w = nonblack_mask.shape[:2]

    mesh_verts = np.asarray(mesh.vertices)
    mesh_tris = np.asarray(mesh.triangles)

    keep = np.ones(len(mesh_verts), dtype=bool)
    for i, point in enumerate(mesh_verts):
        x, y = point[0], point[1]
        if x < min_xy[0] or x > max_xy[0] or y < min_xy[1] or y > max_xy[1]:
            continue
        u = (
            (x - min_xy[0]) / (max_xy[0] - min_xy[0])
            if max_xy[0] > min_xy[0]
            else 0
        )
        v = (
            1.0 - (y - min_xy[1]) / (max_xy[1] - min_xy[1])
            if max_xy[1] > min_xy[1]
            else 0
        )
        u = np.clip(u, 0, 0.999)
        v = np.clip(v, 0, 0.999)
        px = int(u * w)
        py = int(v * h)
        if 0 <= px < w and 0 <= py < h and nonblack_mask[py, px]:
            keep[i] = False

    if np.all(keep):
        return mesh
    if not np.any(keep):
        return o3d.geometry.TriangleMesh()

    old_to_new = -np.ones(len(mesh_verts), dtype=int)
    old_to_new[keep] = np.arange(np.sum(keep))
    new_verts = mesh_verts[keep]
    keep_tris = np.all(keep[mesh_tris], axis=1)
    new_tris = old_to_new[mesh_tris[keep_tris]]

    new_mesh = o3d.geometry.TriangleMesh()
    new_mesh.vertices = o3d.utility.Vector3dVector(new_verts)
    new_mesh.triangles = o3d.utility.Vector3iVector(new_tris)
    if mesh.has_vertex_colors():
        colors = np.asarray(mesh.vertex_colors)
        new_mesh.vertex_colors = o3d.utility.Vector3dVector(colors[keep])
    new_mesh.compute_vertex_normals()
    return new_mesh


def visualize_removed_points(original_mesh, modified_mesh, color):
    """Return a point cloud of vertices removed between two meshes."""
    orig_verts = set(map(tuple, np.asarray(original_mesh.vertices)))
    mod_verts = set(map(tuple, np.asarray(modified_mesh.vertices)))
    removed = np.array(list(orig_verts - mod_verts))
    if len(removed) > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(removed)
        pcd.paint_uniform_color(color)
        return pcd
    return None


# ════════════════════════════════════════════════════════════════
#  5. SOFT-TISSUE COLORING
# ════════════════════════════════════════════════════════════════

def load_risk_json(json_path: str) -> Dict[str, float]:
    with open(json_path, "r") as f:
        data = json.load(f)
    structures = data.get("damaged_structures", [])
    risk_dict = {s["name"].strip().lower(): s["probability"] for s in structures}
    return risk_dict


def normalize_node_name(node_name: str) -> str:
    """Clean GLB scene node names for fuzzy matching."""
    name = re.sub(r"\.(?:r(?:\.\d+)?|\d+)$", "", node_name)
    name = re.sub(r"[()]", "", name)
    name = name.replace("_", " ").lower().strip()
    name = re.sub(r"\s+[lr]$", "", name)
    return name


def get_color_by_rank(rank: int, total: int) -> List[float]:
    if total == 1:
        return [1, 0, 0]
    if rank == 0:
        return [1, 0, 0]
    elif rank == 1:
        return [1, 0.3, 0]
    elif rank == 2:
        return [1, 0.5, 0]
    elif rank == 3:
        return [1, 0.7, 0]
    elif rank == total - 1:
        return [0.5, 0.5, 0.5]
    else:
        factor = (rank - 1) / (total - 2) if total > 2 else 0
        g = 0.5 + 0.5 * factor
        return [1, g, 0]


def match_risk_to_node(node_name_normalized, risk_dict):
    node_words = set(node_name_normalized.split())
    if node_name_normalized in risk_dict:
        return risk_dict[node_name_normalized], node_name_normalized
    for key, prob in risk_dict.items():
        escaped = re.escape(key)
        if re.search(r"\b" + escaped + r"\b", node_name_normalized):
            return prob, key
    for key, prob in risk_dict.items():
        key_words = set(key.split())
        if key_words and key_words.issubset(node_words):
            return prob, key
    return None, None


def color_soft_tissue_model(
    soft_tissue_path: str, risk_dict: Dict[str, float]
) -> List[Tuple[str, o3d.geometry.TriangleMesh]]:
    """Load a soft-tissue GLB and colour meshes by risk probability."""
    scene = trimesh.load(soft_tissue_path, force="scene")
    print(
        f"\nLoaded soft tissue model with {len(scene.graph.nodes_geometry)} meshes."
    )

    mesh_list = []
    for node_name in scene.graph.nodes_geometry:
        geom_name = scene.graph[node_name][1]
        transform = scene.graph.get(node_name)[0]
        mesh = scene.geometry[geom_name].copy()
        mesh.apply_transform(transform)

        o3_mesh = o3d.geometry.TriangleMesh()
        o3_mesh.vertices = o3d.utility.Vector3dVector(mesh.vertices)
        o3_mesh.triangles = o3d.utility.Vector3iVector(mesh.faces)
        o3_mesh.compute_vertex_normals()

        normalized = normalize_node_name(node_name)
        prob, matched_key = match_risk_to_node(normalized, risk_dict)
        print(
            f"   Node: {node_name} -> normalized: '{normalized}' "
            f"-> matched: {matched_key} (prob {prob})"
        )
        mesh_list.append((node_name, prob, o3_mesh, matched_key))

    risk_meshes = [(n, p, m, k) for n, p, m, k in mesh_list if p is not None]
    risk_meshes.sort(key=lambda x: x[1], reverse=True)

    total_risk = len(risk_meshes)
    coloured: List[Tuple[str, o3d.geometry.TriangleMesh]] = []
    for rank, (node_name, prob, o3_mesh, matched_key) in enumerate(risk_meshes):
        colour = get_color_by_rank(rank, total_risk)
        o3_mesh.paint_uniform_color(colour)
        coloured.append((node_name, o3_mesh))

    for node_name, prob, o3_mesh, _ in mesh_list:
        if prob is None:
            name_lower = node_name.lower()
            if "vein" in name_lower or "vane" in name_lower or "vien" in name_lower:
                o3_mesh.paint_uniform_color([0.15, 0.35, 0.65]) # Muted Blue
            elif "artery" in name_lower or ("art" in name_lower and "part" not in name_lower and "cart" not in name_lower):
                o3_mesh.paint_uniform_color([0.65, 0.15, 0.15]) # Muted Red
            elif "nerve" in name_lower or "branch" in name_lower:
                o3_mesh.paint_uniform_color([0.65, 0.45, 0.15]) # Muted Orange
            else:
                o3_mesh.paint_uniform_color([0.3, 0.3, 0.3]) # Gray
            coloured.append((node_name, o3_mesh))

    return coloured


# ════════════════════════════════════════════════════════════════
#  6. RAG + GROQ RISK ANALYSIS
# ════════════════════════════════════════════════════════════════

def call_groq(prompt: str, api_key: str, model: str) -> str:
    """Call the Groq chat completions endpoint and return the reply text."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a clinical fracture risk assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.1,
    }
    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=60,
    )
    data = response.json()
    if "choices" not in data:
        raise RuntimeError(f"Groq API Error: {data}")
    return data["choices"][0]["message"]["content"].strip()


def extract_json(text: str) -> str:
    """Pull the first complete JSON object from LLM output."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON found in LLM output")
    return text[start : end + 1]


def validate_output(result: dict) -> dict:
    """Validate and normalise the risk-analysis JSON structure."""
    if "damaged_structures" not in result:
        raise ValueError("Invalid output format")
    structures = result["damaged_structures"]
    valid = []
    for s in structures:
        prob = float(np.clip(float(s.get("probability", 0)), 0.0, 1.0))
        valid.append(
            {
                "name": s.get("name", "unknown").strip().lower(),
                "probability": round(prob, 2),
            }
        )
    valid.sort(key=lambda x: x["probability"], reverse=True)
    if len(valid) < 3:
        raise ValueError("LLM returned fewer than 3 structures")
    result["damaged_structures"] = valid
    return result


def retrieve_context(fracture_list, embedder, index, documents, k=5) -> str:
    """Retrieve RAG context documents for the given fracture data."""
    if index is None:
        raise ValueError("FAISS index is not loaded — run build_faiss_index.py first")
    if documents is None:
        raise ValueError("Documents corpus is not loaded — check documents.json")
    query = json.dumps(fracture_list)
    vector = embedder.encode([query]).astype("float32")
    _, I = index.search(vector, k)
    docs = [documents[i] for i in I[0]]
    return "\n\n".join(docs)


def build_prompt(context: str, fracture_list) -> str:
    """Build the full prompt for the Groq LLM risk analysis."""
    fracture_json = json.dumps(fracture_list, indent=2)
    return f"""
You are a senior orthopedic trauma specialist AI analyzing forearm fractures.

The data is derived from 2D X-ray analysis.
Depth information is NOT available.
You must infer displacement risk using location and angulation only.

### Context:
{context}

### Fracture Data:
{fracture_json}

### Clinical Reasoning Requirements:
Use advanced anatomical reasoning including:
- Proximity of neurovascular bundles to fracture site
- Effect of angulation differences (top vs bottom angle)
- Biomechanical instability from bilateral bone involvement
- Risk of vessel compression from fragment displacement
- Risk of nerve entrapment due to angular deformity
- Compartment pressure risk if applicable

### Task:
1. Identify blood vessels and nerves at risk.
2. Estimate probability of damage (0.0 to 1.0).
3. Always return AT LEAST 3 structures.
4. Prefer structures with probability >= 0.4.
5. If fewer than 3 exceed 0.4, still include top 3 highest risks.
6. Sort by probability descending.

### Output Format (STRICT JSON ONLY):
{{
  "damaged_structures": [
    {{
      "name": "structure name",
      "probability": 0.00
    }}
  ],
  "summary": "Detailed clinical summary of 6-10 sentences explaining anatomical risk, biomechanical implications, displacement mechanics, vascular compromise mechanisms, and nerve compression pathways."
}}

### Rules:
- Minimum 3 structures required
- Summary must be detailed (minimum 6 sentences)
- Valid JSON only
- No markdown
- No extra commentary
- Double quotes only
- Probabilities must be between 0.0 and 1.0
"""


def analyze_fracture_risk(
    fracture_list,
    embedder,
    index,
    documents,
    api_key: str,
    model: str,
    out_json: str,
) -> dict:
    """End-to-end risk analysis: RAG context → Groq LLM → validated JSON."""
    context = retrieve_context(fracture_list, embedder, index, documents)
    prompt = build_prompt(context, fracture_list)
    raw_response = call_groq(prompt, api_key, model)
    clean_json = extract_json(raw_response)
    result = json.loads(clean_json)
    result = validate_output(result)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)
    print(f"[✓] Risk JSON saved → {out_json}")
    return result


# ════════════════════════════════════════════════════════════════
#  7. EDGE PROCESSING HELPERS (from notebook)
# ════════════════════════════════════════════════════════════════

def get_connected_edge_image(img):
    """Return connected edge image from a cropped X-ray."""
    img = img.copy()
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        img = img.astype(np.uint8)
    clahe = cv2.createCLAHE(3.0, (8, 8))
    enhanced = clahe.apply(img)
    blur = cv2.GaussianBlur(enhanced, (5, 5), 1.2)
    edges = cv2.Canny(blur, 20, 80)
    kernel_d = np.ones((3, 3), np.uint8)
    kernel_c = np.ones((7, 7), np.uint8)
    edges = cv2.dilate(edges, kernel_d, iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_c)
    return edges


def keep_largest_patch(binary_img):
    """Keep only the largest connected component of a binary image."""
    contours, _ = cv2.findContours(
        binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) == 0:
        return binary_img
    largest = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(binary_img)
    cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)
    return mask
