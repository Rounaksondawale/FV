import os
import json
import copy
import math
import tempfile
import argparse
import re
from dotenv import load_dotenv

import cv2
import numpy as np
import open3d as o3d
import trimesh
import requests
import faiss
from ultralytics import YOLO
from sentence_transformers import SentenceTransformer

# =============================================================
#  CONFIGURATION – EDIT THESE PATHS / KEYS BEFORE RUNNING
# =============================================================

# --- Bone model & X‑ray ---
MODEL_3D_PATH          = "forearm_Bones.glb"          # Input 3D GLB model (bones)
IMAGE_PATH             = r"C:\Hackathon\3D bone mapping\VOIC_final\final_testing\test_image.jpg"        # Input X-ray image
YOLO_MODEL_PATH        = "best(2).pt"                 # YOLO weights
OUT_IMAGE_PATCH        = "output_patch.jpg"           # Output annotated image

# Output solid models (optional)
OUT_SOLID_ULNA         = "solid_ulna.ply"
OUT_SOLID_RADIUS       = "solid_radius.ply"
OUT_SOLID_COMBINED     = "solid_combined.ply"

# --- RAG / LLM (from deployable.py) ---
FAISS_INDEX            = "forearm_index.faiss"        # FAISS index file
DOCUMENTS_JSON         = "documents.json"             # RAG document store
GROQ_API_KEY = os.getenv("GROQ_API_KEY")                   # Set via env or creds.json
GROQ_MODEL             = "llama-3.3-70b-versatile"
OUT_RISK_JSON          = "output_risk.json"           # Risk analysis output

# --- Soft‑tissue model & coloring ---
SOFT_TISSUE_MODEL_PATH = r"C:\Hackathon\3D bone mapping\VOIC_final\vanes_4.glb"
OUT_SOFT_TISSUE_COLORED = "colored_soft_tissue.glb"

# --- Patch scale (smaller = tighter patch) ---
PATCH_SCALE = 0.5

# =============================================================
#  HELPER FUNCTIONS (from both files)
# =============================================================

def point_to_line_distance(pt, line_pt1, line_pt2):
    """Distance from point to line segment."""
    x0, y0 = pt
    x1, y1 = line_pt1
    x2, y2 = line_pt2
    numerator = abs((y2 - y1)*x0 - (x2 - x1)*y0 + x2*y1 - y2*x1)
    denominator = math.sqrt((y2 - y1)**2 + (x2 - x1)**2)
    if denominator == 0:
        return float("inf")
    return numerator / denominator


def make_fracture_image_patch(
    mesh,
    split_ratio,
    fracture_size_px,
    head_pt,
    tail_pt,
    fracture_img,
    texture_resolution=256
):
    import tempfile, os

    # ── 1. Compute scaled patch size (world units) ───────────────────────────
    patch_w, patch_h = get_patch_size_from_bone_region(
        head_pt, tail_pt, fracture_size_px, mesh
    )
    # Apply scaling to make the patch smaller
    patch_w *= PATCH_SCALE
    patch_h *= PATCH_SCALE

    # ── 2. Find position on bone (same logic as drill_fracture) ──────────────
    bbox  = mesh.get_axis_aligned_bounding_box()
    min_b = bbox.get_min_bound()
    max_b = bbox.get_max_bound()

    y = min_b[1] + split_ratio * (max_b[1] - min_b[1])
    x = (min_b[0] + max_b[0]) / 2
    z = max_b[2] + 0.002          # sit just in front of the bone surface

    hw, hh = patch_w / 2, patch_h / 2

    # ── 3. Build flat quad ───────────────────────────────────────────────────
    vertices = np.array([
        [x - hw, y - hh, z],   # 0  bottom-left
        [x + hw, y - hh, z],   # 1  bottom-right
        [x + hw, y + hh, z],   # 2  top-right
        [x - hw, y + hh, z],   # 3  top-left
    ], dtype=np.float64)

    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)

    # UV per triangle vertex (6 entries for 2 triangles)
    uvs = np.array([
        [0.0, 1.0], [1.0, 1.0], [1.0, 0.0],   # triangle 0
        [0.0, 1.0], [1.0, 0.0], [0.0, 0.0],   # triangle 1
    ], dtype=np.float64)

    patch = o3d.geometry.TriangleMesh()
    patch.vertices          = o3d.utility.Vector3dVector(vertices)
    patch.triangles         = o3d.utility.Vector3iVector(triangles)
    patch.triangle_uvs      = o3d.utility.Vector2dVector(uvs)
    patch.triangle_material_ids = o3d.utility.IntVector([0, 0])
    patch.compute_vertex_normals()

    # ── 4. Texture: resize fracture crop → temp PNG → Open3D Image ──────────
    tex = cv2.resize(fracture_img, (texture_resolution, texture_resolution),
                     interpolation=cv2.INTER_LINEAR)

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    cv2.imwrite(tmp.name, tex)      # fracture_img is already BGR from OpenCV
    tmp.close()

    patch.textures = [o3d.io.read_image(tmp.name)]
    os.unlink(tmp.name)

    return patch


def get_points_from_nonblack_patch(patch, mesh, black_threshold=30):
    """
    Extract 3D points from the mesh that correspond to non‑black regions
    in the patch texture. (from deployable.py)
    """
    if not hasattr(patch, 'textures') or len(patch.textures) == 0:
        return np.array([])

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

    mesh_points = np.asarray(mesh.vertices)
    selected = []
    for point in mesh_points:
        x, y = point[0], point[1]
        if x < min_xy[0] or x > max_xy[0] or y < min_xy[1] or y > max_xy[1]:
            continue
        u = (x - min_xy[0]) / (max_xy[0] - min_xy[0]) if max_xy[0] > min_xy[0] else 0
        v = 1.0 - (y - min_xy[1]) / (max_xy[1] - min_xy[1]) if max_xy[1] > min_xy[1] else 0
        u = np.clip(u, 0, 0.999)
        v = np.clip(v, 0, 0.999)
        px = int(u * w)
        py = int(v * h)
        if 0 <= px < w and 0 <= py < h and nonblack_mask[py, px]:
            selected.append(point)
    return np.array(selected)


def remove_nonblack_points_from_mesh(mesh, patch, black_threshold=30):
    """
    Remove vertices from the mesh that correspond to non‑black regions
    in the patch texture. (from deployable.py)
    """
    if not hasattr(patch, 'textures') or len(patch.textures) == 0:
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
        u = (x - min_xy[0]) / (max_xy[0] - min_xy[0]) if max_xy[0] > min_xy[0] else 0
        v = 1.0 - (y - min_xy[1]) / (max_xy[1] - min_xy[1]) if max_xy[1] > min_xy[1] else 0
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
    """Create a point cloud of vertices removed from the mesh."""
    orig_verts = set(map(tuple, np.asarray(original_mesh.vertices)))
    mod_verts = set(map(tuple, np.asarray(modified_mesh.vertices)))
    removed = np.array(list(orig_verts - mod_verts))
    if len(removed) > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(removed)
        pcd.paint_uniform_color(color)
        return pcd
    return None


# =============================================================
#  BONE PROCESSING FUNCTIONS (shared by both files)
# =============================================================

def load_and_preprocess_mesh(path):
    mesh = o3d.io.read_triangle_mesh(path)
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()

    mesh.scale(1 / np.max(mesh.get_max_bound() - mesh.get_min_bound()),
               center=mesh.get_center())
    mesh.translate(-mesh.get_center())
    mesh.compute_vertex_normals()

    R2 = mesh.get_rotation_matrix_from_axis_angle([0, -np.pi / 2, 0])
    mesh.rotate(R2, center=(0, 0, 0))
    return mesh


def split_mesh(mesh):
    """Split forearm mesh into ulna and radius using a tilted plane."""
    bbox = mesh.get_axis_aligned_bounding_box()
    min_bound = bbox.get_min_bound()
    max_bound = bbox.get_max_bound()
    size = max_bound - min_bound

    plane_height, plane_depth = size[1], size[2]
    plane_thickness = 0.001

    vertical_plane = o3d.geometry.TriangleMesh.create_box(
        width=plane_thickness, height=plane_height, depth=plane_depth)
    vertical_plane.translate((-plane_thickness / 2, -plane_height / 2, -plane_depth / 2))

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


def get_landmarks_with_transform(img, labels):
    """
    OpenCV window with mouse callback and key controls.
    Returns working image, pixel coordinates, centered coordinates.
    """
    working_img = img.copy()
    clone = working_img.copy()
    index = 0
    landmarks_px = {}
    marking_enabled = False

    def click(event, x, y, flags, param):
        nonlocal index, clone, landmarks_px
        if not marking_enabled:
            return
        if event == cv2.EVENT_LBUTTONDOWN and index < len(labels):
            label = labels[index]
            landmarks_px[label] = (x, y)
            cv2.circle(clone, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(clone, label, (x + 5, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            index += 1
            cv2.imshow("Image", clone)

    cv2.namedWindow("Image")
    cv2.setMouseCallback("Image", click)

    print("""
Controls:
 r = Rotate Right
 l = Rotate Left
 f = Flip Horizontal
 v = Flip Vertical
 c = Confirm Marking
 q = Quit
""")

    while True:
        cv2.imshow("Image", clone)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('r'):
            working_img = cv2.rotate(working_img, cv2.ROTATE_90_CLOCKWISE)
            clone = working_img.copy()
        elif key == ord('l'):
            working_img = cv2.rotate(working_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            clone = working_img.copy()
        elif key == ord('f'):
            working_img = cv2.flip(working_img, 1)
            clone = working_img.copy()
        elif key == ord('v'):
            working_img = cv2.flip(working_img, 0)
            clone = working_img.copy()
        elif key == ord('c'):
            marking_enabled = True
            print("Marking Enabled")
        elif key == ord('q'):
            break

        if index == len(labels):
            break

    cv2.destroyAllWindows()

    if len(landmarks_px) != len(labels):
        raise Exception("Not all landmarks selected!")

    h, w = working_img.shape[:2]
    cx, cy = w // 2, h // 2
    landmarks_centered = {}
    for k, (x, y) in landmarks_px.items():
        landmarks_centered[k] = (x - cx, cy - y)

    return working_img, landmarks_px, landmarks_centered


def get_fractures_with_crops(working_img, model):

    results = model(working_img)
    boxes = results[0].boxes.xyxy.cpu().numpy()

    h, w = working_img.shape[:2]
    cx = w // 2

    Xray_breaks = {}
    ulna_crop = None
    radius_crop = None

    if len(boxes) == 0:
        print("❌ No fractures detected.")
        return Xray_breaks, ulna_crop, radius_crop

    for box in boxes:

        x1, y1, x2, y2 = map(int, box)

        # ---- Fracture size in px ----
        fracture_w = x2 - x1
        fracture_h = y2 - y1
        fracture_size = (fracture_w, fracture_h)

        # ---- Center ----
        x_center = (x1 + x2) / 2
        y_center = (y1 + y2) / 2

        centered_pt = (
            int(x_center - cx),
            int((h // 2) - y_center)
        )

        # ---- Crop ----
        pad = 15
        x1p = max(0, x1 - pad)
        y1p = max(0, y1 - pad)
        x2p = min(w, x2 + pad)
        y2p = min(h, y2 + pad)

        crop = working_img[y1p:y2p, x1p:x2p]

        # ---- Assign bone ----
        if x_center < cx:

            if "radius break" not in Xray_breaks:

                Xray_breaks["radius break"] = {
                    "center": centered_pt,
                    "size": fracture_size
                }

                radius_crop = crop
                print("→ radius fracture")

        else:

            if "ulna break" not in Xray_breaks:

                Xray_breaks["ulna break"] = {
                    "center": centered_pt,
                    "size": fracture_size
                }

                ulna_crop = crop
                print("→ ulna fracture")

    return Xray_breaks, ulna_crop, radius_crop


def angle_from_negative_x(p1, p2, center=(0,0)):
    """Angle (degrees) between line p1->p2 and negative X axis."""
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


def get_split_ratio(point_top, point_bottom, split_point):
    y_top, y_bottom, y_split = point_top[1], point_bottom[1], split_point[1]
    if y_top < y_bottom:
        y_top, y_bottom = y_bottom, y_top
    total = y_top - y_bottom
    if total == 0:
        return 0.5
    return 1 - (y_top - y_split) / total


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


def create_angle_mesh(mesh, angles, split_ratio):
    """
    Split mesh at a given ratio (along Y) and rotate top/bottom parts
    by the specified angles (degrees) around Z.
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


def drill_fracture(mesh,
                   split_ratio,
                   fracture_size_px,
                   head_pt,
                   tail_pt,
                   depth=0.001):

    # -------- Compute Dynamic Size (Bone-Based) --------
    patch_w, patch_h = get_patch_size_from_bone_region(
        head_pt,
        tail_pt,
        fracture_size_px,
        mesh
    )

    # -------- Mesh Bounds --------
    bbox = mesh.get_axis_aligned_bounding_box()
    min_b = bbox.get_min_bound()
    max_b = bbox.get_max_bound()

    # -------- Compute Position --------
    y = min_b[1] + split_ratio * (max_b[1] - min_b[1])
    x = (min_b[0] + max_b[0]) / 2
    z = (min_b[2] + max_b[2]) / 2

    center = np.array([x, y, z])

    # -------- Create Patch --------
    patch = o3d.geometry.TriangleMesh.create_box(
        width=patch_w,
        height=patch_h,
        depth=depth
    )

    patch.translate(center - patch.get_center())
    patch.translate([0, 0, 0.01])

    patch.paint_uniform_color([1, 0, 0])

    return patch


def make_solid(mesh, points=20000, depth=10):
    """Convert mesh to watertight solid using Poisson reconstruction."""
    pcd = mesh.sample_points_poisson_disk(points)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30))
    pcd.orient_normals_consistent_tangent_plane(100)

    solid, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    densities_np = np.asarray(densities)
    mask = densities_np < densities_np.mean() * 0.5
    solid.remove_vertices_by_mask(mask)

    solid.remove_duplicated_vertices()
    solid.remove_degenerate_triangles()
    solid.remove_non_manifold_edges()
    solid.remove_unreferenced_vertices()
    solid.compute_vertex_normals()
    return solid

# =============================================================
#  IMPROVED SOFT TISSUE COLORING FUNCTIONS
# =============================================================

def load_risk_json(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    structures = data.get('damaged_structures', [])
    # Normalize risk names: lowercase, strip extra spaces
    risk_dict = {s['name'].strip().lower(): s['probability'] for s in structures}
    print("\n[Soft tissue] Loaded risk dictionary (normalized):")
    for name, prob in risk_dict.items():
        print(f"   {name}: {prob}")
    return risk_dict


def normalize_node_name(node_name):
    """
    Clean up node names from the GLB scene.
    Removes trailing .001, .002, .r, .r.001, etc.
    Converts underscores to spaces, removes parentheses.
    """
    # Remove trailing version numbers like .001, .002, .r, .r.001
    name = re.sub(r'\.(?:r(?:\.\d+)?|\d+)$', '', node_name)
    # Remove parentheses
    name = re.sub(r'[()]', '', name)
    # Replace underscores with spaces and convert to lowercase
    name = name.replace('_', ' ').lower().strip()
    # Optionally remove common side markers like "_L", "_R" if they remain after underscore replace
    # (they become " l", " r" at the end)
    name = re.sub(r'\s+[lr]$', '', name)  # remove trailing " l" or " r"
    return name


def get_color_by_rank(rank, total):
    if total == 1:
        return [1, 0, 0]  # red
    if rank == 0:
        return [1, 0, 0]      # highest risk -> red
    elif rank == 1:
        return [1, 0.3, 0]    # orange-red
    elif rank == 2:
        return [1, 0.5, 0]    # orange
    elif rank == 3:
        return [1, 0.7, 0]    # light orange
    elif rank == total - 1:
        return [0.5, 0.5, 0.5]  # lowest risk -> gray
    else:
        factor = (rank - 1) / (total - 2) if total > 2 else 0
        g = 0.5 + 0.5 * factor
        return [1, g, 0]       # gradient from orange to yellow


def match_risk_to_node(node_name_normalized, risk_dict):
    """
    Return (probability, matched_key) if node matches a risk key.
    Strategies:
    1. Exact match.
    2. Risk key appears as a whole word/phrase (word boundaries) in the node.
    3. All words of the risk key are present in the node (word‑set subset).
    """
    node_words = set(node_name_normalized.split())
    
    # 1. Exact match
    if node_name_normalized in risk_dict:
        return risk_dict[node_name_normalized], node_name_normalized

    # 2. Whole‑word/phrase match (with word boundaries)
    for key, prob in risk_dict.items():
        escaped = re.escape(key)
        if re.search(r'\b' + escaped + r'\b', node_name_normalized):
            return prob, key

    # 3. All words of the risk key must appear in the node
    for key, prob in risk_dict.items():
        key_words = set(key.split())
        if key_words and key_words.issubset(node_words):
            return prob, key

    return None, None


def color_soft_tissue_model(soft_tissue_path, risk_dict):
    scene = trimesh.load(soft_tissue_path, force='scene')
    print(f"\nLoaded soft tissue model with {len(scene.graph.nodes_geometry)} meshes.")

    mesh_list = []  # (node_name, probability, o3d_mesh, matched_key)

    # First pass: collect all nodes and try to match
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

        print(f"   Node: {node_name} -> normalized: '{normalized}' -> matched: {matched_key} (prob {prob})")
        mesh_list.append((node_name, prob, o3_mesh, matched_key))

    # Separate nodes that have a risk probability
    risk_meshes = [(n, p, m, k) for n, p, m, k in mesh_list if p is not None]
    risk_meshes.sort(key=lambda x: x[1], reverse=True)  # sort by probability descending

    print(f"\nFound {len(risk_meshes)} structures with risk data.")
    total_risk = len(risk_meshes)

    coloured = []
    for rank, (node_name, prob, o3_mesh, matched_key) in enumerate(risk_meshes):
        colour = get_color_by_rank(rank, total_risk)
        o3_mesh.paint_uniform_color(colour)
        coloured.append(o3_mesh)
        print(f"   Rank {rank+1}: {node_name} (matched '{matched_key}' prob {prob:.2f}) -> RGB{colour}")

    # Nodes without any risk go dark gray
    non_risk_count = 0
    for node_name, prob, o3_mesh, _ in mesh_list:
        if prob is None:
            non_risk_count += 1
            o3_mesh.paint_uniform_color([0.2, 0.2, 0.2])
            coloured.append(o3_mesh)

    print(f"Added {non_risk_count} non‑risk structures (dark gray).")
    return coloured


# =============================================================
#  RAG + GROQ RISK ANALYSIS (unchanged)
# =============================================================

def load_rag(faiss_path, docs_path):
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    index = faiss.read_index(faiss_path)
    with open(docs_path, "r", encoding="utf-8") as f:
        documents = json.load(f)
    return embedder, index, documents


def retrieve_context(fracture_list, embedder, index, documents, k=5):
    query = json.dumps(fracture_list)
    vector = embedder.encode([query]).astype("float32")
    _, I = index.search(vector, k)
    docs = [documents[i] for i in I[0]]
    return "\n\n".join(docs)


def build_prompt(context, fracture_list):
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


def call_groq(prompt, api_key, model):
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
        headers=headers, json=payload, timeout=60)
    data = response.json()
    if "choices" not in data:
        raise RuntimeError(f"Groq API Error: {data}")
    return data["choices"][0]["message"]["content"].strip()


def extract_json(text):
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON found in LLM output")
    return text[start:end + 1]


def validate_output(result):
    if "damaged_structures" not in result:
        raise ValueError("Invalid output format")
    structures = result["damaged_structures"]
    valid = []
    for s in structures:
        prob = float(np.clip(float(s.get("probability", 0)), 0.0, 1.0))
        valid.append({"name": s.get("name", "unknown").strip().lower(), "probability": round(prob, 2)})
    valid.sort(key=lambda x: x["probability"], reverse=True)
    if len(valid) < 3:
        raise ValueError("LLM returned fewer than 3 structures")
    result["damaged_structures"] = valid
    return result


def analyze_fracture_risk(fracture_list, embedder, index, documents, api_key, model, out_json):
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


# =============================================================
#  NEW HELPER FUNCTIONS FROM NOTEBOOK (edge processing)
# =============================================================

def get_connected_edge_image(img):
    """
    Input  : Cropped X-ray (NumPy array)
    Output : Connected edge image (like 4th subplot)
             White = connected bone edges, Black = background
    """
    img = img.copy()
    # 1. Grayscale
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 2. uint8
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        img = img.astype(np.uint8)
    # 3. CLAHE
    clahe = cv2.createCLAHE(3.0, (8,8))
    enhanced = clahe.apply(img)
    # 4. Blur
    blur = cv2.GaussianBlur(enhanced, (5,5), 1.2)
    # 5. Canny
    edges = cv2.Canny(blur, 20, 80)
    # 6. Connect edges
    kernel_d = np.ones((3,3), np.uint8)
    kernel_c = np.ones((7,7), np.uint8)
    edges = cv2.dilate(edges, kernel_d, iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel_c)
    return edges


def keep_largest_patch(binary_img):
    """Keep only the largest connected component of a binary image."""
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return binary_img
    largest = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(binary_img)
    cv2.drawContours(mask, [largest], -1, 255, thickness=cv2.FILLED)
    return mask


# =============================================================
#  MAIN PIPELINE (MERGED)
# =============================================================

def main():
    load_dotenv()   # optional, for GROQ_API_KEY

    # ------------------------------------------------------------------
    # PART 1: FRACTURE DETECTION AND SOLID MODEL GENERATION
    # ------------------------------------------------------------------
    print("=" * 60)
    print("PART 1: FRACTURE DETECTION AND SOLID MODEL GENERATION")
    print("=" * 60)

    print("[1/7] Loading and preprocessing 3D model...")
    mesh = load_and_preprocess_mesh(MODEL_3D_PATH)

    print("[2/7] Splitting mesh into ulna / radius...")
    mesh_ulna, mesh_radius = split_mesh(mesh)

    # (Optional) visualize split
    o3d.visualization.draw_geometries([mesh_ulna, mesh_radius], window_name="Ulna and Radius (split)")

    print("[3/7] Loading X-ray image for interactive landmark selection...")
    img = cv2.imread(IMAGE_PATH)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {IMAGE_PATH}")
    scale = 50
    w = int(img.shape[1] * scale / 100)
    h = int(img.shape[0] * scale / 100)
    resized_img = cv2.resize(img, (w, h))

    labels = ["ulna head", "ulna tail", "radius head", "radius tail"]
    working_img, px, Xray_landmark = get_landmarks_with_transform(resized_img, labels)
    print("Landmarks (centered):", Xray_landmark)

    print("[4/7] Running YOLO fracture detection...")
    model = YOLO(YOLO_MODEL_PATH)
    Xray_breaks, ulna_crop, radius_crop = get_fractures_with_crops(working_img, model)

    fracture_data = []

    # --- ULNA ---
    if (
        "ulna break" in Xray_breaks and
        "ulna head" in Xray_landmark and
        "ulna tail" in Xray_landmark
    ):
        ulna_info     = Xray_breaks["ulna break"]
        ulna_break_pt = ulna_info["center"]

        split_ratio_ulna = get_split_ratio(
            Xray_landmark["ulna head"],
            Xray_landmark["ulna tail"],
            ulna_break_pt
        )

        top_angle_ulna = angle_from_negative_x(
            Xray_landmark["ulna head"],
            ulna_break_pt
        )

        bottom_angle_ulna = angle_from_negative_x(
            ulna_break_pt,
            Xray_landmark["ulna tail"]
        )

        fractured_ulna = create_angle_mesh(
            mesh_ulna,
            angles=[top_angle_ulna, bottom_angle_ulna],
            split_ratio=split_ratio_ulna
        )

        solid_ulna = make_solid(fractured_ulna)
        solid_ulna.paint_uniform_color([0.7, 0.7, 0.7])

        ulna_patch = make_fracture_image_patch(
            mesh=mesh_ulna,
            split_ratio=split_ratio_ulna,
            fracture_size_px=ulna_info["size"],
            head_pt=Xray_landmark["ulna head"],
            tail_pt=Xray_landmark["ulna tail"],
            fracture_img=ulna_crop
        )

        fracture_data.append({
            "bone": "ulna",
            "damage": "crack",
            "location": round(float(split_ratio_ulna), 3),
            "top_angle": round(float(top_angle_ulna), 2),
            "bottom_angle": round(float(bottom_angle_ulna), 2)
        })
    else:
        solid_ulna = make_solid(mesh_ulna)
        solid_ulna.paint_uniform_color([0.7, 0.7, 0.7])
        ulna_patch = None

    # --- RADIUS ---
    if (
        "radius break" in Xray_breaks and
        "radius head" in Xray_landmark and
        "radius tail" in Xray_landmark
    ):
        radius_info     = Xray_breaks["radius break"]
        radius_break_pt = radius_info["center"]

        split_ratio_radius = get_split_ratio(
            Xray_landmark["radius head"],
            Xray_landmark["radius tail"],
            radius_break_pt
        )

        top_angle_radius = angle_from_negative_x(
            Xray_landmark["radius head"],
            radius_break_pt
        )

        bottom_angle_radius = angle_from_negative_x(
            radius_break_pt,
            Xray_landmark["radius tail"]
        )

        fractured_radius = create_angle_mesh(
            mesh_radius,
            angles=[top_angle_radius, bottom_angle_radius],
            split_ratio=split_ratio_radius
        )

        solid_radius = make_solid(fractured_radius)
        solid_radius.paint_uniform_color([0.7, 0.7, 0.7])

        radius_patch = make_fracture_image_patch(
            mesh=mesh_radius,
            split_ratio=split_ratio_radius,
            fracture_size_px=radius_info["size"],
            head_pt=Xray_landmark["radius head"],
            tail_pt=Xray_landmark["radius tail"],
            fracture_img=radius_crop
        )

        fracture_data.append({
            "bone": "radius",
            "damage": "crack",
            "location": round(float(split_ratio_radius), 3),
            "top_angle": round(float(top_angle_radius), 2),
            "bottom_angle": round(float(bottom_angle_radius), 2)
        })
    else:
        solid_radius = make_solid(mesh_radius)
        solid_radius.paint_uniform_color([0.7, 0.7, 0.7])
        radius_patch = None

    # --- Visualize solid fractured bones with patches ---
    print("\n--- Displaying solid fractured bones with patches ---")
    temp_geoms = [solid_ulna, solid_radius]
    o3d.visualization.draw_geometries(temp_geoms, window_name="Solid Fractured Bones")

    # ===== NEW: Process fracture patches to remove vertices under non‑black regions =====
    modified_ulna = solid_ulna
    modified_radius = solid_radius
    ulna_removed_pcd = None
    radius_removed_pcd = None

    if ulna_patch is not None:
        print("\n[Modifying ulna – removing vertices under fracture patch...]")
        modified_ulna = remove_nonblack_points_from_mesh(solid_ulna, ulna_patch)
        ulna_removed_pcd = visualize_removed_points(solid_ulna, modified_ulna, [1, 0, 0])  # red

    if radius_patch is not None:
        print("\n[Modifying radius – removing vertices under fracture patch...]")
        modified_radius = remove_nonblack_points_from_mesh(solid_radius, radius_patch)
        radius_removed_pcd = visualize_removed_points(solid_radius, modified_radius, [0, 1, 0])  # green

    # Show modified bones with removed points
    geoms_after_removal = [modified_ulna, modified_radius]
    if ulna_removed_pcd:
        geoms_after_removal.append(ulna_removed_pcd)
    if radius_removed_pcd:
        geoms_after_removal.append(radius_removed_pcd)

    print("\n--- Displaying modified solid bones with removed points (red=ulna, green=radius) ---")
    o3d.visualization.draw_geometries(geoms_after_removal, window_name="Modified Bones with Removed Points")

    # Overwrite solid_* variables for later use (risk analysis, combined view)
    solid_ulna = modified_ulna
    solid_radius = modified_radius

    # Save solid models
    if OUT_SOLID_ULNA:
        o3d.io.write_triangle_mesh(OUT_SOLID_ULNA, solid_ulna)
        print(f"[✓] Saved solid ulna → {OUT_SOLID_ULNA}")
    if OUT_SOLID_RADIUS:
        o3d.io.write_triangle_mesh(OUT_SOLID_RADIUS, solid_radius)
        print(f"[✓] Saved solid radius → {OUT_SOLID_RADIUS}")
    if OUT_SOLID_COMBINED:
        combined = solid_ulna + solid_radius
        o3d.io.write_triangle_mesh(OUT_SOLID_COMBINED, combined)
        print(f"[✓] Saved combined solid model → {OUT_SOLID_COMBINED}")

    # Save annotated image
    cv2.imwrite(OUT_IMAGE_PATCH, working_img)
    print(f"[✓] Annotated image saved → {OUT_IMAGE_PATCH}")

    # Print fracture report
    print("\n--- Fracture Report (JSON) ---")
    print(json.dumps(fracture_data, indent=4))

    # ------------------------------------------------------------------
    # PART 2: RISK ANALYSIS (LLM + RAG)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PART 2: RISK ANALYSIS (LLM + RAG)")
    print("=" * 60)

    # Load API key (from env or creds.json)
    groq_api_key = None
    if os.path.exists("creds.json"):
        try:
            with open("creds.json", "r") as f:
                creds = json.load(f)
                groq_api_key = creds.get("api_key")
            if groq_api_key:
                print("[✓] Loaded Groq API key from creds.json")
        except Exception as e:
            print(f"[!] Error reading creds.json: {e}")

    if not groq_api_key:
        groq_api_key = os.environ.get("GROQ_API_KEY")
        if groq_api_key:
            print("[✓] Loaded Groq API key from environment variable")

    if groq_api_key and fracture_data:
        try:
            embedder, index, documents = load_rag(FAISS_INDEX, DOCUMENTS_JSON)
            risk_result = analyze_fracture_risk(
                fracture_data,
                embedder,
                index,
                documents,
                groq_api_key,
                GROQ_MODEL,
                OUT_RISK_JSON
            )
            print("\n========== RISK ANALYSIS ==========")
            print(json.dumps(risk_result, indent=4))
            print("====================================")
        except Exception as e:
            print(f"❌ Risk analysis failed: {e}")
    else:
        print("⚠️  GROQ_API_KEY not set or no fracture data. Skipping risk analysis.")

    # ------------------------------------------------------------------
    # PART 3: SOFT TISSUE COLORING (using risk JSON)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PART 3: SOFT TISSUE COLORING")
    print("=" * 60)

    if os.path.exists(OUT_RISK_JSON):
        risk_dict = load_risk_json(OUT_RISK_JSON)
        coloured_soft = color_soft_tissue_model(SOFT_TISSUE_MODEL_PATH, risk_dict)

        # Display colored soft tissues alone
        print("\n--- Displaying colored soft tissue model alone ---")
        o3d.visualization.draw_geometries(coloured_soft, window_name="Colored Soft Tissues")

        if OUT_SOFT_TISSUE_COLORED:
            combined_soft = o3d.geometry.TriangleMesh()
            for m in coloured_soft:
                combined_soft += m
            o3d.io.write_triangle_mesh(OUT_SOFT_TISSUE_COLORED, combined_soft)
            print(f"\n[✓] Saved colored soft tissue model → {OUT_SOFT_TISSUE_COLORED}")
    else:
        print(f"⚠️  Risk JSON not found at {OUT_RISK_JSON}. Skipping soft tissue coloring.")
        coloured_soft = []

    # ------------------------------------------------------------------
    # PART 4: COMBINED VISUALIZATION (Bones + Soft Tissues)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PART 4: COMBINED VISUALIZATION (Bones + Soft Tissues)")
    print("=" * 60)

    combined_geometries = [solid_ulna, solid_radius]
    if ulna_patch is not None:
        combined_geometries.append(ulna_patch)
    if radius_patch is not None:
        combined_geometries.append(radius_patch)
    combined_geometries.extend(coloured_soft)

    print("\nOpening 3D viewer with fractured bones and colored soft tissues...")
    o3d.visualization.draw_geometries(
        combined_geometries,
        window_name="Fractured Bones + Colored Soft Tissues",
        width=1024, height=768
    )

    print("\n✅ Pipeline finished successfully.")


if __name__ == "__main__":
    main()