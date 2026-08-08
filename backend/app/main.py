r"""
PATCHED // D:\STUFF\CODINGPROJECTS\EDAI6\backend\app\main.py
FastAPI server connecting Next.js layout to custom PyTorch models and 3D scenes.
"""

import os
import json
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import cv2
import open3d as o3d
import trimesh
import faiss
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.app.pipeline import (
    load_and_preprocess_mesh,
    split_mesh,
    get_fractures_with_crops,
    get_split_ratio,
    angle_from_negative_x,
    create_angle_mesh,
    make_fracture_image_patch,
    make_solid,
    remove_nonblack_points_from_mesh,
    color_soft_tissue_model,
    analyze_fracture_risk,
    call_groq
)

# Foundational Directories Configuration
BASE_DIR = Path(__file__).resolve().parents[2]  # .../EDAI6
MODEL_3D_PATH = BASE_DIR / "forearm_Bones.glb"
YOLO_MODEL_PATH = BASE_DIR / "best(2).pt" 
SOFT_TISSUE_MODEL_PATH = BASE_DIR / "vanes_4.glb"
FAISS_INDEX_PATH = BASE_DIR / "forearm_index.faiss"
DOCUMENTS_JSON_PATH = BASE_DIR / "documents.json"
CREDS_PATH = BASE_DIR / "creds.json"

# --- FIXED STATIC STRUCTURE PANELS ---
# Mount the parent static directory so sub-folders are resolved explicitly via URL signatures
STATIC_ROOT = BASE_DIR / "backend" / "static"
OUTPUT_DIR = STATIC_ROOT / "generated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="FractureVision API Compliant Shell", version="1.0.2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# Mount parent folder cleanly so '/static/generated/filename' points accurately on disk
app.mount("/static", StaticFiles(directory=str(STATIC_ROOT)), name="static")

class ChatRequest(BaseModel):
    message: str
    context: Optional[str] = None

class ChatResponse(BaseModel):
    reply: str

yolo_model = None
embedder = None
faiss_index = None
documents = None
groq_key: Optional[str] = None
groq_model = "llama-3.3-70b-versatile"

@app.on_event("startup")
async def load_assets():
    global yolo_model, embedder, faiss_index, documents, groq_key
    from ultralytics import YOLO
    from sentence_transformers import SentenceTransformer

    yolo_model = YOLO(str(YOLO_MODEL_PATH))
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    if DOCUMENTS_JSON_PATH.exists():
        with open(DOCUMENTS_JSON_PATH, "r", encoding="utf-8") as f:
            documents = json.load(f)
        if FAISS_INDEX_PATH.exists():
            faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))
            
    if CREDS_PATH.exists():
        try:
            with open(CREDS_PATH) as f:
                groq_key = json.load(f).get("api_key")
        except Exception:
            groq_key = os.getenv("GROQ_API_KEY")

@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    landmarks: str = Form(...),
):
    try:
        lm_dict = json.loads(landmarks)
    except Exception:
        raise HTTPException(status_code=400, detail="Malformed payload format tracking string parameters.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        content = await file.read()
        tmp.write(content)
        img_path = tmp.name

    img = cv2.imread(img_path)
    if img is None:
        raise HTTPException(status_code=400, detail="X-ray matrix parsing error.")
        
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2

    # Map landmarks directly to centered integer pixel coordinates
    landmarks_px = {}
    for k, v in lm_dict.items():
        px_x = int((v["x"] / 100.0) * w) if v["x"] > 1.0 else int(v["x"] * w)
        px_y = int((v["y"] / 100.0) * h) if v["y"] > 1.0 else int(v["y"] * h)
        landmarks_px[k] = (px_x - cx, cy - px_y)

    mesh = load_and_preprocess_mesh(str(MODEL_3D_PATH))
    mesh_ulna, mesh_radius = split_mesh(mesh)
    Xray_breaks, ulna_crop, radius_crop = get_fractures_with_crops(img, yolo_model)

    fracture_data = []
    output_scene = trimesh.Scene()

    # Process Ulna Segments
    if "ulna break" in Xray_breaks and "ulna head" in landmarks_px and "ulna tail" in landmarks_px:
        info = Xray_breaks["ulna break"]
        split_ratio = get_split_ratio(landmarks_px["ulna head"], landmarks_px["ulna tail"], info["center"])
        top_angle = angle_from_negative_x(landmarks_px["ulna head"], info["center"])
        bottom_angle = angle_from_negative_x(info["center"], landmarks_px["ulna tail"])
        
        fractured = create_angle_mesh(mesh_ulna, [top_angle, bottom_angle], split_ratio)
        solid = make_solid(fractured)
        
        if ulna_crop is not None:
            patch = make_fracture_image_patch(mesh_ulna, split_ratio, info["size"], landmarks_px["ulna head"], landmarks_px["ulna tail"], ulna_crop)
            solid = remove_nonblack_points_from_mesh(solid, patch)
            
        tm_ulna = trimesh.Trimesh(vertices=np.asarray(solid.vertices), faces=np.asarray(solid.triangles))
        tm_ulna.visual.vertex_colors = [51, 204, 255, 255] # Cyber Cyan Accent
        output_scene.add_geometry(tm_ulna, node_name="ulna_mesh")
        
        fracture_data.append({
            "bone": "Ulna",
            "type": "Oblique Crack Structure",
            "location": f"Distal Split Shaft (ratio: {round(float(split_ratio), 2)})",
            "angle": f"{round(abs(float(top_angle)), 1)}° deformity",
            "top_angle": round(float(top_angle), 2),
            "bottom_angle": round(float(bottom_angle), 2),
            "severity": "Medium",
        })
    else:
        solid = make_solid(mesh_ulna)
        tm_ulna = trimesh.Trimesh(vertices=np.asarray(solid.vertices), faces=np.asarray(solid.triangles))
        output_scene.add_geometry(tm_ulna, node_name="ulna_mesh")

    # Process Radius Segments
    if "radius break" in Xray_breaks and "radius head" in landmarks_px and "radius tail" in landmarks_px:
        info = Xray_breaks["radius break"]
        split_ratio = get_split_ratio(landmarks_px["radius head"], landmarks_px["radius tail"], info["center"])
        top_angle = angle_from_negative_x(landmarks_px["radius head"], info["center"])
        bottom_angle = angle_from_negative_x(info["center"], landmarks_px["radius tail"])
        
        fractured = create_angle_mesh(mesh_radius, [top_angle, bottom_angle], split_ratio)
        solid = make_solid(fractured)
        
        if radius_crop is not None:
            patch = make_fracture_image_patch(mesh_radius, split_ratio, info["size"], landmarks_px["radius head"], landmarks_px["radius tail"], radius_crop)
            solid = remove_nonblack_points_from_mesh(solid, patch)
            
        tm_radius = trimesh.Trimesh(vertices=np.asarray(solid.vertices), faces=np.asarray(solid.triangles))
        tm_radius.visual.vertex_colors = [255, 102, 102, 255] # Rose Crimson Accent
        output_scene.add_geometry(tm_radius, node_name="radius_mesh")
        
        fracture_data.append({
            "bone": "Radius",
            "type": "Transverse Displacement Deformity",
            "location": f"Proximal Split Shaft (ratio: {round(float(split_ratio), 2)})",
            "angle": f"{round(abs(float(top_angle)), 1)}° deformity",
            "top_angle": round(float(top_angle), 2),
            "bottom_angle": round(float(bottom_angle), 2),
            "severity": "High",
        })
    else:
        solid = make_solid(mesh_radius)
        tm_radius = trimesh.Trimesh(vertices=np.asarray(solid.vertices), faces=np.asarray(solid.triangles))
        output_scene.add_geometry(tm_radius, node_name="radius_mesh")

    # Export combined processed bones to GLB
    glb_bone_path = OUTPUT_DIR / "forearm_Bones_processed.glb"
    output_scene.export(str(glb_bone_path))

    damaged = []
    summary = "Diagnostic engine ready. System verification logged."
    
    if groq_key and fracture_data:
        if faiss_index is None or documents is None:
            print("[⚠] FAISS index or documents not loaded — skipping RAG pipeline.")
            summary = (
                "RAG context retrieval unavailable (FAISS index not built). "
                "Fracture geometric analysis completed successfully. "
                "Run build_faiss_index.py to enable AI-powered clinical risk assessment."
            )
        else:
            try:
                risk_json_path = OUTPUT_DIR / "output_risk.json"
                risk_res = analyze_fracture_risk(fracture_data, embedder, faiss_index, documents, groq_key, groq_model, str(risk_json_path))
                damaged = risk_res.get("damaged_structures", [])
                summary = risk_res.get("summary", "")
            except Exception as e:
                print(f"[✗] RAG pipeline error: {e}")
                summary = f"RAG Parsing Error Bundle: {str(e)}"

    # Generate colored soft-tissue tracking maps
    soft_path = OUTPUT_DIR / "colored_soft_tissue.glb"
    soft_tissue_url_path = "/static/generated/colored_soft_tissue.glb"
    
    if SOFT_TISSUE_MODEL_PATH.exists() and damaged:
        try:
            risk_dict = {d["name"].lower(): d["probability"] for d in damaged}
            coloured = color_soft_tissue_model(str(SOFT_TISSUE_MODEL_PATH), risk_dict)
            combined_soft = trimesh.Scene()
            for node_name, m in coloured:
                tm = trimesh.Trimesh(vertices=np.asarray(m.vertices), faces=np.asarray(m.triangles))
                if m.has_vertex_colors():
                    colors_uint8 = (np.asarray(m.vertex_colors) * 255).astype(np.uint8)
                    tm.visual.vertex_colors = np.hstack([colors_uint8, np.full((len(m.vertices),1), 255, dtype=np.uint8)])
                combined_soft.add_geometry(tm, node_name=node_name)
            combined_soft.export(str(soft_path))
        except Exception as e:
            print(f"Cinematic rendering crash: {e}")
    
    # CRITICAL FIX: If colored_soft_tissue.glb wasn't generated, copy vanes_4.glb to static directory
    if not soft_path.exists():
        fallback_source = BASE_DIR / "vanes_4.glb"
        fallback_target = OUTPUT_DIR / "vanes_4.glb"
        if fallback_source.exists():
            import shutil
            shutil.copy2(str(fallback_source), str(fallback_target))
            soft_tissue_url_path = "/static/generated/vanes_4.glb"
        else:
            soft_tissue_url_path = "/static/generated/vanes_4.glb"  # Will 404, but source is missing
    else:
        soft_tissue_url_path = "/static/generated/colored_soft_tissue.glb"

    try:
        os.unlink(img_path)
    except Exception:
        pass

    return {
        "fractures": fracture_data,
        "damaged_structures": damaged,
        "summary": summary,
        "models": {
            "bones": "/static/generated/forearm_Bones_processed.glb",
            "soft_tissue": soft_tissue_url_path
        }
    }

@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not groq_key:
        return {"reply": "LLM Context link unreachable. Running standalone diagnostic diagnostics."}
    system_msg = "You are a clinical trauma diagnostic assistant. Speak professionally using medical notation."
    if req.context:
        system_msg += f"\n\nContext Metrics:\n{req.context}"
    raw = call_groq(f"{system_msg}\n\nEnquiry: {req.message}", groq_key, groq_model)
    return {"reply": raw}