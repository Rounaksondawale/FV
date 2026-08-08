"""
FractureVision FastAPI Backend

FastAPI server connecting the Next.js frontend
to the custom PyTorch/YOLO models and 3D processing pipeline.
"""

import os
import json
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import cv2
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
    call_groq,
)


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_3D_PATH = BASE_DIR / "forearm_Bones.glb"
YOLO_MODEL_PATH = BASE_DIR / "best(2).pt"
SOFT_TISSUE_MODEL_PATH = BASE_DIR / "vanes_4.glb"
FAISS_INDEX_PATH = BASE_DIR / "forearm_index.faiss"
DOCUMENTS_JSON_PATH = BASE_DIR / "documents.json"

STATIC_ROOT = BASE_DIR / "backend" / "static"
OUTPUT_DIR = STATIC_ROOT / "generated"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="FractureVision API",
    version="1.0.3",
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)


# ============================================================
# STATIC FILES
# ============================================================

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_ROOT)),
    name="static",
)


# ============================================================
# REQUEST / RESPONSE MODELS
# ============================================================

class ChatRequest(BaseModel):
    message: str
    context: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str


# ============================================================
# GLOBAL MODEL / ASSET STATE
# ============================================================

# Heavy models are intentionally NOT loaded during startup.
# Render needs the HTTP server to start quickly.

yolo_model = None
embedder = None

faiss_index = None
documents = None

groq_key: Optional[str] = None
groq_model = "llama-3.3-70b-versatile"


# ============================================================
# LAZY MODEL LOADERS
# ============================================================

def get_yolo_model():
    """
    Load YOLO only when the first analysis request needs it.
    """

    global yolo_model

    if yolo_model is None:

        from ultralytics import YOLO

        print("========================================")
        print("Loading YOLO model...")
        print(f"Model path: {YOLO_MODEL_PATH}")
        print("========================================")

        if not YOLO_MODEL_PATH.exists():
            raise RuntimeError(
                f"YOLO model not found: {YOLO_MODEL_PATH}"
            )

        yolo_model = YOLO(str(YOLO_MODEL_PATH))

        print("YOLO model loaded successfully.")

    return yolo_model


def get_embedder():
    """
    Load SentenceTransformer only when the RAG pipeline needs it.
    """

    global embedder

    if embedder is None:

        from sentence_transformers import SentenceTransformer

        print("========================================")
        print("Loading SentenceTransformer...")
        print("Model: all-MiniLM-L6-v2")
        print("========================================")

        embedder = SentenceTransformer("all-MiniLM-L6-v2")

        print("SentenceTransformer loaded successfully.")

    return embedder


# ============================================================
# STARTUP
# ============================================================

@app.on_event("startup")
async def load_lightweight_assets():

    global faiss_index
    global documents
    global groq_key

    print("========================================")
    print("FractureVision API starting...")
    print("========================================")

    # --------------------------------------------------------
    # Load documents
    # --------------------------------------------------------

    if DOCUMENTS_JSON_PATH.exists():

        try:

            with open(
                DOCUMENTS_JSON_PATH,
                "r",
                encoding="utf-8",
            ) as f:

                documents = json.load(f)

            print(
                f"Loaded documents: {len(documents)}"
            )

        except Exception as e:

            print(
                f"[WARNING] Could not load documents.json: {e}"
            )

            documents = None

    else:

        print(
            "[WARNING] documents.json not found."
        )

        documents = None


    # --------------------------------------------------------
    # Load FAISS index
    # --------------------------------------------------------

    if FAISS_INDEX_PATH.exists():

        try:

            faiss_index = faiss.read_index(
                str(FAISS_INDEX_PATH)
            )

            print(
                "FAISS index loaded successfully."
            )

        except Exception as e:

            print(
                f"[WARNING] Could not load FAISS index: {e}"
            )

            faiss_index = None

    else:

        print(
            "[WARNING] FAISS index not found."
        )

        faiss_index = None


    # --------------------------------------------------------
    # Load Groq API key
    # --------------------------------------------------------

    groq_key = os.getenv("GROQ_API_KEY")

    if groq_key:

        print(
            "Groq API key detected."
        )

    else:

        print(
            "[WARNING] GROQ_API_KEY is not configured."
        )


    print("========================================")
    print("FractureVision API startup complete.")
    print("Server is ready to receive requests.")
    print("========================================")


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
async def health():

    return {
        "status": "ok",
        "yolo_loaded": yolo_model is not None,
        "embedder_loaded": embedder is not None,
        "faiss_loaded": faiss_index is not None,
        "documents_loaded": documents is not None,
        "groq_configured": groq_key is not None,
    }


# ============================================================
# ANALYSIS ENDPOINT
# ============================================================

@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...),
    landmarks: str = Form(...),
):

    global embedder

    # --------------------------------------------------------
    # Validate landmarks
    # --------------------------------------------------------

    try:

        lm_dict = json.loads(landmarks)

    except Exception:

        raise HTTPException(
            status_code=400,
            detail="Malformed landmarks payload.",
        )


    # --------------------------------------------------------
    # Load YOLO when needed
    # --------------------------------------------------------

    try:

        model = get_yolo_model()

    except Exception as e:

        print(
            f"[ERROR] Could not load YOLO model: {e}"
        )

        raise HTTPException(
            status_code=500,
            detail=f"YOLO model initialization failed: {str(e)}",
        )


    # --------------------------------------------------------
    # Save uploaded X-ray temporarily
    # --------------------------------------------------------

    img_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".jpg",
        ) as tmp:

            content = await file.read()

            tmp.write(content)

            img_path = tmp.name


        # ----------------------------------------------------
        # Read image
        # ----------------------------------------------------

        img = cv2.imread(img_path)

        if img is None:

            raise HTTPException(
                status_code=400,
                detail="Unable to parse uploaded X-ray image.",
            )


        h, w = img.shape[:2]

        cx = w // 2
        cy = h // 2


        # ----------------------------------------------------
        # Convert landmarks to pixel coordinates
        # ----------------------------------------------------

        landmarks_px = {}

        for key, value in lm_dict.items():

            px_x = (
                int((value["x"] / 100.0) * w)
                if value["x"] > 1.0
                else int(value["x"] * w)
            )

            px_y = (
                int((value["y"] / 100.0) * h)
                if value["y"] > 1.0
                else int(value["y"] * h)
            )

            landmarks_px[key] = (
                px_x - cx,
                cy - px_y,
            )


        # ----------------------------------------------------
        # Load and process bone mesh
        # ----------------------------------------------------

        if not MODEL_3D_PATH.exists():

            raise HTTPException(
                status_code=500,
                detail="3D bone model not found on server.",
            )


        mesh = load_and_preprocess_mesh(
            str(MODEL_3D_PATH)
        )

        mesh_ulna, mesh_radius = split_mesh(mesh)


        # ----------------------------------------------------
        # Detect fractures
        # ----------------------------------------------------

        Xray_breaks, ulna_crop, radius_crop = (
            get_fractures_with_crops(
                img,
                model,
            )
        )


        fracture_data = []

        output_scene = trimesh.Scene()


        # ====================================================
        # ULNA PROCESSING
        # ====================================================

        if (
            "ulna break" in Xray_breaks
            and "ulna head" in landmarks_px
            and "ulna tail" in landmarks_px
        ):

            info = Xray_breaks["ulna break"]


            split_ratio = get_split_ratio(
                landmarks_px["ulna head"],
                landmarks_px["ulna tail"],
                info["center"],
            )


            top_angle = angle_from_negative_x(
                landmarks_px["ulna head"],
                info["center"],
            )


            bottom_angle = angle_from_negative_x(
                info["center"],
                landmarks_px["ulna tail"],
            )


            fractured = create_angle_mesh(
                mesh_ulna,
                [top_angle, bottom_angle],
                split_ratio,
            )


            solid = make_solid(fractured)


            if ulna_crop is not None:

                patch = make_fracture_image_patch(
                    mesh_ulna,
                    split_ratio,
                    info["size"],
                    landmarks_px["ulna head"],
                    landmarks_px["ulna tail"],
                    ulna_crop,
                )

                solid = remove_nonblack_points_from_mesh(
                    solid,
                    patch,
                )


            tm_ulna = trimesh.Trimesh(
                vertices=np.asarray(solid.vertices),
                faces=np.asarray(solid.triangles),
            )


            tm_ulna.visual.vertex_colors = [
                51,
                204,
                255,
                255,
            ]


            output_scene.add_geometry(
                tm_ulna,
                node_name="ulna_mesh",
            )


            fracture_data.append(
                {
                    "bone": "Ulna",
                    "type": "Oblique Crack Structure",
                    "location": (
                        f"Distal Split Shaft "
                        f"(ratio: {round(float(split_ratio), 2)})"
                    ),
                    "angle": (
                        f"{round(abs(float(top_angle)), 1)}° deformity"
                    ),
                    "top_angle": round(
                        float(top_angle),
                        2,
                    ),
                    "bottom_angle": round(
                        float(bottom_angle),
                        2,
                    ),
                    "severity": "Medium",
                }
            )

        else:

            solid = make_solid(mesh_ulna)

            tm_ulna = trimesh.Trimesh(
                vertices=np.asarray(solid.vertices),
                faces=np.asarray(solid.triangles),
            )

            output_scene.add_geometry(
                tm_ulna,
                node_name="ulna_mesh",
            )


        # ====================================================
        # RADIUS PROCESSING
        # ====================================================

        if (
            "radius break" in Xray_breaks
            and "radius head" in landmarks_px
            and "radius tail" in landmarks_px
        ):

            info = Xray_breaks["radius break"]


            split_ratio = get_split_ratio(
                landmarks_px["radius head"],
                landmarks_px["radius tail"],
                info["center"],
            )


            top_angle = angle_from_negative_x(
                landmarks_px["radius head"],
                info["center"],
            )


            bottom_angle = angle_from_negative_x(
                info["center"],
                landmarks_px["radius tail"],
            )


            fractured = create_angle_mesh(
                mesh_radius,
                [top_angle, bottom_angle],
                split_ratio,
            )


            solid = make_solid(fractured)


            if radius_crop is not None:

                patch = make_fracture_image_patch(
                    mesh_radius,
                    split_ratio,
                    info["size"],
                    landmarks_px["radius head"],
                    landmarks_px["radius tail"],
                    radius_crop,
                )

                solid = remove_nonblack_points_from_mesh(
                    solid,
                    patch,
                )


            tm_radius = trimesh.Trimesh(
                vertices=np.asarray(solid.vertices),
                faces=np.asarray(solid.triangles),
            )


            tm_radius.visual.vertex_colors = [
                255,
                102,
                102,
                255,
            ]


            output_scene.add_geometry(
                tm_radius,
                node_name="radius_mesh",
            )


            fracture_data.append(
                {
                    "bone": "Radius",
                    "type": "Transverse Displacement Deformity",
                    "location": (
                        f"Proximal Split Shaft "
                        f"(ratio: {round(float(split_ratio), 2)})"
                    ),
                    "angle": (
                        f"{round(abs(float(top_angle)), 1)}° deformity"
                    ),
                    "top_angle": round(
                        float(top_angle),
                        2,
                    ),
                    "bottom_angle": round(
                        float(bottom_angle),
                        2,
                    ),
                    "severity": "High",
                }
            )

        else:

            solid = make_solid(mesh_radius)

            tm_radius = trimesh.Trimesh(
                vertices=np.asarray(solid.vertices),
                faces=np.asarray(solid.triangles),
            )

            output_scene.add_geometry(
                tm_radius,
                node_name="radius_mesh",
            )


        # ====================================================
        # EXPORT PROCESSED BONE MODEL
        # ====================================================

        glb_bone_path = (
            OUTPUT_DIR /
            "forearm_Bones_processed.glb"
        )

        output_scene.export(
            str(glb_bone_path)
        )


        # ====================================================
        # AI / RAG RISK ANALYSIS
        # ====================================================

        damaged = []

        summary = (
            "Diagnostic engine ready. "
            "System verification logged."
        )


        if groq_key and fracture_data:

            if (
                faiss_index is None
                or documents is None
            ):

                print(
                    "[WARNING] FAISS index or documents "
                    "not loaded. Skipping RAG pipeline."
                )

                summary = (
                    "RAG context retrieval unavailable. "
                    "Fracture geometric analysis completed successfully."
                )

            else:

                try:

                    # Load embedding model only when RAG is required
                    embedder = get_embedder()


                    risk_json_path = (
                        OUTPUT_DIR /
                        "output_risk.json"
                    )


                    risk_res = analyze_fracture_risk(
                        fracture_data,
                        embedder,
                        faiss_index,
                        documents,
                        groq_key,
                        groq_model,
                        str(risk_json_path),
                    )


                    damaged = risk_res.get(
                        "damaged_structures",
                        [],
                    )


                    summary = risk_res.get(
                        "summary",
                        "",
                    )


                except Exception as e:

                    print(
                        f"[ERROR] RAG pipeline error: {e}"
                    )

                    summary = (
                        f"RAG processing error: {str(e)}"
                    )


        # ====================================================
        # COLORED SOFT TISSUE MODEL
        # ====================================================

        soft_path = (
            OUTPUT_DIR /
            "colored_soft_tissue.glb"
        )


        soft_tissue_url_path = (
            "/static/generated/"
            "colored_soft_tissue.glb"
        )


        if (
            SOFT_TISSUE_MODEL_PATH.exists()
            and damaged
        ):

            try:

                risk_dict = {
                    d["name"].lower(): d["probability"]
                    for d in damaged
                }


                coloured = color_soft_tissue_model(
                    str(SOFT_TISSUE_MODEL_PATH),
                    risk_dict,
                )


                combined_soft = trimesh.Scene()


                for node_name, mesh_object in coloured:

                    tm = trimesh.Trimesh(
                        vertices=np.asarray(
                            mesh_object.vertices
                        ),
                        faces=np.asarray(
                            mesh_object.triangles
                        ),
                    )


                    if mesh_object.has_vertex_colors():

                        colors_uint8 = (
                            np.asarray(
                                mesh_object.vertex_colors
                            ) * 255
                        ).astype(np.uint8)


                        tm.visual.vertex_colors = (
                            np.hstack(
                                [
                                    colors_uint8,
                                    np.full(
                                        (
                                            len(mesh_object.vertices),
                                            1,
                                        ),
                                        255,
                                        dtype=np.uint8,
                                    ),
                                ]
                            )
                        )


                    combined_soft.add_geometry(
                        tm,
                        node_name=node_name,
                    )


                combined_soft.export(
                    str(soft_path)
                )


            except Exception as e:

                print(
                    f"[WARNING] Soft tissue rendering error: {e}"
                )


        # ====================================================
        # FALLBACK SOFT TISSUE MODEL
        # ====================================================

        if not soft_path.exists():

            fallback_source = (
                BASE_DIR /
                "vanes_4.glb"
            )


            fallback_target = (
                OUTPUT_DIR /
                "vanes_4.glb"
            )


            if fallback_source.exists():

                import shutil

                shutil.copy2(
                    str(fallback_source),
                    str(fallback_target),
                )


                soft_tissue_url_path = (
                    "/static/generated/vanes_4.glb"
                )

            else:

                soft_tissue_url_path = (
                    "/static/generated/vanes_4.glb"
                )

        else:

            soft_tissue_url_path = (
                "/static/generated/"
                "colored_soft_tissue.glb"
            )


        # ====================================================
        # CLEAN TEMPORARY IMAGE
        # ====================================================

        if img_path:

            try:

                os.unlink(img_path)

            except Exception:

                pass


        # ====================================================
        # RESPONSE
        # ====================================================

        return {
            "fractures": fracture_data,

            "damaged_structures": damaged,

            "summary": summary,

            "models": {
                "bones": (
                    "/static/generated/"
                    "forearm_Bones_processed.glb"
                ),

                "soft_tissue": soft_tissue_url_path,
            },
        }


    except HTTPException:

        if img_path:

            try:
                os.unlink(img_path)
            except Exception:
                pass

        raise


    except Exception as e:

        print(
            f"[ERROR] Analysis failed: {e}"
        )

        if img_path:

            try:
                os.unlink(img_path)
            except Exception:
                pass

        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(e)}",
        )


# ============================================================
# CHAT ENDPOINT
# ============================================================

@app.post(
    "/api/chat",
    response_model=ChatResponse,
)
async def chat(req: ChatRequest):

    if not groq_key:

        return {
            "reply": (
                "LLM context unavailable. "
                "Running standalone diagnostic mode."
            )
        }


    system_msg = (
        "You are a clinical trauma diagnostic assistant. "
        "Speak professionally using medical notation."
    )


    if req.context:

        system_msg += (
            f"\n\nContext Metrics:\n"
            f"{req.context}"
        )


    try:

        raw = call_groq(
            f"{system_msg}\n\n"
            f"Enquiry: {req.message}",
            groq_key,
            groq_model,
        )

        return {
            "reply": raw
        }

    except Exception as e:

        print(
            f"[ERROR] Groq request failed: {e}"
        )

        return {
            "reply": (
                "Unable to reach the AI reasoning service "
                "at this time."
            )
        }