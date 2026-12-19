<div align="center">
  <img src="./assets/banner.svg" alt="FractureVision: fracture analysis and 3D reconstruction" width="100%">

  **🏆 Winner, VOIC Hackathon 2025 (₹2 Lakh)**

  YOLOv8 fracture detection (0.89 precision, 0.86 mAP@50) · 3D reconstruction with Open3D · RAG injury-risk estimates with FAISS and Llama 3.3 70B
</div>

---

# FractureVision (EDAI6)

Medical AI dashboard for forearm X-ray fracture detection, 3D reconstruction, and neurovascular risk assessment.

## Prerequisites

- **Node.js** 18+ (for the Next.js frontend)
- **Python** 3.10+ with pip (for the FastAPI backend)
- GPU optional (YOLO and ML models run on CPU if needed)

## Project structure

| Path | Description |
|------|-------------|
| `frontend/` | Next.js 16 app (port 3000) |
| `backend/` | FastAPI server (port 8000) |
| `forearm_Bones.glb`, `vanes_4.glb` | 3D assets (root + `frontend/public/`) |
| `best(2).pt` | YOLO weights (extract from `best(2).pt.zip` if missing) |
| `creds.json` | Groq API key for chat (`{"api_key": "..."}`) or set `GROQ_API_KEY` |

## Run locally (two terminals)

### Terminal 1 — Backend

```powershell
cd d:\STUFF\CODINGPROJECTS\EDAI6
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Verify: open [http://localhost:8000/health](http://localhost:8000/health) — expect `"status": "ok"` and `"yolo_loaded": true`.

### Terminal 2 — Frontend

```powershell
cd d:\STUFF\CODINGPROJECTS\EDAI6\frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

API requests from the browser go to `/api/...` on the Next.js origin; [next.config.ts](frontend/next.config.ts) rewrites them to `http://localhost:8000`.

## Environment variables

Copy `frontend/.env.local.example` to `frontend/.env.local` if you need to override the API URL:

- **Unset** (default): use Next.js rewrites to `localhost:8000`
- **`NEXT_PUBLIC_API_URL=http://localhost:8000`**: call FastAPI directly from the browser

For the AI chat assistant, either place `creds.json` at the project root or set `GROQ_API_KEY` in the environment before starting uvicorn.

## Typical workflow

1. Sign in (demo auth)
2. Upload an X-ray or use the demo image
3. Place four anatomical landmarks
4. Click **Analyze** — the app calls `POST /api/analyze` via the proxy
5. View the diagnostic dashboard; use the AI drawer for `POST /api/chat`

If the backend is down, the UI falls back to demo data and shows a warning on the processing screen.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `yolo_loaded: false` or startup error | Ensure `best(2).pt` is a **file** at the repo root (copy from zip: `Copy-Item -LiteralPath "best(2).pt.zip" -Destination "best(2).pt"`). Do not use an empty `best(2).pt` folder. |
| `POST /api/analyze` fails in browser | Start uvicorn on port 8000 before using Analyze. |
| Chat returns 500 | Add Groq key in `creds.json` or `GROQ_API_KEY`. |
| CORS errors with direct API URL | Use default rewrites (leave `NEXT_PUBLIC_API_URL` unset) or keep backend CORS enabled. |
