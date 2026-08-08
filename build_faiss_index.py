"""
build_faiss_index.py — One-time script to build the FAISS index from documents.json

Usage (from project root with venv active):
    python build_faiss_index.py

This reads documents.json, encodes each document with the same
SentenceTransformer model the backend uses (all-MiniLM-L6-v2),
and writes forearm_index.faiss to disk.
"""

import json
import sys
from pathlib import Path

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_JSON_PATH = BASE_DIR / "documents.json"
FAISS_INDEX_PATH = BASE_DIR / "forearm_index.faiss"
MODEL_NAME = "all-MiniLM-L6-v2"


def main():
    # 1. Load documents
    if not DOCUMENTS_JSON_PATH.exists():
        print(f"[ERROR] documents.json not found at {DOCUMENTS_JSON_PATH}")
        sys.exit(1)

    with open(DOCUMENTS_JSON_PATH, "r", encoding="utf-8") as f:
        documents = json.load(f)

    print(f"[OK] Loaded {len(documents)} documents from documents.json")

    # 2. Load embedding model
    print(f"[..] Loading SentenceTransformer model: {MODEL_NAME}")
    embedder = SentenceTransformer(MODEL_NAME)

    # 3. Encode all documents
    print(f"[..] Encoding {len(documents)} documents...")
    embeddings = embedder.encode(documents, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    print(f"[OK] Embeddings shape: {embeddings.shape}")

    # 4. Build FAISS index (flat L2 — exact search, good for small corpora)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    print(f"[OK] FAISS index built with {index.ntotal} vectors (dim={dimension})")

    # 5. Save to disk
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    print(f"[OK] Index saved -> {FAISS_INDEX_PATH}")


if __name__ == "__main__":
    main()
