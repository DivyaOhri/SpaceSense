"""
vector_store.py

Shared helper for connecting to the ChromaDB collection built by build_embeddings.py.
The path is absolute, so it works from any working directory.
"""
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parent.parent
DB_DIR = str(ROOT / "data" / "processed" / "chroma_db")
COLLECTION_NAME = "floorplans"


def get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(COLLECTION_NAME)
