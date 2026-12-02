"""
vector_store.py

Shared helper for connecting to the ChromaDB collection built by
build_embeddings.py. Import get_collection() from retrieval.py and generate.py
instead of duplicating connection logic.
"""
import chromadb

DB_DIR = "data/processed/chroma_db"
COLLECTION_NAME = "floorplans"


def get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(COLLECTION_NAME)