"""
build_embeddings.py

Embeds each text description (from build_text_descriptions.py) using a
sentence-transformer model, and stores vectors + metadata in ChromaDB.

Usage:
    python src/build_embeddings.py
"""
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

TEXT_DIR = Path("data/processed/layouts_text")
JSON_DIR = Path("data/processed/layouts_json")
DB_DIR = "data/processed/chroma_db"
MODEL_NAME = "all-MiniLM-L6-v2"


def main():
    print(f"Loading embedding model ({MODEL_NAME}) ...")
    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(path=DB_DIR)
    # Reset the collection each run so re-running this script doesn't duplicate entries
    try:
        client.delete_collection("floorplans")
    except Exception:
        pass
    collection = client.create_collection("floorplans")

    text_files = list(TEXT_DIR.glob("*.txt"))
    print(f"Embedding {len(text_files)} plans ...")

    ids, docs, metadatas = [], [], []
    for tf in text_files:
        plan_id = tf.stem
        text = tf.read_text()
        json_path = JSON_DIR / f"{plan_id}.json"
        metadatas.append({"plan_id": plan_id, "json_path": str(json_path)})
        docs.append(text)
        ids.append(plan_id)

    embeddings = model.encode(docs, show_progress_bar=True).tolist()
    collection.add(ids=ids, documents=docs, embeddings=embeddings, metadatas=metadatas)
    print(f"Stored {len(ids)} embeddings in {DB_DIR}")


if __name__ == "__main__":
    main()