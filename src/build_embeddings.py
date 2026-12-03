"""
build_embeddings.py

Embeds each text description with a sentence-transformer and stores vectors +
metadata in ChromaDB. Metadata now includes room counts (n_bedroom, n_bathroom,
n_balcony, n_garden, n_kitchen, n_rooms) so retrieval can filter on them.

Usage (re-run after pulling this version):
    python src/build_embeddings.py
"""
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from constraints import room_counts

ROOT = Path(__file__).resolve().parent.parent
TEXT_DIR = ROOT / "data" / "processed" / "layouts_text"
JSON_DIR = ROOT / "data" / "processed" / "layouts_json"
DB_DIR = str(ROOT / "data" / "processed" / "chroma_db")
MODEL_NAME = "all-MiniLM-L6-v2"


def main():
    print(f"Loading embedding model ({MODEL_NAME}) ...")
    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection("floorplans")
    except Exception:
        pass
    collection = client.create_collection("floorplans")

    text_files = sorted(TEXT_DIR.glob("*.txt"))
    print(f"Embedding {len(text_files)} plans ...")

    ids, docs, metadatas = [], [], []
    for tf in text_files:
        plan_id = tf.stem
        json_path = JSON_DIR / f"{plan_id}.json"
        layout = json.loads(json_path.read_text())
        c = room_counts(layout)
        metadatas.append({
            "plan_id": plan_id,
            "json_path": f"data/processed/layouts_json/{plan_id}.json",
            "n_rooms": len(layout["rooms"]),
            "n_bedroom": c["bedroom"], "n_bathroom": c["bathroom"],
            "n_kitchen": c["kitchen"], "n_balcony": c["balcony"], "n_garden": c["garden"],
        })
        docs.append(tf.read_text())
        ids.append(plan_id)

    embeddings = model.encode(docs, show_progress_bar=True).tolist()
    collection.add(ids=ids, documents=docs, embeddings=embeddings, metadatas=metadatas)
    print(f"Stored {len(ids)} embeddings in {DB_DIR}")


if __name__ == "__main__":
    main()
