"""
retrieval.py

Given a natural-language query describing desired constraints, embeds it
and retrieves the top-k most similar layouts from the vector store.

Usage:
    python src/retrieval.py --query "3 bedroom plan, kitchen near entrance" --k 3
"""
import argparse
import json

from sentence_transformers import SentenceTransformer
from vector_store import get_collection

MODEL_NAME = "all-MiniLM-L6-v2"  # must match build_embeddings.py


def retrieve(query: str, k: int = 3):
    model = SentenceTransformer(MODEL_NAME)
    collection = get_collection()
    query_embedding = model.encode([query]).tolist()

    results = collection.query(query_embeddings=query_embedding, n_results=k)
    retrieved = []
    for i in range(len(results["ids"][0])):
        plan_id = results["ids"][0][i]
        json_path = results["metadatas"][0][i]["json_path"]
        with open(json_path) as f:
            layout = json.load(f)
        retrieved.append({
            "plan_id": plan_id,
            "layout": layout,
            "distance": results["distances"][0][i],
            "description": results["documents"][0][i],
        })
    return retrieved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    results = retrieve(args.query, args.k)
    for r in results:
        print(f"\nplan_id={r['plan_id']}  distance={r['distance']:.4f}")
        print(f"  {r['description'][:150]}...")


if __name__ == "__main__":
    main()