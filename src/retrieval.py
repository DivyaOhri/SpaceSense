"""
retrieval.py

Hybrid retrieval: metadata filters on the counts/features found in the query
(e.g. 3 bedrooms, 2 bathrooms, balcony) combined with semantic ranking.
If too few plans match, filters are relaxed step by step and the remaining
slots are filled by plain semantic search.

Usage:
    python src/retrieval.py --query "3 bedroom plan, kitchen near entrance" --k 3
    python src/retrieval.py --query "..." --no-hybrid     # semantic only
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

from sentence_transformers import SentenceTransformer

from constraints import parse_query
from vector_store import get_collection

MODEL_NAME = "all-MiniLM-L6-v2"  # must match build_embeddings.py
ROOT = Path(__file__).resolve().parent.parent


@lru_cache(maxsize=1)
def _model():
    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=1)
def _collection():
    return get_collection()


def _combine(conds):
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def build_filter_tiers(query: str) -> list:
    """Strictest filter first, then progressively relaxed."""
    p = parse_query(query)
    counts = []
    if p["bedroom"] is not None:
        counts.append({"n_bedroom": p["bedroom"]})
    if p["bathroom"] is not None:
        counts.append({"n_bathroom": p["bathroom"]})
    feats = [{f"n_{f}": {"$gte": 1}} for f in p["features"]]
    candidates = [_combine(counts + feats), _combine(counts), _combine(counts[:1])]
    tiers, seen = [], set()
    for w in candidates:
        key = json.dumps(w, sort_keys=True)
        if w is not None and key not in seen:
            seen.add(key)
            tiers.append(w)
    return tiers


def _load_layout(json_path: str) -> dict:
    p = Path(json_path)
    if not p.exists():
        p = ROOT / json_path
    with open(p) as f:
        return json.load(f)


def retrieve(query: str, k: int = 3, hybrid: bool = True):
    if k <= 0:
        return []
    embedding = _model().encode([query]).tolist()
    collection = _collection()

    tiers = (build_filter_tiers(query) if hybrid else []) + [None]
    retrieved, seen = [], set()
    for where in tiers:
        if len(retrieved) >= k:
            break
        kwargs = dict(query_embeddings=embedding, n_results=k)
        if where:
            kwargs["where"] = where
        try:
            results = collection.query(**kwargs)
        except Exception:
            continue  # e.g. DB built before count metadata existed
        for i, plan_id in enumerate(results["ids"][0]):
            if plan_id in seen or len(retrieved) >= k:
                continue
            seen.add(plan_id)
            meta = results["metadatas"][0][i]
            retrieved.append({
                "plan_id": plan_id,
                "layout": _load_layout(meta["json_path"]),
                "distance": results["distances"][0][i],
                "description": results["documents"][0][i],
                "filter": where,
                "n_bedroom": meta.get("n_bedroom"),
                "n_bathroom": meta.get("n_bathroom"),
            })
    return retrieved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--no-hybrid", action="store_true")
    args = parser.parse_args()

    for r in retrieve(args.query, args.k, hybrid=not args.no_hybrid):
        print(f"\nplan_id={r['plan_id']}  distance={r['distance']:.4f}  "
              f"bedrooms={r['n_bedroom']} bathrooms={r['n_bathroom']}")
        print(f"  matched filter: {json.dumps(r['filter']) if r['filter'] else 'none (semantic only)'}")
        print(f"  {r['description'][:150]}...")


if __name__ == "__main__":
    main()
