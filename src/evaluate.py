"""
evaluate.py

Runs a fixed set of queries through the pipeline and reports:
  - validity rate        (a valid layout was produced within 3 attempts)
  - constraint rate      (requested bedroom/bathroom counts and balcony/garden present)
  - average attempts

By default it compares k=3 reference layouts against k=0 (no retrieval),
which answers "does retrieval actually help?".

Usage (from the project root, venv active):
    python src/evaluate.py                      # all queries, k=3 vs k=0
    python src/evaluate.py --n 6                # quick smoke test on 6 queries
    python src/evaluate.py --modes 3            # only k=3
    python src/evaluate.py --model openai/gpt-oss-20b
"""
import argparse
import csv
import re
import time
from pathlib import Path

from generate import generate_with_stats, GenerationFailed, DEFAULT_MODEL

ROOT = Path(__file__).resolve().parent.parent
NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}

QUERIES = [
    "1 bedroom studio with open living area",
    "1 bedroom apartment with balcony",
    "2 bedroom compact apartment with balcony",
    "2 bedroom apartment with 1 bathroom",
    "2 bedroom apartment with 2 bathrooms",
    "2 bedroom plan with kitchen near entrance",
    "3 bedroom plan with kitchen near entrance",
    "3 bedroom apartment with 2 bathrooms",
    "3 bedroom house with balcony",
    "3 bedroom plan with 1 bathroom and a garden",
    "3 bedroom family home with large living room",
    "4 bedroom house with 2 bathrooms and a garden",
    "4 bedroom house with 3 bathrooms",
    "4 bedroom plan with balcony",
    "five bedroom house with 3 bathrooms",
    "two bedroom flat with garden",
    "one bedroom flat with 1 bathroom and balcony",
    "3 bedroom plan with 2 bathrooms and balcony",
    "2 bedroom house with garden and 2 bathrooms",
    "4 bedroom apartment with 2 bathrooms and balcony",
]


def count_type(rooms, word):
    return sum(1 for r in rooms
               if word in str(r.get("type", "")).lower()
               or word in str(r.get("name", "")).lower())


def parse_count(query, word):
    q = query.lower()
    m = re.search(rf"(\d+)\s*[- ]?\s*{word}", q)
    if m:
        return int(m.group(1))
    for w, n in NUM_WORDS.items():
        if re.search(rf"\b{w}\s*[- ]?\s*{word}", q):
            return n
    return None


def check_constraints(query, plan):
    """Return list of (label, passed). Counts and features only, not adjacency."""
    rooms = plan.get("rooms", [])
    checks = []
    for word, label in (("bed", "bedroom"), ("bath", "bathroom")):
        want = parse_count(query, word)
        if want is not None:
            checks.append((f"{want} {label}", count_type(rooms, label) == want))
    for feat in ("balcony", "garden"):
        if feat in query.lower():
            checks.append((feat, count_type(rooms, feat) > 0))
    return checks


def run_one(query, k, model):
    t0 = time.time()
    try:
        layout, attempts = generate_with_stats(query, k, model)
    except GenerationFailed as e:
        return dict(valid=False, constraints_ok=False, attempts=e.attempts,
                    seconds=round(time.time() - t0, 1), note="validation failed")
    except Exception as e:  # API error, rate limit, etc.
        return dict(valid=False, constraints_ok=False, attempts=0,
                    seconds=round(time.time() - t0, 1), note=f"error: {str(e)[:80]}")
    checks = check_constraints(query, layout)
    ok = all(p for _, p in checks) if checks else True
    failed = ", ".join(l for l, p in checks if not p)
    return dict(valid=True, constraints_ok=ok, attempts=attempts,
                seconds=round(time.time() - t0, 1), note=failed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=len(QUERIES), help="number of queries to run")
    ap.add_argument("--modes", type=int, nargs="+", default=[3, 0],
                    help="k values to compare (0 = no references)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval" / "results.csv"))
    args = ap.parse_args()

    queries = QUERIES[: args.n]
    rows = []
    for k in args.modes:
        for i, q in enumerate(queries, 1):
            print(f"\n=== k={k}  [{i}/{len(queries)}]  {q}", flush=True)
            res = run_one(q, k, args.model)
            rows.append(dict(k=k, query=q, **res))
            print(f"    -> valid={res['valid']} constraints_ok={res['constraints_ok']} "
                  f"attempts={res['attempts']} {res['note']}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n" + "=" * 62)
    print(f"{'k':>3} | {'runs':>4} | {'valid %':>8} | {'constraints %':>13} | {'avg attempts':>12}")
    print("-" * 62)
    for k in args.modes:
        sub = [r for r in rows if r["k"] == k]
        n = len(sub)
        valid = sum(r["valid"] for r in sub)
        cons = sum(r["valid"] and r["constraints_ok"] for r in sub)
        got = [r["attempts"] for r in sub if r["valid"]]
        avg = sum(got) / len(got) if got else float("nan")
        print(f"{k:>3} | {n:>4} | {100*valid/n:>7.0f}% | {100*cons/n:>12.0f}% | {avg:>12.2f}")
    print(f"\nPer-query results saved to {out}")


if __name__ == "__main__":
    main()
