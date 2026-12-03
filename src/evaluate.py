"""
evaluate.py

Runs fixed queries through the pipeline and reports, per mode:
  - geometric validity  (a geometrically valid layout was produced)
  - constraints met     (counts, balcony/garden, "A near B" all satisfied in the final layout)
  - average attempts

Default compares k=3 reference layouts against k=0 (no retrieval): does retrieval help?

Usage (project root, venv active):
    python src/evaluate.py --n 3 --modes 3        # smoke test
    python src/evaluate.py                        # full run, k=3 vs k=0
    python src/evaluate.py --no-semantic          # geometric checks only (before/after comparison)
"""
import argparse
import csv
import time
from pathlib import Path

from constraints import check_query_constraints
from generate import DEFAULT_MODEL, GenerationFailed, generate_with_stats

ROOT = Path(__file__).resolve().parent.parent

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


def run_one(query, k, model, semantic):
    t0 = time.time()
    try:
        res = generate_with_stats(query, k, model, semantic=semantic)
    except GenerationFailed as e:
        return dict(valid=False, constraints_ok=False, attempts=e.attempts,
                    seconds=round(time.time() - t0, 1), note="no valid layout")
    except Exception as e:  # API error, rate limit, ...
        return dict(valid=False, constraints_ok=False, attempts=0,
                    seconds=round(time.time() - t0, 1), note=f"error: {str(e)[:80]}")
    issues = check_query_constraints(query, res["layout"])  # always measured the same way
    return dict(valid=True, constraints_ok=not issues, attempts=res["attempts"],
                seconds=round(time.time() - t0, 1), note=" | ".join(issues + [i for i in res["issues"] if "removed" in i])[:160])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=len(QUERIES))
    ap.add_argument("--modes", type=int, nargs="+", default=[3, 0], help="k values (0 = no references)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--no-semantic", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval" / "results.csv"))
    args = ap.parse_args()

    queries = QUERIES[: args.n]
    rows = []
    for k in args.modes:
        for i, q in enumerate(queries, 1):
            print(f"\n=== k={k}  [{i}/{len(queries)}]  {q}", flush=True)
            res = run_one(q, k, args.model, not args.no_semantic)
            rows.append(dict(k=k, query=q, **res))
            print(f"    -> valid={res['valid']} constraints_ok={res['constraints_ok']} "
                  f"attempts={res['attempts']} {res['note']}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n" + "=" * 66)
    print(f"{'k':>3} | {'runs':>4} | {'valid %':>8} | {'constraints met %':>17} | {'avg attempts':>12}")
    print("-" * 66)
    for k in args.modes:
        sub = [r for r in rows if r["k"] == k]
        n = len(sub)
        valid = sum(r["valid"] for r in sub)
        met = sum(r["valid"] and r["constraints_ok"] for r in sub)
        got = [r["attempts"] for r in sub if r["valid"]]
        avg = sum(got) / len(got) if got else float("nan")
        print(f"{k:>3} | {n:>4} | {100*valid/n:>7.0f}% | {100*met/n:>16.0f}% | {avg:>12.2f}")
    print(f"\nPer-query results saved to {out}")


if __name__ == "__main__":
    main()
