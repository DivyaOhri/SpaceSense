"""
evaluate.py

Runs fixed queries through the pipeline and reports, per mode:
  - geometric validity  (a geometrically valid layout was produced)
  - constraints met     (counts, balcony/garden, "A near B" satisfied in the final layout)
  - average attempts
API errors (rate limits etc.) are reported separately and NOT counted as failures.

Usage (project root, venv active):
    python src/evaluate.py --n 3 --modes 3                    # smoke test
    python src/evaluate.py --out outputs/eval/after.csv       # full run, k=3 vs k=0
    python src/evaluate.py --resume --out outputs/eval/after.csv   # continue after a stop
    python src/evaluate.py --model openai/gpt-oss-20b         # different model (separate quota)
"""
import argparse
import csv
import time
from pathlib import Path

from constraints import check_query_constraints
from generate import DEFAULT_MODEL, DailyLimitReached, GenerationFailed, generate_with_stats

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["k", "query", "valid", "constraints_ok", "attempts", "api_error", "seconds", "note"]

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
        return dict(valid=False, constraints_ok=False, attempts=e.attempts, api_error=False,
                    seconds=round(time.time() - t0, 1), note="no valid layout")
    except DailyLimitReached:
        raise
    except Exception as e:
        return dict(valid=False, constraints_ok=False, attempts=0, api_error=True,
                    seconds=round(time.time() - t0, 1), note=f"error: {str(e)[:300]}")
    issues = check_query_constraints(query, res["layout"])  # measured identically in every mode
    pruned = [i for i in res["issues"] if "removed" in i]
    return dict(valid=True, constraints_ok=not issues, attempts=res["attempts"], api_error=False,
                seconds=round(time.time() - t0, 1), note=" | ".join(issues + pruned)[:300])


def save(rows, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def summarize(rows, modes):
    print("\n" + "=" * 78)
    print(f"{'k':>3} | {'counted':>7} | {'api err':>7} | {'valid %':>8} | {'constraints met %':>17} | {'avg attempts':>12}")
    print("-" * 78)
    for k in modes:
        sub = [r for r in rows if r["k"] == k]
        counted = [r for r in sub if not r["api_error"]]
        errs = len(sub) - len(counted)
        n = len(counted)
        if n == 0:
            print(f"{k:>3} | {0:>7} | {errs:>7} | {'-':>8} | {'-':>17} | {'-':>12}")
            continue
        valid = sum(r["valid"] for r in counted)
        met = sum(r["valid"] and r["constraints_ok"] for r in counted)
        got = [r["attempts"] for r in counted if r["valid"]]
        avg = sum(got) / len(got) if got else float("nan")
        print(f"{k:>3} | {n:>7} | {errs:>7} | {100*valid/n:>7.0f}% | {100*met/n:>16.0f}% | {avg:>12.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=len(QUERIES))
    ap.add_argument("--modes", type=int, nargs="+", default=[3, 0], help="k values (0 = no references)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--no-semantic", action="store_true")
    ap.add_argument("--pause", type=float, default=8, help="seconds to wait between queries")
    ap.add_argument("--resume", action="store_true", help="skip queries already done in --out")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "eval" / "results.csv"))
    args = ap.parse_args()

    out = Path(args.out)
    rows = []
    if args.resume and out.exists():
        with open(out, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append(dict(k=int(r["k"]), query=r["query"], valid=r["valid"] == "True",
                                 constraints_ok=r["constraints_ok"] == "True",
                                 attempts=int(r["attempts"]), api_error=r["api_error"] == "True",
                                 seconds=r["seconds"], note=r["note"]))
        rows = [r for r in rows if not r["api_error"]]  # redo the ones that hit API errors
        print(f"Resuming: {len(rows)} finished runs loaded from {out}")
    done = {(r["k"], r["query"]) for r in rows}

    queries = QUERIES[: args.n]
    try:
        for k in args.modes:
            for i, q in enumerate(queries, 1):
                if (k, q) in done:
                    continue
                print(f"\n=== k={k}  [{i}/{len(queries)}]  {q}", flush=True)
                res = run_one(q, k, args.model, not args.no_semantic)
                rows.append(dict(k=k, query=q, **res))
                save(rows, out)
                print(f"    -> valid={res['valid']} constraints_ok={res['constraints_ok']} "
                      f"attempts={res['attempts']} {res['note']}", flush=True)
                time.sleep(args.pause)
    except DailyLimitReached as e:
        print(f"\nDAILY TOKEN LIMIT REACHED - stopping. Progress is saved; re-run with --resume later.\n{str(e)[:300]}")
    except KeyboardInterrupt:
        print("\nStopped by you. Progress is saved; re-run with --resume to continue.")

    if rows:
        save(rows, out)
        summarize(rows, args.modes)
        print(f"\nPer-query results saved to {out}")


if __name__ == "__main__":
    main()
