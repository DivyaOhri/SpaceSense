"""
generate.py

Given user constraints + retrieved reference layouts, prompts an LLM to produce a
new layout in our JSON schema, with a repair loop:
  1. geometric validation (validate.py)
  2. query-aware validation (constraints.py): counts, balcony/garden, "A near B"
Failures are sent back with the model's own previous answer.

Usage:
    python src/generate.py --query "3 bedroom plan, kitchen near entrance" --k 3
    python src/generate.py --query "..." --k 0              # no references (ablation)
    python src/generate.py --query "..." --no-semantic      # geometric checks only
    python src/generate.py --query "..." --model openai/gpt-oss-20b
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import openai
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # project root

from constraints import check_query_constraints
from retrieval import retrieve
from validate import normalize_layout, prune_adjacency, validate_layout

MAX_RETRIES = 3
DEFAULT_MODEL = os.environ.get("SPACESENSE_MODEL", "openai/gpt-oss-20b")
DEFAULT_TEMPERATURE = 0.2
DEFAULT_REASONING = "low"  # gpt-oss only: low | medium | high (less reasoning = fewer tokens)
MAX_ERRORS_SHOWN = 8

PROMPT_TEMPLATE = """You are a floor plan designer. Given the constraints and
reference examples below, generate a NEW floor plan as JSON matching this schema:

{{"plan_id": "generated", "rooms": [{{"id": 0, "type": "bedroom", "bbox": [x, y, w, h], "area": 0}}, ...], "adjacency": [[id_a, id_b, "via_door"], ...], "plot_bounds": {{"width": 0, "height": 0}}}}

Rules:
- Satisfy the constraints EXACTLY (e.g. if 3 bedrooms are requested, include exactly 3 bedroom rooms).
- Room "type" must be one of: living, kitchen, bedroom, bathroom, balcony, garden, parking, pool, inner, front_door (use front_door for the entrance).
- All bbox coordinates must be within [0, 0] to plot_bounds width/height.
- Rooms must not overlap, and "area" must equal bbox width * height.
- Every adjacency pair must be rooms whose boxes actually touch along a shared wall (no gaps).
- adjacency "type" must be one of: via_door, direct, adjacency, via_window.

Constraints: {query}

Reference layouts (for style/structure inspiration only — do not copy room counts from these):
{references}

Respond with ONLY the JSON object, no markdown fences, no other text.
"""


class GenerationFailed(RuntimeError):
    """Raised when no geometrically valid layout is produced within MAX_RETRIES attempts."""

    def __init__(self, message, attempts):
        super().__init__(message)
        self.attempts = attempts


class DailyLimitReached(RuntimeError):
    """Groq daily token quota exhausted; waiting a few seconds will not help."""


def _retry_after(msg: str):
    m = re.search(r"try again in\s*(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:([\d.]+)s)?\s*(?:([\d.]+)ms)?", msg)
    if not m or not any(m.groups()):
        return None
    h, mi, s, ms = m.groups()
    return int(h or 0) * 3600 + int(mi or 0) * 60 + float(s or 0) + float(ms or 0) / 1000


def _chat(client, **kwargs):
    """chat.completions.create with automatic wait-and-retry on per-minute rate limits."""
    for _ in range(6):
        try:
            return client.chat.completions.create(**kwargs)
        except openai.RateLimitError as e:
            msg = str(e)
            low = msg.lower()
            if "per day" in low or "(tpd)" in low:
                raise DailyLimitReached(msg)
            wait = _retry_after(msg)
            if wait is not None and wait > 180:
                raise DailyLimitReached(msg)
            wait = min((wait or 10) + 1, 180)
            print(f"  Rate limited; waiting {wait:.0f}s ...", flush=True)
            time.sleep(wait)
    return client.chat.completions.create(**kwargs)


def _create(client, model, messages, temperature, reasoning):
    kwargs = dict(model=model, max_tokens=4000, temperature=temperature, messages=messages)
    if reasoning and "gpt-oss" in model:
        kwargs["extra_body"] = {"reasoning_effort": reasoning}
    try:
        return _chat(client, **kwargs)
    except openai.BadRequestError:
        if "extra_body" in kwargs:  # model/API rejected reasoning_effort: retry without it
            kwargs.pop("extra_body")
            return _chat(client, **kwargs)
        raise


def get_client() -> OpenAI:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY is not set. Add it to .env in the project root.")
    return OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")


def build_prompt(query: str, references: list) -> str:
    ref_text = "\n".join(json.dumps(r["layout"]) for r in references) or "(none provided)"
    return PROMPT_TEMPLATE.format(query=query, references=ref_text)


def extract_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start:end + 1]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("top-level JSON must be an object")
    return data


def _short(errors: list) -> list:
    if len(errors) <= MAX_ERRORS_SHOWN:
        return errors
    return errors[:MAX_ERRORS_SHOWN] + [f"... and {len(errors) - MAX_ERRORS_SHOWN} more"]


def generate_with_stats(query: str, k: int = 3, model: str = DEFAULT_MODEL,
                        temperature: float = DEFAULT_TEMPERATURE, semantic: bool = True,
                        reasoning: str = DEFAULT_REASONING) -> dict:
    """Return {"layout", "attempts", "issues"}; issues = unmet query constraints (may be empty)."""
    client = get_client()
    references = retrieve(query, k) if k > 0 else []
    messages = [{"role": "user", "content": build_prompt(query, references)}]
    best = None  # geometrically valid layout with the fewest unmet constraints
    adjacency_only = None  # last layout whose ONLY problem was non-touching adjacency links

    for attempt in range(1, MAX_RETRIES + 1):
        print(f"Attempt {attempt}/{MAX_RETRIES} ...", flush=True)
        response = _create(client, model, messages, temperature, reasoning)
        if response.choices[0].finish_reason == "length":
            print("  Output hit max_tokens and was cut off.")
        raw_text = response.choices[0].message.content or ""
        if raw_text.strip():
            messages.append({"role": "assistant", "content": raw_text})

        try:
            layout = extract_json(raw_text)
        except ValueError as e:
            print(f"  Invalid JSON: {e}")
            messages.append({"role": "user", "content":
                f"Your last response was not valid JSON ({e}). Respond with ONLY the corrected JSON object, compact, with no extra whitespace."})
            continue

        normalize_layout(layout)
        errors = validate_layout(layout)
        if errors:
            if all("do not share a wall" in e for e in errors):
                adjacency_only = layout
            print(f"  Validation errors: {_short(errors)}")
            messages.append({"role": "user", "content":
                f"Your last layout had these problems: {_short(errors)}. Fix them and respond with ONLY the corrected JSON object."})
            continue

        issues = check_query_constraints(query, layout) if semantic else []
        if best is None or len(issues) < len(best[1]):
            best = (layout, issues, attempt)
        if not issues:
            print("  Valid layout generated.")
            return {"layout": layout, "attempts": attempt, "issues": []}

        print(f"  Constraint issues: {issues}")
        messages.append({"role": "user", "content":
            f"The layout is geometrically valid but does not satisfy the request: {issues} "
            "Fix this and respond with ONLY the corrected JSON object."})

    if best:
        print("  Returning the best valid layout; unmet constraints remain.")
        return {"layout": best[0], "attempts": MAX_RETRIES, "issues": best[1]}
    if adjacency_only is not None:
        removed = prune_adjacency(adjacency_only)
        if not validate_layout(adjacency_only):
            issues = check_query_constraints(query, adjacency_only) if semantic else []
            note = f"{len(removed)} adjacency link(s) removed because the rooms do not touch"
            print(f"  Repaired by pruning: {note}")
            return {"layout": adjacency_only, "attempts": MAX_RETRIES, "issues": [note] + issues}
    raise GenerationFailed(f"Failed to generate valid layout after {MAX_RETRIES} attempts", MAX_RETRIES)


def generate_layout(query: str, k: int = 3, model: str = DEFAULT_MODEL,
                    temperature: float = DEFAULT_TEMPERATURE, semantic: bool = True,
                    reasoning: str = DEFAULT_REASONING):
    return generate_with_stats(query, k, model, temperature, semantic, reasoning)["layout"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--out", default="outputs/generated.json")
    parser.add_argument("--k", type=int, default=3, help="reference layouts (0 = none)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--reasoning", default=DEFAULT_REASONING, choices=["low", "medium", "high"],
                        help="reasoning effort for gpt-oss models")
    parser.add_argument("--no-semantic", action="store_true", help="skip query-aware constraint checks")
    args = parser.parse_args()

    result = generate_with_stats(args.query, args.k, args.model, args.temperature,
                                 not args.no_semantic, args.reasoning)
    print(json.dumps(result["layout"], indent=2))
    if result["issues"]:
        print(f"\nWARNING - unmet constraints: {result['issues']}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result["layout"], f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
