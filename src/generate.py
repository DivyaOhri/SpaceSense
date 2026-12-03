"""
generate.py

Given user constraints + retrieved reference layouts, prompts an LLM to
produce a new layout in our JSON schema, with a reprompt-on-failure loop.

Usage:
    python src/generate.py --query "3 bedroom plan, kitchen near entrance" --k 3
    python src/generate.py --query "..." --k 0                  # no references (ablation)
    python src/generate.py --query "..." --model openai/gpt-oss-20b
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")  # project root

from retrieval import retrieve
from validate import validate_layout

MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_TEMPERATURE = 0.2

PROMPT_TEMPLATE = """You are a floor plan designer. Given the constraints and
reference examples below, generate a NEW floor plan as JSON matching this schema:

{{"plan_id": "generated", "rooms": [{{"id": 0, "type": "bedroom", "bbox": [x, y, w, h], "area": 0}}, ...], "adjacency": [[id_a, id_b, "via_door"], ...], "plot_bounds": {{"width": 0, "height": 0}}}}

Rules:
- Satisfy the constraints EXACTLY (e.g. if 3 bedrooms are requested, include exactly 3 bedroom rooms).
- All bbox coordinates must be within [0, 0] to plot_bounds width/height.
- Rooms must not overlap.
- "area" must equal bbox width * height.
- adjacency "type" must be one of: via_door, direct, adjacency, via_window.

Constraints: {query}

Reference layouts (for style/structure inspiration only — do not copy room counts from these):
{references}

Respond with ONLY the JSON object, no markdown fences, no other text.
"""


class GenerationFailed(RuntimeError):
    """Raised when no valid layout is produced within MAX_RETRIES attempts."""

    def __init__(self, message, attempts):
        super().__init__(message)
        self.attempts = attempts


def get_client() -> OpenAI:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        sys.exit("GROQ_API_KEY is not set. Add it to .env in the project root.")
    return OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")


def build_prompt(query: str, references: list) -> str:
    ref_text = "\n".join(json.dumps(r["layout"]) for r in references) or "(none provided)"
    return PROMPT_TEMPLATE.format(query=query, references=ref_text)


def extract_json(text: str) -> dict:
    # Strip markdown fences if the model adds them anyway
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    return json.loads(text)


def generate_with_stats(query: str, k: int = 3, model: str = DEFAULT_MODEL,
                        temperature: float = DEFAULT_TEMPERATURE):
    """Return (layout, attempts_used). Raises GenerationFailed after MAX_RETRIES."""
    client = get_client()
    references = retrieve(query, k) if k > 0 else []
    messages = [{"role": "user", "content": build_prompt(query, references)}]

    for attempt in range(1, MAX_RETRIES + 1):
        print(f"Attempt {attempt}/{MAX_RETRIES} ...", flush=True)
        response = client.chat.completions.create(
            model=model,
            max_tokens=4000,  # reasoning tokens count toward this limit
            temperature=temperature,
            messages=messages,
        )
        raw_text = response.choices[0].message.content or ""

        # Keep the model's own answer in the conversation so it can see what to fix
        if raw_text.strip():
            messages.append({"role": "assistant", "content": raw_text})

        try:
            layout = extract_json(raw_text)
        except json.JSONDecodeError as e:
            print(f"  Invalid JSON: {e}")
            messages.append({"role": "user", "content":
                f"Your last response was not valid JSON ({e}). Respond with ONLY the corrected JSON object."})
            continue

        errors = validate_layout(layout)
        if not errors:
            print("  Valid layout generated.")
            return layout, attempt

        print(f"  Validation errors: {errors}")
        messages.append({"role": "user", "content":
            f"Your last layout had these issues: {errors}. Fix them and respond with ONLY the corrected JSON object."})

    raise GenerationFailed(
        f"Failed to generate valid layout after {MAX_RETRIES} attempts", MAX_RETRIES)


def generate_layout(query: str, k: int = 3, model: str = DEFAULT_MODEL,
                    temperature: float = DEFAULT_TEMPERATURE):
    layout, _ = generate_with_stats(query, k, model, temperature)
    return layout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--out", default="outputs/generated.json")
    parser.add_argument("--k", type=int, default=3, help="reference layouts (0 = none)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    args = parser.parse_args()

    layout = generate_layout(args.query, args.k, args.model, args.temperature)
    print(json.dumps(layout, indent=2))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(layout, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
