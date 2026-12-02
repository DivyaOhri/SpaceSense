"""
generate.py

Given user constraints + retrieved reference layouts, prompts an LLM to
produce a new layout in our JSON schema, with a reprompt-on-failure loop.

Usage:
    python src/generate.py --query "3 bedroom plan, kitchen near entrance"
"""
import argparse
import json
import re

from retrieval import retrieve
from validate import validate_layout

import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1",
)
MAX_RETRIES = 3

PROMPT_TEMPLATE = """You are a floor plan designer. Given the constraints and
reference examples below, generate a NEW floor plan as JSON matching this schema:

{{"plan_id": "generated", "rooms": [{{"id": 0, "type": "bedroom", "bbox": [x, y, w, h], "area": 0}}, ...], "adjacency": [[id_a, id_b, "via_door"], ...], "plot_bounds": {{"width": 0, "height": 0}}}}

Rules:
- Satisfy the constraints EXACTLY (e.g. if 3 bedrooms are requested, include exactly 3 bedroom rooms).
- All bbox coordinates must be within [0, 0] to plot_bounds width/height.
- Rooms must not overlap.
- adjacency "type" must be one of: via_door, direct, adjacency, via_window.

Constraints: {query}

Reference layouts (for style/structure inspiration only — do not copy room counts from these):
{references}

Respond with ONLY the JSON object, no markdown fences, no other text.
"""


def build_prompt(query: str, references: list) -> str:
    ref_text = "\n".join(json.dumps(r["layout"]) for r in references)
    return PROMPT_TEMPLATE.format(query=query, references=ref_text)


def extract_json(text: str) -> dict:
    # Strip markdown fences if the model adds them anyway
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    return json.loads(text)


def generate_layout(query: str, k: int = 3):
    references = retrieve(query, k)
    prompt = build_prompt(query, references)

    for attempt in range(1, MAX_RETRIES + 1):
        print(f"Attempt {attempt}/{MAX_RETRIES} ...")
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )
        raw_text = response.choices[0].message.content

        try:
            layout = extract_json(raw_text)
        except json.JSONDecodeError as e:
            print(f"  Invalid JSON: {e}")
            prompt = f"{prompt}\n\nYour last response was not valid JSON ({e}). Respond with ONLY corrected JSON."
            continue

        errors = validate_layout(layout)
        if not errors:
            print("  Valid layout generated.")
            return layout

        print(f"  Validation errors: {errors}")
        prompt = f"{prompt}\n\nYour last layout had these issues: {errors}. Fix them and respond with ONLY corrected JSON."

    raise RuntimeError(f"Failed to generate valid layout after {MAX_RETRIES} attempts")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--out", default="outputs/generated.json")
    args = parser.parse_args()

    layout = generate_layout(args.query)
    print(json.dumps(layout, indent=2))

    with open(args.out, "w") as f:
        json.dump(layout, f, indent=2)
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()