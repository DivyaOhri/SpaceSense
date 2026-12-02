# SpaceSense — GenAI Floor Plan Generator

LLM-guided floor plan generation with vector-DB retrieval, built on the ResPlan dataset.

## Setup
    python -m venv venv
    source venv/bin/activate        # or venv\Scripts\activate on Windows
    pip install -r requirements.txt

## Data
Download ResPlan.zip from https://github.com/m-agour/ResPlan, unzip it,
and place `ResPlan.pkl` in `data/raw/`. Clone the ResPlan repo itself into
`external/ResPlan/` (needed for `resplan_utils.py`).

## Pipeline
    python src/convert_to_json.py --limit 500        # Day 1-5
    python src/build_text_descriptions.py             # Week 2
    python src/build_embeddings.py                    # Week 2
    python src/retrieval.py --query "..."              # Week 3
    python src/generate.py --query "..."                # Week 4-5
    python src/render.py --plan output.json              # Week 5-6