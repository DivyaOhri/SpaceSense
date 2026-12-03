# SpaceSense — GenAI Floor Plan Generator

LLM-guided floor plan generation with vector-DB retrieval, built on the
ResPlan dataset, for CSU2217 (Generative AI with Vector Databases).

## Setup
    python -m venv venv
    venv\Scripts\Activate.ps1
    pip install -r requirements.txt

## API Key
Uses Groq (not Anthropic/OpenAI) for generation. Set per terminal session:
    $env:GROQ_API_KEY = "your-key-here"

## Data
ResPlan dataset already processed: 500 sample plans in
data/processed/layouts_json/ and layouts_text/, embedded in
data/processed/chroma_db/. To regenerate from scratch, clone
https://github.com/m-agour/ResPlan into external/ResPlan/, place
ResPlan.pkl in data/raw/, then run the pipeline below in order.

## Pipeline
    python src/convert_to_json.py --limit 500
    python src/build_text_descriptions.py
    python src/build_embeddings.py
    python src/retrieval.py --query "your constraints here"
    python src/generate.py --query "your constraints here" --out outputs/generated.json
    python src/render.py --plan outputs/generated.json --out outputs/schematics/plan.png

## Run the pipeline
    python src/build_text_descriptions.py
    python src/build_embeddings.py
    python src/generate.py --query "3 bedroom plan with kitchen near entrance" --k 3
    python src/render.py --plan outputs/generated.json --out outputs/schematics/plan1.png


## Status
Full pipeline complete and tested end-to-end (data prep → retrieval →
LLM generation → validation → rendering). See report for architecture
details, results, and known limitations.

## Interactive UI
pip install streamlit plotly python-dotenv
streamlit run app.py
Create a `.env` file in the project root containing one line: GROQ_API_KEY=your_key

## Evaluation
python src/evaluate.py --n 8 --out outputs/eval/after.csv