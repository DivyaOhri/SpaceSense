"""
check_tokens.py

Measures how many tokens each text description uses versus the embedding
model's input limit. Text beyond the limit is silently ignored when embedding.

Usage:  python src/check_tokens.py
"""
from pathlib import Path

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
TEXT_DIR = ROOT / "data" / "processed" / "layouts_text"

model = SentenceTransformer("all-MiniLM-L6-v2")
limit = model.max_seq_length
files = sorted(TEXT_DIR.glob("*.txt"))
lens = [len(model.tokenizer(f.read_text())["input_ids"]) for f in files]

over = [n for n in lens if n > limit]
print(f"Model limit: {limit} tokens | plans: {len(lens)}")
print(f"min {min(lens)} | mean {sum(lens)/len(lens):.0f} | max {max(lens)}")
print(f"Plans over the limit: {len(over)} ({100*len(over)/len(lens):.0f}%)")
worst = max(zip(lens, files))
ids = model.tokenizer(worst[1].read_text())["input_ids"][limit:]
print(f"\nLongest: {worst[1].name} ({worst[0]} tokens). Text that gets cut off starts with:")
print("  ..." + model.tokenizer.decode(ids)[:200])
