"""
build_text_descriptions.py

Converts each layout JSON (from convert_to_json.py) into a compact natural-language
description used as the text we embed for retrieval.

v2: descriptions are written to fit the embedding model's input limit (256 tokens)
instead of being silently cut off. Order of content, most important first:
  1. room inventory   2. front-entrance context   3. room sizes + positions
  4. connections (added one by one while the token budget allows)

Relative size is per room TYPE (terciles across the dataset), not raw area.

Usage:
    python src/build_text_descriptions.py
"""
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "data" / "processed" / "layouts_json"
OUT_DIR = ROOT / "data" / "processed" / "layouts_text"
TOKEN_BUDGET = 250  # model limit is 256, leave a little room for special tokens

KIND_WORD = {"via_door": "door", "direct": "direct", "adjacency": "wall", "via_window": "window"}

ROOM_LABELS = {
    "living": ("living room", "living rooms"),
    "kitchen": ("kitchen", "kitchens"),
    "bedroom": ("bedroom", "bedrooms"),
    "bathroom": ("bathroom", "bathrooms"),
    "balcony": ("balcony", "balconies"),
    "garden": ("garden", "gardens"),
    "parking": ("parking area", "parking areas"),
    "pool": ("pool", "pools"),
    "inner": ("inner room", "inner rooms"),
    "front_door": ("front entrance", "front entrances"),
}


def room_label(room_type: str, plural: bool = False) -> str:
    singular, plural_form = ROOM_LABELS.get(
        room_type, (room_type.replace("_", " "), room_type.replace("_", " ") + "s"))
    return plural_form if plural else singular


def get_token_counter():
    try:
        from sentence_transformers import SentenceTransformer
        tok = SentenceTransformer("all-MiniLM-L6-v2").tokenizer
        return lambda text: len(tok(text)["input_ids"])
    except Exception:
        print("  (tokenizer unavailable, using a rough word-based estimate)")
        return lambda text: int(len(text.split()) * 1.5)


def compute_size_thresholds(all_plans: list) -> dict:
    areas_by_type = defaultdict(list)
    for plan in all_plans:
        for room in plan["rooms"]:
            areas_by_type[room["type"]].append(room["area"])
    thresholds = {}
    for rtype, areas in areas_by_type.items():
        areas_sorted = sorted(areas)
        n = len(areas_sorted)
        if n < 3:
            thresholds[rtype] = None
            continue
        thresholds[rtype] = (areas_sorted[n // 3], areas_sorted[(2 * n) // 3])
    return thresholds


def size_word(area: float, rtype: str, thresholds: dict) -> str:
    bounds = thresholds.get(rtype)
    if bounds is None:
        return ""
    low, high = bounds
    if area <= low:
        return "compact "
    if area >= high:
        return "spacious "
    return ""


def position_phrase(bbox, plot_bounds) -> str:
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    pw, ph = plot_bounds["width"], plot_bounds["height"]
    h_pos = "left" if cx < pw / 3 else "right" if cx > 2 * pw / 3 else "center"
    v_pos = "top" if cy < ph / 3 else "bottom" if cy > 2 * ph / 3 else "middle"
    if v_pos == "middle" and h_pos == "center":
        return "in the center"
    if v_pos == "middle":
        return f"on the {h_pos}"
    if h_pos == "center":
        return f"along the {v_pos}"
    return f"in the {v_pos}-{h_pos}"


def describe_plan(plan: dict, thresholds: dict, count_tokens, budget: int = TOKEN_BUDGET):
    """Return (text, n_adjacency_dropped)."""
    rooms = plan["rooms"]
    id_to_room = {r["id"]: r for r in rooms}

    counts = defaultdict(int)
    for r in rooms:
        counts[r["type"]] += 1
    inventory = ", ".join(f"{v} {room_label(k, plural=(v > 1))}" for k, v in counts.items())
    inventory_line = f"{len(rooms)}-room floor plan with {inventory}."

    running, names, room_parts = defaultdict(int), {}, []
    for r in rooms:
        if r["type"] == "front_door":
            continue
        running[r["type"]] += 1
        base = room_label(r["type"])
        name = f"{base} {running[r['type']]}" if counts[r["type"]] > 1 else base
        names[r["id"]] = name
        room_parts.append(f"{size_word(r['area'], r['type'], thresholds)}{name} "
                          f"{position_phrase(r['bbox'], plan['plot_bounds'])}")
    rooms_line = "Layout: " + "; ".join(room_parts) + "."

    front_id = next((r["id"] for r in rooms if r["type"] == "front_door"), None)
    door_line = ""
    if front_id is not None:
        opens = [names.get(b if a == front_id else a) for a, b, _ in plan["adjacency"]
                 if front_id in (a, b)]
        opens = [o for o in opens if o]
        if opens:
            door_line = f"Front entrance opens into the {', '.join(opens)}."

    edges, seen = [], set()
    for a, b, kind in plan["adjacency"]:
        if front_id in (a, b) or a not in names or b not in names:
            continue
        pair = tuple(sorted((a, b)))
        if pair in seen:
            continue
        seen.add(pair)
        edges.append(f"{names[a]} - {names[b]} ({KIND_WORD.get(kind, 'near')})")

    base_text = " ".join(p for p in (inventory_line, door_line, rooms_line) if p)
    used = []
    for e in edges:
        candidate = base_text + " Connections: " + ", ".join(used + [e]) + "."
        if count_tokens(candidate) > budget:
            break
        used.append(e)
    text = base_text + (" Connections: " + ", ".join(used) + "." if used else "")
    return text, len(edges) - len(used)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(IN_DIR.glob("*.json"))
    print(f"Loading {len(files)} plans to compute size thresholds ...")
    all_plans = [json.loads(f.read_text()) for f in files]
    thresholds = compute_size_thresholds(all_plans)
    count_tokens = get_token_counter()

    print(f"Describing {len(all_plans)} plans ...")
    trimmed = over = 0
    for plan in all_plans:
        text, dropped = describe_plan(plan, thresholds, count_tokens)
        trimmed += dropped > 0
        over += count_tokens(text) > 256
        (OUT_DIR / f"{plan['plan_id']}.txt").write_text(text)
    print(f"Done. {trimmed} plans had some connections left out to fit the limit; "
          f"{over} plans still exceed 256 tokens.")


if __name__ == "__main__":
    main()
