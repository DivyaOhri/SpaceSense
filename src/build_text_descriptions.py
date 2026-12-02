"""
build_text_descriptions.py

Converts each layout JSON (from convert_to_json.py) into a rich natural-language
description used as the text we embed for retrieval.

The description includes:
  - room inventory (counts/types)
  - relative room size (small/medium/large, computed per room TYPE across the
    whole dataset, not raw area numbers — raw areas are in ResPlan's native
    unit and not meaningful on their own)
  - spatial position of each room within the plot (top/bottom/left/right/center)
  - adjacency phrased as natural relationships (door/wall/window)
  - front door context

Usage:
    python src/build_text_descriptions.py
"""
import json
from pathlib import Path
from collections import defaultdict

IN_DIR = Path("data/processed/layouts_json")
OUT_DIR = Path("data/processed/layouts_text")

ADJ_PHRASES = {
    "via_door": "is connected via a door to",
    "direct": "is directly connected to",
    "adjacency": "shares a wall with",
    "via_window": "shares a window opening with",
}

# singular label, plural label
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
    """Turn 'front_door' -> 'front entrance', 'balcony' -> 'balcony'/'balconies', etc."""
    singular, plural_form = ROOM_LABELS.get(room_type, (room_type.replace("_", " "), room_type.replace("_", " ") + "s"))
    return plural_form if plural else singular


def compute_size_thresholds(all_plans: list) -> dict:
    """
    For each room type, compute area terciles (33rd/66th percentile) across
    the WHOLE dataset, so 'small'/'medium'/'large' is relative to that type,
    not an arbitrary global cutoff.
    """
    areas_by_type = defaultdict(list)
    for plan in all_plans:
        for room in plan["rooms"]:
            areas_by_type[room["type"]].append(room["area"])

    thresholds = {}
    for rtype, areas in areas_by_type.items():
        areas_sorted = sorted(areas)
        n = len(areas_sorted)
        if n < 3:
            thresholds[rtype] = None  # not enough samples to bucket meaningfully
            continue
        low = areas_sorted[n // 3]
        high = areas_sorted[(2 * n) // 3]
        thresholds[rtype] = (low, high)
    return thresholds


def size_word(area: float, rtype: str, thresholds: dict) -> str:
    bounds = thresholds.get(rtype)
    if bounds is None:
        return ""  # skip size descriptor if we don't have enough data for this type
    low, high = bounds
    if area <= low:
        return "compact "
    elif area >= high:
        return "spacious "
    return ""  # medium rooms get no adjective — keeps text from being cluttered


def position_phrase(bbox, plot_bounds) -> str:
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    pw, ph = plot_bounds["width"], plot_bounds["height"]

    if cx < pw / 3:
        h_pos = "left"
    elif cx > 2 * pw / 3:
        h_pos = "right"
    else:
        h_pos = "center"

    if cy < ph / 3:
        v_pos = "top"
    elif cy > 2 * ph / 3:
        v_pos = "bottom"
    else:
        v_pos = "middle"

    if v_pos == "middle" and h_pos == "center":
        return "in the center of the plot"
    if v_pos == "middle":
        return f"on the {h_pos} side"
    if h_pos == "center":
        return f"along the {v_pos}"
    return f"in the {v_pos}-{h_pos}"


def describe_plan(plan: dict, thresholds: dict) -> str:
    rooms = plan["rooms"]
    id_to_room = {r["id"]: r for r in rooms}

    counts = defaultdict(int)
    for r in rooms:
        counts[r["type"]] += 1
    inventory_parts = [f"{v} {room_label(k, plural=(v > 1))}" for k, v in counts.items()]
    inventory_line = f"This is a {len(rooms)}-room floor plan with " + ", ".join(inventory_parts) + "."

    type_running_count = defaultdict(int)
    room_display_name = {}
    room_lines = []
    for r in rooms:
        if r["type"] == "front_door":
            continue
        type_running_count[r["type"]] += 1
        idx = type_running_count[r["type"]]
        base_label = room_label(r["type"])
        display_name = f"{base_label} {idx}" if counts[r["type"]] > 1 else base_label
        room_display_name[r["id"]] = display_name

        size = size_word(r["area"], r["type"], thresholds)
        pos = position_phrase(r["bbox"], plan["plot_bounds"])
        room_lines.append(f"The {size}{display_name} is {pos}.")

    adj_lines = []
    front_door_id = next((r["id"] for r in rooms if r["type"] == "front_door"), None)
    for a, b, kind in plan["adjacency"]:
        if a == front_door_id or b == front_door_id:
            continue
        phrase = ADJ_PHRASES.get(kind, "is near")
        name_a = room_display_name.get(a, room_label(id_to_room[a]["type"]))
        name_b = room_display_name.get(b, room_label(id_to_room[b]["type"]))
        adj_lines.append(f"The {name_a} {phrase} the {name_b}.")

    door_lines = []
    if front_door_id is not None:
        connected = [id_to_room[b if a == front_door_id else a]
                     for a, b, _ in plan["adjacency"] if a == front_door_id or b == front_door_id]
        if connected:
            names = ", ".join(room_display_name.get(r["id"], room_label(r["type"])) for r in connected)
            door_lines.append(f"The front entrance opens directly into the {names}.")

    return " ".join([inventory_line] + room_lines + adj_lines + door_lines)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = list(IN_DIR.glob("*.json"))
    print(f"Loading {len(files)} plans to compute size thresholds ...")

    all_plans = [json.loads(f.read_text()) for f in files]
    thresholds = compute_size_thresholds(all_plans)

    print(f"Describing {len(all_plans)} plans ...")
    for f, plan in zip(files, all_plans):
        text = describe_plan(plan, thresholds)
        (OUT_DIR / f"{plan['plan_id']}.txt").write_text(text)

    print("Done.")


if __name__ == "__main__":
    main()