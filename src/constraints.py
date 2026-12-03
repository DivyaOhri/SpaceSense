"""
constraints.py

Query-aware checks. Parses a natural-language request into counts, features and
"A near B" relations, then verifies a generated layout against them.
Also used by retrieval.py (metadata filters) and build_embeddings.py (room counts).
"""
import re
from collections import Counter

from validate import _valid_bbox, plot_dims, touch_tol, box_gap, touching

NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}

ALIASES = {
    "front_door": ["front door", "front entrance", "main entrance", "main door",
                   "entrance", "entryway", "entry", "foyer"],
    "living": ["living room", "living area", "living", "lounge"],
    "kitchen": ["kitchen"],
    "bedroom": ["master bedroom", "bedroom"],
    "bathroom": ["bathroom", "washroom", "toilet"],
    "balcony": ["balcony"],
    "garden": ["garden", "yard"],
    "dining": ["dining room", "dining area", "dining"],
    "parking": ["parking", "garage"],
}
_ALIAS_TO_TYPE = {a: t for t, als in ALIASES.items() for a in als}
_ALIAS_RE = "|".join(re.escape(a) for a in sorted(_ALIAS_TO_TYPE, key=len, reverse=True))
_REL = r"(?:near|next to|adjacent to|beside|close to|adjoining|attached to)"
_REL_RE = re.compile(rf"\b({_ALIAS_RE})\b\s+(?:is\s+|should be\s+)?{_REL}\s+(?:the\s+)?(?:a\s+)?({_ALIAS_RE})\b")
_ATTACHED_RE = re.compile(rf"\b({_ALIAS_RE})\b\s+with\s+(?:an?\s+)?(?:attached|adjoining|adjacent)\s+({_ALIAS_RE})\b")


def canonical(room: dict) -> str:
    t = str(room.get("type") or room.get("name") or "").lower().replace("_", " ")
    if "front" in t or "entr" in t or "foyer" in t:
        return "front_door"
    if "living" in t or "lounge" in t:
        return "living"
    if "bed" in t:
        return "bedroom"
    if "bath" in t or "toilet" in t or "wash" in t:
        return "bathroom"
    if "garage" in t:
        return "parking"
    for key in ("kitchen", "balcony", "garden", "dining", "parking"):
        if key in t:
            return key
    return t.replace(" ", "_")


def room_counts(layout: dict) -> Counter:
    return Counter(canonical(r) for r in layout.get("rooms", []) if isinstance(r, dict))


def parse_count(query: str, stem: str):
    q = query.lower()
    m = re.search(rf"(\d+)\s*[- ]?\s*{stem}", q)
    if m:
        return int(m.group(1))
    for w, n in NUM_WORDS.items():
        if re.search(rf"\b{w}\s*[- ]?\s*{stem}", q):
            return n
    return None


def parse_query(query: str) -> dict:
    q = query.lower()
    relations = []
    for rx in (_REL_RE, _ATTACHED_RE):
        for a, b in rx.findall(q):
            pair = (_ALIAS_TO_TYPE[a], _ALIAS_TO_TYPE[b])
            if pair[0] != pair[1] and pair not in relations:
                relations.append(pair)
    return {
        "bedroom": parse_count(q, "bed"),
        "bathroom": parse_count(q, "bath"),
        "features": [f for f in ("balcony", "garden") if f in q],
        "relations": relations,
    }


def _label(t: str) -> str:
    return "front door/entrance (room type front_door)" if t == "front_door" else t


def check_query_constraints(query: str, layout: dict) -> list:
    """Return a list of unmet-constraint messages (empty list = all satisfied)."""
    if not isinstance(layout, dict):
        return ["Layout is not an object"]
    q = parse_query(query)
    counts = room_counts(layout)
    errors = []
    for key in ("bedroom", "bathroom"):
        want = q[key]
        if want is not None and counts[key] != want:
            errors.append(f"The request asks for exactly {want} {key}(s) but the layout has {counts[key]}.")
    for feat in q["features"]:
        if counts[feat] == 0:
            errors.append(f"The request asks for a {feat} but the layout has none.")

    rooms = [r for r in layout.get("rooms", []) if isinstance(r, dict) and _valid_bbox(r.get("bbox"))]
    pw, ph = plot_dims(layout)
    near_d = max(touch_tol(layout), 0.05 * max(pw, ph))
    for a, b in q["relations"]:
        ra = [r for r in rooms if canonical(r) == a]
        rb = [r for r in rooms if canonical(r) == b]
        if not ra or not rb:
            missing = _label(a) if not ra else _label(b)
            errors.append(f"The request wants the {_label(a)} near the {_label(b)}, but the layout has no {missing}.")
        elif not any(box_gap(x["bbox"], y["bbox"]) <= near_d for x in ra for y in rb):
            errors.append(f"The request wants the {_label(a)} next to the {_label(b)}, "
                          f"but no {a} room touches or is close to a {b} room. Move them together.")
    return errors
