"""
validate.py

Rule-based checks that a generated layout is structurally valid.
Returns a list of error strings (empty list = valid).
"""


def validate_layout(layout: dict) -> list:
    errors = []

    if "rooms" not in layout or not layout["rooms"]:
        errors.append("No rooms found in layout")
        return errors

    plot = layout.get("plot_bounds", {})
    pw, ph = plot.get("width", 0), plot.get("height", 0)

    for room in layout["rooms"]:
        x, y, w, h = room["bbox"]
        if w <= 0 or h <= 0:
            errors.append(f"Room {room.get('id')} has non-positive dimensions")
        if pw and ph and (x < 0 or y < 0 or x + w > pw or y + h > ph):
            errors.append(f"Room {room.get('id')} extends outside plot bounds")

    rooms = layout["rooms"]
    for i in range(len(rooms)):
        for j in range(i + 1, len(rooms)):
            if _boxes_overlap(rooms[i]["bbox"], rooms[j]["bbox"]):
                errors.append(f"Room {rooms[i]['id']} overlaps room {rooms[j]['id']}")

    return errors


def _boxes_overlap(a, b) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)