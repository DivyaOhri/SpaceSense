"""
validate.py

Rule-based checks that a generated layout is structurally valid.
Returns a list of error strings (empty list = valid).

Checks: positive sizes, inside plot bounds, no overlaps, unique ids,
area == w*h, and every listed adjacency really touches (shares a wall).

normalize_layout() repairs what can be fixed deterministically (area values,
missing plot_bounds) so the LLM is only re-prompted for real problems.
"""
import math

ALLOWED_EDGE_TYPES = {"via_door", "direct", "adjacency", "via_window"}
EPS = 1e-6
AREA_REL_TOL = 0.02


def _valid_bbox(b) -> bool:
    return (isinstance(b, (list, tuple)) and len(b) == 4 and
            all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in b))


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def plot_dims(layout: dict):
    pb = layout.get("plot_bounds") or {}
    pw, ph = _num(pb.get("width")), _num(pb.get("height"))
    if not (pw > 0 and ph > 0):
        boxes = [r["bbox"] for r in layout.get("rooms", []) if _valid_bbox(r.get("bbox"))]
        if boxes:
            pw = max(x + w for x, y, w, h in boxes)
            ph = max(y + h for x, y, w, h in boxes)
    return pw, ph


def touch_tol(layout: dict) -> float:
    pw, ph = plot_dims(layout)
    return max(EPS, 0.005 * max(pw, ph))


def box_gap(a, b) -> float:
    """Euclidean gap between two boxes (0 if they touch or overlap)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    gx = max(bx - (ax + aw), ax - (bx + bw), 0)
    gy = max(by - (ay + ah), ay - (by + bh), 0)
    return math.hypot(gx, gy)


def touching(a, b, tol: float) -> bool:
    """True if the boxes share a wall segment longer than tol (corner contact does not count)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    gap_x = max(bx - (ax + aw), ax - (bx + bw))
    gap_y = max(by - (ay + ah), ay - (by + bh))
    ov_x = min(ax + aw, bx + bw) - max(ax, bx)
    ov_y = min(ay + ah, by + bh) - max(ay, by)
    side_by_side = abs(gap_x) <= tol and ov_y > tol
    stacked = abs(gap_y) <= tol and ov_x > tol
    return side_by_side or stacked


def normalize_layout(layout: dict) -> dict:
    """Fix area values and missing plot_bounds in place."""
    if not isinstance(layout, dict):
        return layout
    for room in layout.get("rooms", []) or []:
        if isinstance(room, dict) and _valid_bbox(room.get("bbox")):
            w, h = room["bbox"][2], room["bbox"][3]
            area = room.get("area")
            if not isinstance(area, (int, float)) or abs(area - w * h) > AREA_REL_TOL * w * h:
                room["area"] = round(w * h, 2)
    pw, ph = plot_dims(layout)
    pb = layout.get("plot_bounds") or {}
    if _num(pb.get("width")) <= 0 or _num(pb.get("height")) <= 0:
        layout["plot_bounds"] = {"width": pw, "height": ph}
    return layout


def validate_layout(layout: dict) -> list:
    errors = []
    if not isinstance(layout, dict) or not layout.get("rooms"):
        return ["No rooms found in layout"]

    pw, ph = plot_dims(layout)
    declared = layout.get("plot_bounds") or {}
    if _num(declared.get("width")) <= 0 or _num(declared.get("height")) <= 0:
        errors.append("plot_bounds must have a positive width and height")

    rooms = layout["rooms"]
    boxes, seen = {}, set()
    for room in rooms:
        if not isinstance(room, dict):
            errors.append("A room entry is not an object")
            continue
        rid = room.get("id")
        bbox = room.get("bbox")
        if not _valid_bbox(bbox):
            errors.append(f"Room {rid} has an invalid bbox (need [x, y, w, h] as numbers)")
            continue
        if rid in seen:
            errors.append(f"Room id {rid} is used more than once")
        seen.add(rid)
        boxes[rid] = bbox
        x, y, w, h = bbox
        if w <= 0 or h <= 0:
            errors.append(f"Room {rid} has non-positive dimensions")
            continue
        if pw and ph and (x < -EPS or y < -EPS or x + w > pw + EPS or y + h > ph + EPS):
            errors.append(f"Room {rid} extends outside plot bounds")
        area = room.get("area")
        if isinstance(area, (int, float)) and abs(area - w * h) > AREA_REL_TOL * w * h + 0.01:
            errors.append(f"Room {rid} area {area} does not equal width*height = {w * h:g}")

    ids = list(boxes)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = boxes[ids[i]], boxes[ids[j]]
            if not (a[0] + a[2] <= b[0] + EPS or b[0] + b[2] <= a[0] + EPS or
                    a[1] + a[3] <= b[1] + EPS or b[1] + b[3] <= a[1] + EPS):
                errors.append(f"Room {ids[i]} overlaps room {ids[j]}")

    tol = touch_tol(layout)
    for edge in layout.get("adjacency", []) or []:
        if not (isinstance(edge, (list, tuple)) and len(edge) >= 2):
            errors.append(f"Malformed adjacency entry: {edge}")
            continue
        a, b = edge[0], edge[1]
        kind = edge[2] if len(edge) > 2 else None
        if a not in boxes or b not in boxes:
            errors.append(f"Adjacency {a}-{b} refers to a room id that does not exist")
            continue
        if a == b:
            errors.append(f"Adjacency {a}-{b} links a room to itself")
            continue
        if kind not in ALLOWED_EDGE_TYPES:
            errors.append(f"Adjacency {a}-{b} has invalid type '{kind}'")
        if not touching(boxes[a], boxes[b], tol):
            gap = box_gap(boxes[a], boxes[b])
            how = "only touch at a corner" if gap < EPS else f"are {gap:.2f} apart"
            errors.append(
                f"Rooms {a} and {b} are listed as adjacent but their boxes do not share a wall "
                f"(they {how}); move them so an edge touches, or remove that link")
    return errors


def prune_adjacency(layout: dict) -> list:
    """Drop adjacency links whose rooms do not touch. Returns the removed links."""
    boxes = {r.get("id"): r["bbox"] for r in layout.get("rooms", [])
             if isinstance(r, dict) and _valid_bbox(r.get("bbox"))}
    tol = touch_tol(layout)
    keep, removed = [], []
    for e in layout.get("adjacency", []) or []:
        ok = (isinstance(e, (list, tuple)) and len(e) >= 2 and e[0] in boxes and e[1] in boxes
              and e[0] != e[1] and touching(boxes[e[0]], boxes[e[1]], tol))
        (keep if ok else removed).append(e)
    layout["adjacency"] = keep
    return removed
