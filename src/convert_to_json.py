"""
convert_to_json.py

Converts ResPlan's raw plan dicts into our own JSON schema:
    {
      "plan_id": ...,
      "rooms": [{"id": 0, "type": "kitchen", "bbox": [x, y, w, h], "area": ...}, ...],
      "adjacency": [[room_id_a, room_id_b, "via_door"], ...],
      "plot_bounds": {"width": ..., "height": ...}
    }

Usage:
    python src/convert_to_json.py --limit 500
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "external" / "ResPlan"))
import resplan_utils as ru


def polygon_to_bbox(geometry):
    """Convert a shapely Polygon/MultiPolygon into an axis-aligned [x, y, w, h] box."""
    minx, miny, maxx, maxy = geometry.bounds
    return [round(minx, 2), round(miny, 2), round(maxx - minx, 2), round(maxy - miny, 2)]


def convert_plan(plan: dict) -> dict:
    """Convert one raw ResPlan plan dict into our JSON schema."""
    G = ru.plan_to_graph(plan)
    G = ru.add_adjacency_edges(G)

    node_names = list(G.nodes())
    name_to_id = {name: i for i, name in enumerate(node_names)}

    rooms = []
    for name in node_names:
        attrs = G.nodes[name]
        rooms.append({
            "id": name_to_id[name],
            "name": name,
            "type": attrs.get("type"),
            "bbox": polygon_to_bbox(attrs["geometry"]),
            "area": round(attrs.get("area", 0), 2),
        })

    adjacency = []
    seen = set()
    for u, v, edge_attrs in G.edges(data=True):
        pair = tuple(sorted((name_to_id[u], name_to_id[v])))
        if pair in seen:
            continue
        seen.add(pair)
        adjacency.append([pair[0], pair[1], edge_attrs.get("type", "adjacency")])

    all_geoms = [G.nodes[n]["geometry"] for n in node_names]
    if all_geoms:
        from shapely.ops import unary_union
        minx, miny, maxx, maxy = unary_union(all_geoms).bounds
        plot_bounds = {"width": round(maxx - minx, 2), "height": round(maxy - miny, 2)}
    else:
        plot_bounds = {"width": 0, "height": 0}

    return {
        "plan_id": plan.get("id"),
        "rooms": rooms,
        "adjacency": adjacency,
        "plot_bounds": plot_bounds,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/ResPlan.pkl")
    parser.add_argument("--out", default="data/processed/layouts_json")
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()

    raw_path = Path(args.raw)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {raw_path} ...")
    with open(raw_path, "rb") as f:
        data = pickle.load(f)

    n = min(args.limit, len(data))
    print(f"Converting {n} of {len(data)} plans ...")

    n_ok, n_fail = 0, 0
    for i in range(n):
        plan = data[i]
        try:
            converted = convert_plan(plan)
        except Exception as e:
            n_fail += 1
            print(f"  [skip] plan index {i} (id={plan.get('id')}) failed: {e}")
            continue

        out_path = out_dir / f"{converted['plan_id']}.json"
        with open(out_path, "w") as f:
            json.dump(converted, f, indent=2)
        n_ok += 1

    print(f"Done. Converted: {n_ok}, Failed/skipped: {n_fail}")


if __name__ == "__main__":
    main()