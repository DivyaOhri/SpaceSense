"""
render.py

Renders a layout JSON as a simple 2D schematic (matplotlib rectangles + labels).

Usage:
    python src/render.py --plan outputs/generated.json --out outputs/schematics/plan.png
"""
import argparse
import json

import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOM_COLORS = {
    "bedroom": "#a8d5ba",
    "bathroom": "#a8c5d5",
    "kitchen": "#d5c5a8",
    "living": "#d5a8c5",
    "balcony": "#c5d5a8",
    "front_door": "#cccccc",
}
DEFAULT_COLOR = "#dddddd"


def render_layout(layout: dict, out_path: str):
    rooms = layout["rooms"]

    # Normalize so the plot always starts at (0,0), even if source bboxes have negative coords
    min_x = min(r["bbox"][0] for r in rooms)
    min_y = min(r["bbox"][1] for r in rooms)

    fig, ax = plt.subplots(figsize=(8, 8))
    for room in rooms:
        x, y, w, h = room["bbox"]
        x, y = x - min_x, y - min_y
        color = ROOM_COLORS.get(room["type"], DEFAULT_COLOR)
        ax.add_patch(patches.Rectangle((x, y), w, h, facecolor=color, edgecolor="black"))
        ax.text(x + w / 2, y + h / 2, room["type"], ha="center", va="center", fontsize=8)

    plot = layout.get("plot_bounds", {})
    ax.set_xlim(0, plot.get("width", 300))
    ax.set_ylim(0, plot.get("height", 300))
    ax.set_aspect("equal")
    ax.invert_yaxis()
    plt.title(f"Floor Plan: {layout.get('plan_id', 'generated')}")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--out", default="outputs/schematics/rendered.png")
    args = parser.parse_args()

    with open(args.plan) as f:
        layout = json.load(f)
    render_layout(layout, args.out)


if __name__ == "__main__":
    main()