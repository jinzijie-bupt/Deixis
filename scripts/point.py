"""Mark the object and destination on a model-view image."""

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw
from deixis.pointer import load, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("instruction")
    parser.add_argument("--model", default="jinzijie-bupt/deixis-pointer-base")
    parser.add_argument("--overlay", type=Path)
    args = parser.parse_args()
    image = Image.open(args.image).convert("RGB")
    processor, model = load(args.model)
    points = predict(processor, model.eval(), image, args.instruction)
    if not all(math.isfinite(v) for point in points.values() for v in point):
        raise SystemExit("The pointer returned an unparseable answer.")
    print(json.dumps(points))
    if args.overlay:
        draw = ImageDraw.Draw(image)
        radius = max(4, round(min(image.size) / 28))
        for role, color in [("pick", "magenta"), ("place", "cyan")]:
            x, y = points[role]
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=3)
            draw.text((x + radius, y), role, fill=color, stroke_width=1, stroke_fill="black")
        image.save(args.overlay)


if __name__ == "__main__":
    main()
