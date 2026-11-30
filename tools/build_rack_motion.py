"""Bake small V28 front-arc motion atlases for the ten PC rack pants.

This deliberately uses only a +/- 7.5 degree front arc.  The project has
front-facing product assets but no verified side/back photos, so the animation
uses V28 relief, relighting, and depth reprojection without inventing a false
side silhouette, pocket, seam, or garment panel.

Usage:
  python tools/build_rack_motion.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from build_rack_relief import HEIGHT, ROOT, SOURCE, WIDTH, displace, normalize, relief_fields, shade


OUTPUT = SOURCE / "rack-motion"
FRAME_COUNT = 16
COLUMNS = 8
TILE_WIDTH, TILE_HEIGHT = 320, 360
YAW_DEGREES = np.linspace(-7.5, 7.5, FRAME_COUNT)


def render_frame(front: np.ndarray, fields: tuple[np.ndarray, ...], yaw_degrees: float) -> Image.Image:
    yaw = np.radians(yaw_degrees)
    # At this shallow range all motion derives from the original frontal photo.
    # The active view moves toward 0°, and the small overshoot remains inside
    # the safe front arc where pocket and seam topology are preserved.
    lit = shade(front, fields, yaw=yaw, strength=1.0)
    projected = displace(lit, fields[0], yaw=yaw, strength=1.0)
    return Image.fromarray(projected).resize((TILE_WIDTH, TILE_HEIGHT), Image.Resampling.LANCZOS)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = (FRAME_COUNT + COLUMNS - 1) // COLUMNS
    for index in range(1, 11):
        front = normalize(SOURCE / f"rack-{index:02d}.png")
        fields = relief_fields(front)
        atlas = Image.new("RGBA", (TILE_WIDTH * COLUMNS, TILE_HEIGHT * rows), (0, 0, 0, 0))
        for frame_index, yaw in enumerate(YAW_DEGREES):
            frame = render_frame(front, fields, float(yaw))
            x = frame_index % COLUMNS * TILE_WIDTH
            y = frame_index // COLUMNS * TILE_HEIGHT
            atlas.alpha_composite(frame, (x, y))
        target = OUTPUT / f"rack-{index:02d}-front-arc.webp"
        atlas.save(target, "WEBP", quality=92, method=6)
        print(f"rack-{index:02d}.png -> {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
