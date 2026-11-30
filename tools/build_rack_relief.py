"""Bake V28-style low-relief lighting into the ten PC rack pants.

The source product PNG is never warped, redrawn, or composited with a second
garment.  This tool only changes RGB luminance inside existing alpha pixels:
two trouser tubes receive shallow cylindrical normals, while the inner seams,
waist, and hems receive restrained ambient occlusion.

Usage:
  python tools/build_rack_relief.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "images"
OUTPUT = SOURCE / "rack-relief"

# Work at 2x the V28 tile resolution.  The final asset stays sharp when the
# desktop rack displays it at 310-440px high.
WIDTH, HEIGHT = 480, 540
PADDING_X, PADDING_TOP, PADDING_BOTTOM = 34, 14, 14


def smoothstep(lo: float, hi: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def alpha_bbox(image: Image.Image) -> tuple[int, int, int, int]:
    alpha = np.asarray(image.getchannel("A"))
    ys, xs = np.where(alpha > 12)
    if not len(xs):
        raise ValueError("No non-transparent pixels found.")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def normalize(source: Path) -> np.ndarray:
    """Crop transparent padding and place the unmodified product on one tile."""

    image = Image.open(source).convert("RGBA")
    image = image.crop(alpha_bbox(image))
    available_w = WIDTH - PADDING_X * 2
    available_h = HEIGHT - PADDING_TOP - PADDING_BOTTOM
    scale = min(available_w / image.width, available_h / image.height)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    image = image.resize(size, Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    x = (WIDTH - image.width) // 2
    y = PADDING_TOP
    canvas.alpha_composite(image, (x, y))
    return np.asarray(canvas).copy()


def bounds(mask: np.ndarray, sigma: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Return stable left/right alpha bounds for every row."""

    h, w = mask.shape
    rows = np.arange(h)
    valid = mask.any(axis=1)
    if not valid.any():
        raise ValueError("Empty alpha mask.")
    left = np.argmax(mask, axis=1).astype(float)
    right = (w - 1 - np.argmax(mask[:, ::-1], axis=1)).astype(float)
    # The partial transparent tail below a sloping hem must not form a false
    # horizontal fold.  Interpolate the complete rows first.
    last = rows[valid][-1]
    valid &= rows <= max(0, last - 8)
    if not valid.any():
        valid = mask.any(axis=1)
    left = gaussian_filter1d(np.interp(rows, rows[valid], left[valid]), sigma)
    right = gaussian_filter1d(np.interp(rows, rows[valid], right[valid]), sigma)
    return left[:, None], right[:, None]


def blurred_luminance(rgb: np.ndarray, alpha: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter(rgb * alpha, sigma) / np.maximum(
        0.002, gaussian_filter(alpha, sigma)
    )


def relief_fields(front: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build V28-style depth, surface normals, and ambient-occlusion fields."""

    h, w = front.shape[:2]
    yy, xx = np.indices((h, w), dtype=float)
    alpha = front[:, :, 3] / 255.0
    mask = alpha > 0.45
    left, right = bounds(mask)
    center = (left + right) * 0.5
    half = np.maximum(10.0, (right - left) * 0.5)
    hem = int(np.where(mask.any(axis=1))[0][-1])

    # Below the fly, each trouser leg becomes an independent shallow tube.
    left_mask = mask & (xx < center)
    right_mask = mask & (xx >= center)
    _, left_inner = bounds(left_mask)
    right_inner, _ = bounds(right_mask)
    left_radius = np.maximum(10.0, (left_inner - left) * 0.52)
    right_radius = np.maximum(10.0, (right - right_inner) * 0.52)

    def lobe(mid: np.ndarray, radius: np.ndarray, height: np.ndarray) -> np.ndarray:
        unit = (xx - mid) / np.maximum(radius, 4.0)
        return height * np.exp(-1.42 * unit * unit)

    thickness = np.clip(half * 0.17, 16.0, 58.0)
    waist = lobe(center, half * 0.94, thickness)
    legs = lobe(
        (left + left_inner) * 0.5,
        left_radius,
        thickness * 0.94,
    ) + lobe(
        (right + right_inner) * 0.5,
        right_radius,
        thickness * 0.91,
    )
    split = smoothstep(96.0, min(246.0, hem * 0.48), yy)
    gate = smoothstep(60.0, 94.0, yy)

    # Retain genuine material folds from the supplied photography.  No stripes,
    # drawn seams, or duplicated product silhouettes are introduced.
    luminance = front[:, :, :3] @ np.array([0.2126, 0.7152, 0.0722]) / 255.0
    folds = np.clip(
        (blurred_luminance(luminance, alpha, 2.6) - blurred_luminance(luminance, alpha, 12.0))
        / np.maximum(0.18, blurred_luminance(luminance, alpha, 12.0)),
        -0.28,
        0.28,
    )
    depth = gaussian_filter(gate * ((1.0 - split) * waist + split * legs + 5.6 * folds), 3.2)

    # V28-style local ambient occlusion: two inner seams, crotch valley,
    # waistband transition, and hem curl.  Values are intentionally mild so
    # the original pant colour and texture remain the source of truth.
    ao = np.zeros_like(depth)
    seam_sigma = 14.0
    ao += 0.105 * np.exp(-((xx - left_inner) / seam_sigma) ** 2) * (xx <= left_inner) * mask
    ao += 0.105 * np.exp(-((xx - right_inner) / seam_sigma) ** 2) * (xx >= right_inner) * mask
    crotch = np.exp(-((yy - min(224.0, hem * 0.44)) / 34.0) ** 2) * np.exp(
        -((xx - center) / np.maximum(24.0, half * 0.52)) ** 2
    )
    ao = np.maximum(ao, 0.115 * crotch * mask)
    ao += 0.052 * np.exp(-((yy - hem) / 8.0) ** 2) * mask
    ao += 0.043 * np.exp(-((yy - 80.0) / 12.0) ** 2) * mask
    ao = np.clip(gaussian_filter(ao, 2.1), 0.0, 0.22)

    dy, dx = np.gradient(depth)
    return depth, dx, dy, ao


def shade(
    front: np.ndarray,
    fields: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    yaw: float,
    strength: float,
) -> np.ndarray:
    """Relight the unchanged photo as it moves through a very shallow front arc."""

    _depth, dx, dy, ao = fields
    sine, cosine = np.sin(yaw), np.cos(yaw)
    dy = np.clip(dy, -1.25, 1.25)
    normal = np.sqrt(1.0 + dx * dx + dy * dy)
    planar = 0.76 * cosine - 0.53 * sine
    directional = (planar + (0.53 * cosine + 0.76 * sine) * dx + 0.24 * dy) / normal
    gain = (1.0 + strength * (0.80 * (directional - planar) - 0.16 * (1.0 - 1.0 / normal))) * (
        1.0 - strength * ao
    )
    gain = np.clip(gain, 0.73, 1.10)

    result = front.copy()
    result[:, :, :3] = np.rint(np.clip(front[:, :, :3] * gain[:, :, None], 0, 255))
    return result


def displace(front: np.ndarray, depth: np.ndarray, yaw: float, strength: float) -> np.ndarray:
    """Reproject one photographic surface; no dissolve, duplicate, or shape edit."""

    sine, cosine = np.sin(yaw), np.cos(yaw)
    if abs(sine * strength) < 1e-6:
        return front
    height, width = depth.shape
    x = np.arange(width, dtype=float)
    midpoint = (width - 1) * 0.5
    source = np.empty_like(depth)
    base = (x - midpoint) / cosine + midpoint
    for row in range(height):
        z = np.interp(base, x, depth[row])
        screen = x + sine * strength * z
        source[row] = np.interp(x, screen, x)
    alpha = front[:, :, 3].astype(float) / 255.0
    indices = np.array([np.broadcast_to(np.arange(height)[:, None], depth.shape), source])
    sample = lambda value: map_coordinates(value, indices, order=1, mode="constant", prefilter=False)
    sampled_alpha = sample(alpha)
    result = np.zeros_like(front)
    result[:, :, 3] = np.rint(sampled_alpha * 255)
    for channel in range(3):
        premultiplied = sample(alpha * front[:, :, channel])
        result[:, :, channel] = np.rint(
            np.clip(premultiplied / np.maximum(sampled_alpha, 1e-6), 0, 255)
        )
    return result


def render_relief(front: np.ndarray) -> np.ndarray:
    """Apply the resting V28 relief state without altering alpha or geometry."""

    return shade(front, relief_fields(front), yaw=0.0, strength=1.0)


def make_compare(before: np.ndarray, after: np.ndarray, destination: Path) -> None:
    """Save one compact visual QA sheet for the most structured cargo trouser."""

    gap, label_h = 30, 48
    board = Image.new("RGBA", (WIDTH * 2 + gap, HEIGHT + label_h), (247, 246, 242, 255))
    board.alpha_composite(Image.fromarray(before), (0, label_h))
    board.alpha_composite(Image.fromarray(after), (WIDTH + gap, label_h))
    draw = ImageDraw.Draw(board)
    font = ImageFont.load_default()
    draw.text((12, 15), "ORIGINAL", fill=(35, 35, 35), font=font)
    draw.text((WIDTH + gap + 12, 15), "V28 RELIEF", fill=(35, 35, 35), font=font)
    board.save(destination)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    samples: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for index in range(1, 11):
        source = SOURCE / f"rack-{index:02d}.png"
        original = normalize(source)
        enhanced = render_relief(original)
        target = OUTPUT / f"rack-{index:02d}.webp"
        Image.fromarray(enhanced).save(target, "WEBP", quality=94, method=6)
        samples[f"{index:02d}"] = (original, enhanced)
        print(f"{source.name} -> {target.relative_to(ROOT)}")

    # rack-03 is the most visibly structured source garment.  Keeping this
    # comparison makes later visual review traceable without touching source PNGs.
    before, after = samples["03"]
    make_compare(before, after, OUTPUT / "_rack-03-compare.png")


if __name__ == "__main__":
    main()
