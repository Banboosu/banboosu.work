#!/usr/bin/env python3
"""Recover crisp native pixel art for the traffic cone and warning sign from yatsume.jpg.

yatsume.jpg (1280x720) is a 5x bilinear/JPEG-compressed upscale of an original
256x144 pixel-art canvas. This script locks onto the 5x5 cell grid, samples the
inner 2x2 core of each native cell, filters out 4:2:0 chroma-subsampling bleed,
quantizes each sprite to a clean interior-anchored palette, writes lossless RGBA
PNGs to assets/, and generates a self-contained index.html.
"""

from __future__ import annotations

import argparse
import base64
import math
import os
import statistics
import struct
import subprocess
import zlib
from pathlib import Path

SRC_WIDTH = 1280
SRC_HEIGHT = 720
SCALE = 5

CONE_BOUNDS = (49, 70, 73, 100)   # gx0, gx1, gy0, gy1 (inclusive)
SIGN_BOUNDS = (189, 206, 48, 103) # gx0, gx1, gy0, gy1 (inclusive)

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>你来得真早！</title>
  <style>
    :root {{
      --px: 4px;
    }}

    @media (min-width: 1440px) {{
      :root {{
        --px: 5px;
      }}
    }}

    @media (max-width: 720px) {{
      :root {{
        --px: 3px;
      }}
    }}

    @media (max-width: 520px) {{
      :root {{
        --px: 2px;
      }}
    }}

    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }}

    html, body {{
      width: 100%;
      height: 100%;
      background-color: #000000;
    }}

    body {{
      min-height: 100dvh;
      display: flex;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      user-select: none;
      -webkit-user-select: none;
    }}

    .stage {{
      display: flex;
      align-items: flex-end;
      justify-content: center;
      gap: calc(120 * var(--px));
    }}

    .sprite {{
      display: block;
      image-rendering: -moz-crisp-edges;
      image-rendering: -webkit-crisp-edges;
      image-rendering: pixelated;
      image-rendering: crisp-edges;
    }}

    .cone {{
      width: calc({cone_w} * var(--px));
      height: calc({cone_h} * var(--px));
      margin-bottom: calc(3 * var(--px));
    }}

    .sign {{
      width: calc({sign_w} * var(--px));
      height: calc({sign_h} * var(--px));
    }}
  </style>
</head>
<body>
  <main class="stage" aria-label="ヤツメ穴">
    <img
      class="sprite cone"
      src="data:image/png;base64,{cone_b64}"
      width="{cone_w}"
      height="{cone_h}"
      alt="路障"
      draggable="false"
    >
    <img
      class="sprite sign"
      src="data:image/png;base64,{sign_b64}"
      width="{sign_w}"
      height="{sign_h}"
      alt="警示牌"
      draggable="false"
    >
  </main>
</body>
</html>
"""


def load_rgb(image_path: Path) -> bytes:
    """Decode an image to raw 8-bit RGB bytes via ImageMagick."""
    raw = subprocess.check_output(
        ["magick", str(image_path), "-depth", "8", "rgb:-"]
    )
    expected = SRC_WIDTH * SRC_HEIGHT * 3
    if len(raw) != expected:
        raise RuntimeError(
            f"Unexpected raw buffer size {len(raw)} (expected {expected} for {SRC_WIDTH}x{SRC_HEIGHT})"
        )
    return raw


def get_px(raw: bytes, x: int, y: int) -> tuple[int, int, int]:
    idx = (y * SRC_WIDTH + x) * 3
    return raw[idx], raw[idx + 1], raw[idx + 2]


def luma(rgb: tuple[int, int, int]) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def verify_grid_alignment(raw: bytes) -> None:
    """Verify that luminance boundaries fall cleanly on modulo-5 edges (indices 4 and 0)."""
    gx_energy = [0.0] * SCALE
    gy_energy = [0.0] * SCALE
    for y in range(0, SRC_HEIGHT - 1, 2):
        for x in range(0, SRC_WIDTH - 1, 2):
            c = luma(get_px(raw, x, y))
            gx_energy[x % SCALE] += abs(c - luma(get_px(raw, x + 1, y)))
            gy_energy[y % SCALE] += abs(c - luma(get_px(raw, x, y + 1)))
    max_x = max(gx_energy)
    max_y = max(gy_energy)
    nx = [round(v / max_x, 3) for v in gx_energy]
    ny = [round(v / max_y, 3) for v in gy_energy]
    print(f"Grid check gx%5={nx}, gy%5={ny}")
    if nx[2] > 0.2 or ny[2] > 0.2 or max(nx[0], nx[4]) < 0.5 or max(ny[0], ny[4]) < 0.5:
        raise RuntimeError("5x5 pixel grid alignment check failed")


def sample_cell(raw: bytes, gx: int, gy: int, offsets: tuple[int, ...] = (2, 3)) -> tuple[int, int, int]:
    """Return per-channel median of the cell's core sub-pixels."""
    rs, gs, bs = [], [], []
    for dy in offsets:
        for dx in offsets:
            r, g, b = get_px(raw, gx * SCALE + dx, gy * SCALE + dy)
            rs.append(r)
            gs.append(g)
            bs.append(b)
    return (
        int(round(statistics.median(rs))),
        int(round(statistics.median(gs))),
        int(round(statistics.median(bs))),
    )


def cell_spread(raw: bytes, gx: int, gy: int, offsets: tuple[int, ...] = (1, 2, 3, 4)) -> int:
    """Return max channel spread across the 4x4 cell interior."""
    vals = [get_px(raw, gx * SCALE + dx, gy * SCALE + dy) for dy in offsets for dx in offsets]
    return max(max(v[c] for v in vals) - min(v[c] for v in vals) for c in range(3))


def weighted_dist2(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    """Perceptual weighted squared RGB distance (redmean-style weights)."""
    dr = a[0] - b[0]
    dg = a[1] - b[1]
    db = a[2] - b[2]
    return 2.0 * dr * dr + 4.0 * dg * dg + 3.0 * db * db


def median_rgb(colors: list[tuple[int, int, int]]) -> tuple[int, int, int]:
    return (
        int(round(statistics.median(c[0] for c in colors))),
        int(round(statistics.median(c[1] for c in colors))),
        int(round(statistics.median(c[2] for c in colors))),
    )


def deterministic_kmeans_palette(
    samples: list[tuple[tuple[int, int, int], int]],
    k: int,
    iters: int = 30,
) -> tuple[list[tuple[int, int, int]], list[int]]:
    """Quantize (rgb, spread) samples deterministically with interior-anchored centroids."""
    if not samples:
        return [], []
    unique_cols = sorted({c for c, _ in samples}, key=lambda rgb: (luma(rgb), rgb))
    if len(unique_cols) <= k:
        palette = unique_cols
        assign = [palette.index(c) for c, _ in samples]
        return palette, assign

    # Farthest-point initialization starting from darkest & brightest unique colors
    sorted_by_luma = sorted(samples, key=lambda item: (luma(item[0]), item[0]))
    centroids: list[tuple[float, float, float]] = [
        tuple(float(v) for v in sorted_by_luma[0][0])
    ]
    while len(centroids) < k:
        best_c = None
        best_d = -1.0
        for rgb, _ in sorted_by_luma:
            d = min(weighted_dist2(rgb, cen) for cen in centroids)
            if d > best_d:
                best_d = d
                best_c = rgb
        centroids.append(tuple(float(v) for v in best_c))  # type: ignore[arg-type]

    assign = [0] * len(samples)
    for _ in range(iters):
        changed = False
        for i, (rgb, _) in enumerate(samples):
            best_idx = min(range(k), key=lambda ci: weighted_dist2(rgb, centroids[ci]))
            if assign[i] != best_idx:
                assign[i] = best_idx
                changed = True
        for ci in range(k):
            members = [samples[i] for i in range(len(samples)) if assign[i] == ci]
            if not members:
                continue
            med_spread = statistics.median(sp for _, sp in members)
            clean = [rgb for rgb, sp in members if sp <= med_spread] or [rgb for rgb, _ in members]
            centroids[ci] = tuple(float(v) for v in median_rgb(clean))
        if not changed:
            break

    palette = [tuple(int(round(v)) for v in cen) for cen in centroids]
    # Re-assign final labels against rounded integer palette
    assign = [
        min(range(k), key=lambda ci: weighted_dist2(rgb, palette[ci]))
        for rgb, _ in samples
    ]
    return palette, assign


def crop_rgba_grid(
    grid: list[list[tuple[int, int, int, int]]],
) -> list[list[tuple[int, int, int, int]]]:
    """Auto-crop an RGBA grid to its tight non-transparent bounding box."""
    ys = [y for y, row in enumerate(grid) for rgba in row if rgba[3] > 0]
    xs = [x for row in grid for x, rgba in enumerate(row) if rgba[3] > 0]
    if not xs or not ys:
        raise RuntimeError("Empty foreground grid after masking")
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    return [row[x0 : x1 + 1] for row in grid[y0 : y1 + 1]]


def extract_cone(raw: bytes, cone_k: int = 8) -> list[list[tuple[int, int, int, int]]]:
    """Extract crisp RGBA pixel grid for the traffic cone."""
    gx0, gx1, gy0, gy1 = CONE_BOUNDS
    fg_cells: list[tuple[int, int, tuple[int, int, int], int]] = []
    borderline: list[tuple[int, int, tuple[int, int, int], float, int]] = []

    for gy in range(gy0, gy1 + 1):
        for gx in range(gx0, gx1 + 1):
            rgb = sample_cell(raw, gx, gy)
            y_val = luma(rgb)
            sp = cell_spread(raw, gx, gy)
            if 15.0 <= y_val < 30.0:
                borderline.append((gx, gy, rgb, round(y_val, 2), sp))
            if y_val >= 20.0:
                fg_cells.append((gx, gy, rgb, sp))

    print(f"Cone borderline cells (15 <= Y < 30): {borderline}")

    samples = [(rgb, sp) for _, _, rgb, sp in fg_cells]
    palette, assign = deterministic_kmeans_palette(samples, k=cone_k)
    sorted_pal = sorted(palette, key=luma, reverse=True)
    print(
        f"Cone palette (K={cone_k}): "
        + ", ".join(f"#{r:02x}{g:02x}{b:02x}" for r, g, b in sorted_pal)
    )

    w = gx1 - gx0 + 1
    h = gy1 - gy0 + 1
    grid = [[(0, 0, 0, 0) for _ in range(w)] for _ in range(h)]
    for (gx, gy, _, _), ci in zip(fg_cells, assign):
        r, g, b = palette[ci]
        grid[gy - gy0][gx - gx0] = (r, g, b, 255)

    return crop_rgba_grid(grid)


def extract_sign(raw: bytes) -> list[list[tuple[int, int, int, int]]]:
    """Extract crisp RGBA pixel grid for the warning sign using region/hue anchors."""
    gx0, gx1, gy0, gy1 = SIGN_BOUNDS
    sampled: dict[tuple[int, int], tuple[tuple[int, int, int], int]] = {}
    borderline: list[tuple[int, int, tuple[int, int, int], int]] = []

    for gy in range(gy0, gy1 + 1):
        for gx in range(gx0, gx1 + 1):
            rgb = sample_cell(raw, gx, gy)
            sp = cell_spread(raw, gx, gy)
            m = max(rgb)
            if 10 <= m < 25:
                borderline.append((gx, gy, rgb, sp))
            if m >= 18:
                sampled[(gx, gy)] = (rgb, sp)

    print(f"Sign borderline cells (10 <= max < 25): {borderline}")

    def is_yellow(rgb: tuple[int, int, int]) -> bool:
        return rgb[0] > 120 and rgb[1] > 120

    def is_olive(gy: int, rgb: tuple[int, int, int]) -> bool:
        return gy <= 68 and 75 <= rgb[0] <= 135 and rgb[1] > rgb[2] + 15

    # Anchor 1: clean interior yellow cells (all 4-neighbors also bright yellow)
    interior_yellow: list[tuple[int, int, int]] = []
    all_yellow: list[tuple[int, int, int]] = []
    for (gx, gy), (rgb, _) in sampled.items():
        if not is_yellow(rgb):
            continue
        all_yellow.append(rgb)
        neighbors_ok = all(
            (gx + dx, gy + dy) in sampled and is_yellow(sampled[(gx + dx, gy + dy)][0])
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
        )
        if neighbors_ok:
            interior_yellow.append(rgb)
    yellow_color = median_rgb(interior_yellow or all_yellow)

    # Anchor 2: olive/ochre bevel cells on diamond
    olive_cells = [rgb for (_, gy), (rgb, _) in sampled.items() if is_olive(gy, rgb)]
    olive_color = median_rgb(olive_cells) if olive_cells else (105, 84, 34)

    # Anchor 3: dark maroon inner border and '!' mark (gy <= 68, non-yellow, non-olive)
    dark_cells = [
        (rgb, sp)
        for (_, gy), (rgb, sp) in sampled.items()
        if gy <= 68 and not is_yellow(rgb) and not is_olive(gy, rgb)
    ]
    if dark_cells:
        med_dark_sp = statistics.median(sp for _, sp in dark_cells)
        clean_dark = [rgb for rgb, sp in dark_cells if sp <= med_dark_sp] or [rgb for rgb, _ in dark_cells]
        dark_color = median_rgb(clean_dark)
    else:
        dark_color = (39, 9, 8)

    # Anchor 4: tilted pole (gy >= 69) quantized into 5-step grey-plum ramp
    pole_items = [((gx, gy), rgb, sp) for (gx, gy), (rgb, sp) in sampled.items() if gy >= 69]
    pole_palette, pole_assign = deterministic_kmeans_palette(
        [(rgb, sp) for _, rgb, sp in pole_items],
        k=5,
    )

    print(
        "Sign palette: "
        f"yellow=#{yellow_color[0]:02x}{yellow_color[1]:02x}{yellow_color[2]:02x}, "
        f"olive=#{olive_color[0]:02x}{olive_color[1]:02x}{olive_color[2]:02x}, "
        f"dark=#{dark_color[0]:02x}{dark_color[1]:02x}{dark_color[2]:02x}, "
        "pole=[" + ", ".join(f"#{r:02x}{g:02x}{b:02x}" for r, g, b in sorted(pole_palette, key=luma, reverse=True)) + "]"
    )

    w = gx1 - gx0 + 1
    h = gy1 - gy0 + 1
    grid = [[(0, 0, 0, 0) for _ in range(w)] for _ in range(h)]

    for (gx, gy), (rgb, _) in sampled.items():
        if gy <= 68:
            if is_yellow(rgb):
                c = yellow_color
            elif is_olive(gy, rgb):
                c = olive_color
            else:
                c = dark_color
            grid[gy - gy0][gx - gx0] = (c[0], c[1], c[2], 255)

    for ((gx, gy), _, _), ci in zip(pole_items, pole_assign):
        r, g, b = pole_palette[ci]
        grid[gy - gy0][gx - gx0] = (r, g, b, 255)

    return crop_rgba_grid(grid)


def write_png(path: Path, grid: list[list[tuple[int, int, int, int]]]) -> None:
    """Write a lossless 8-bit RGBA PNG using Python stdlib only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    height = len(grid)
    width = len(grid[0])

    raw_rows = bytearray()
    for row in grid:
        raw_rows.append(0)  # Filter type 0 (None)
        for r, g, b, a in row:
            raw_rows.extend((r, g, b, a))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=9)
    png_bytes = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    path.write_bytes(png_bytes)


def build_comparison_preview(
    raw: bytes,
    cone_grid: list[list[tuple[int, int, int, int]]],
    sign_grid: list[list[tuple[int, int, int, int]]],
    out_path: Path,
) -> None:
    """Write a 10x zoomed side-by-side comparison PNG (JPEG crop vs recovered sprite)."""
    zoom = 10
    src_zoom = zoom // SCALE  # 2x on 5x-upscaled source == 10x native pixel scale

    # Tight bounds from cone and sign native boxes in source coordinates
    cone_src_x0, cone_src_y0 = 50 * SCALE, 74 * SCALE
    cone_w, cone_h = len(cone_grid[0]), len(cone_grid)
    sign_src_x0, sign_src_y0 = 190 * SCALE, 49 * SCALE
    sign_w, sign_h = len(sign_grid[0]), len(sign_grid)

    pad = 20
    gap = 16
    block_gap = 40

    cone_panel_w = cone_w * zoom
    cone_panel_h = cone_h * zoom
    sign_panel_w = sign_w * zoom
    sign_panel_h = sign_h * zoom

    total_w = pad * 2 + cone_panel_w * 2 + gap + block_gap + sign_panel_w * 2 + gap
    total_h = pad * 2 + max(cone_panel_h, sign_panel_h)
    canvas = [[(0, 0, 0, 255) for _ in range(total_w)] for _ in range(total_h)]

    def blit_src(src_x0: int, src_y0: int, nat_w: int, nat_h: int, dst_x: int, dst_y: int) -> None:
        for sy in range(nat_h * SCALE):
            for sx in range(nat_w * SCALE):
                r, g, b = get_px(raw, src_x0 + sx, src_y0 + sy)
                for dy in range(src_zoom):
                    for dx in range(src_zoom):
                        canvas[dst_y + sy * src_zoom + dy][dst_x + sx * src_zoom + dx] = (r, g, b, 255)

    def blit_grid(grid: list[list[tuple[int, int, int, int]]], dst_x: int, dst_y: int) -> None:
        for gy, row in enumerate(grid):
            for gx, (r, g, b, a) in enumerate(row):
                if a == 0:
                    continue
                for dy in range(zoom):
                    for dx in range(zoom):
                        canvas[dst_y + gy * zoom + dy][dst_x + gx * zoom + dx] = (r, g, b, 255)

    cone_y = pad + (max(cone_panel_h, sign_panel_h) - cone_panel_h) // 2
    sign_y = pad

    x_cursor = pad
    blit_src(cone_src_x0, cone_src_y0, cone_w, cone_h, x_cursor, cone_y)
    x_cursor += cone_panel_w + gap
    blit_grid(cone_grid, x_cursor, cone_y)
    x_cursor += cone_panel_w + block_gap
    blit_src(sign_src_x0, sign_src_y0, sign_w, sign_h, x_cursor, sign_y)
    x_cursor += sign_panel_w + gap
    blit_grid(sign_grid, x_cursor, sign_y)

    write_png(out_path, canvas)
    print(f"Wrote comparison preview: {out_path} ({total_w}x{total_h})")


def build_html(
    cone_png: Path,
    sign_png: Path,
    cone_size: tuple[int, int],
    sign_size: tuple[int, int],
    out_html: Path,
) -> None:
    """Generate standalone index.html with embedded lossless base64 PNG sprites."""
    cone_b64 = base64.b64encode(cone_png.read_bytes()).decode("ascii")
    sign_b64 = base64.b64encode(sign_png.read_bytes()).decode("ascii")
    html = HTML_TEMPLATE.format(
        cone_b64=cone_b64,
        sign_b64=sign_b64,
        cone_w=cone_size[0],
        cone_h=cone_size[1],
        sign_w=sign_size[0],
        sign_h=sign_size[1],
    )
    out_html.write_text(html, encoding="utf-8")
    print(f"Wrote HTML: {out_html}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Recover crisp pixel-art sprites from yatsume.jpg.")
    parser.add_argument("--input", type=Path, default=Path("yatsume.jpg"))
    parser.add_argument("--cone-out", type=Path, default=Path("assets/cone.png"))
    parser.add_argument("--sign-out", type=Path, default=Path("assets/sign.png"))
    parser.add_argument("--html-out", type=Path, default=Path("index.html"))
    parser.add_argument("--cone-k", type=int, default=8)
    parser.add_argument("--preview", type=Path, default=None)
    args = parser.parse_args()

    raw = load_rgb(args.input)
    verify_grid_alignment(raw)

    cone_grid = extract_cone(raw, cone_k=args.cone_k)
    sign_grid = extract_sign(raw)

    cone_size = (len(cone_grid[0]), len(cone_grid))
    sign_size = (len(sign_grid[0]), len(sign_grid))
    print(f"Extracted cone: {cone_size[0]}x{cone_size[1]}, sign: {sign_size[0]}x{sign_size[1]}")

    write_png(args.cone_out, cone_grid)
    write_png(args.sign_out, sign_grid)
    build_html(args.cone_out, args.sign_out, cone_size, sign_size, args.html_out)

    if args.preview is not None:
        build_comparison_preview(raw, cone_grid, sign_grid, args.preview)


if __name__ == "__main__":
    main()
