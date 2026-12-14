"""Annotate the paper's Sparse-to-Dense figure with our changes.

No A/B/C labels: each callout is descriptive and color-coded.
Output: figures/ppt/architecture_simple.png
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT.parent / "s2d.png"
OUT = REPO_ROOT / "figures" / "ppt" / "architecture_simple.png"

FONT_PATH = r"C:/Windows/Fonts/msyh.ttc"
INK = (25, 25, 25)
MUTED = (102, 102, 102)
RED = (220, 60, 61)
RED_FILL = (253, 238, 238)
ORANGE = (244, 114, 48)
ORANGE_FILL = (254, 241, 234)
AQUA = (0, 184, 148)
AQUA_FILL = (232, 248, 244)
DARK = (14, 61, 126)
DARK_FILL = (238, 243, 251)


def dashed(draw, p1, p2, color, width=3, dash=11, gap=7):
    x1, y1 = p1
    x2, y2 = p2
    total = math.hypot(x2 - x1, y2 - y1)
    if total == 0:
        return
    ux, uy = (x2 - x1) / total, (y2 - y1) / total
    pos = 0.0
    while pos < total:
        end = min(pos + dash, total)
        draw.line([(x1 + ux * pos, y1 + uy * pos),
                   (x1 + ux * end, y1 + uy * end)],
                  fill=color, width=width)
        pos += dash + gap


def arrowhead(draw, tip, prev, color, size=11):
    x1, y1 = prev
    x2, y2 = tip
    angle = math.atan2(y2 - y1, x2 - x1)
    left = (x2 - size * math.cos(angle - 0.45),
            y2 - size * math.sin(angle - 0.45))
    right = (x2 - size * math.cos(angle + 0.45),
             y2 - size * math.sin(angle + 0.45))
    draw.polygon([tip, left, right], fill=color)


def dashed_arrow(draw, start, end, color, width=3):
    dashed(draw, start, end, color, width=width)
    arrowhead(draw, end, start, color)


def badge(draw, box, lines, color, fill, font):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=10, fill=fill, outline=color, width=3)
    boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    heights = [b[3] - b[1] for b in boxes]
    spacing = 4
    total = sum(heights) + spacing * (len(lines) - 1)
    y = y0 + (y1 - y0 - total) / 2
    for line, b, h in zip(lines, boxes, heights):
        w = b[2] - b[0]
        draw.text((x0 + (x1 - x0 - w) / 2, y - b[1]),
                  line, font=font, fill=INK)
        y += h + spacing


def main():
    if not SRC.is_file():
        raise FileNotFoundError(SRC)
    src = Image.open(SRC).convert("RGB")
    W, H = src.size
    oy = 100
    canvas = Image.new("RGB", (W, H + 230), (255, 255, 255))
    canvas.paste(src, (0, oy))
    draw = ImageDraw.Draw(canvas)

    f21 = ImageFont.truetype(FONT_PATH, 21)
    f20 = ImageFont.truetype(FONT_PATH, 20)
    f15 = ImageFont.truetype(FONT_PATH, 15)

    # top-left: augmentation (training only)
    badge(draw, (20, 8, 340, 62),
          ["关闭几何/颜色增广", "（仅训练）"], RED, RED_FILL, f21)
    dashed_arrow(draw, (180, 62), (220, 168), RED)

    # top-right: learning rate (training setting)
    badge(draw, (1320, 8, 1650, 62),
          ["lr 0.01 → 0.02", "（训练设置）"], DARK, DARK_FILL, f21)

    # bottom-left: invalid-depth adapter
    badge(draw, (20, 338, 385, 400),
          ["无效深度 → sparse", "5 通道输入（RGB + F + M）"],
          ORANGE, ORANGE_FILL, f20)
    dashed_arrow(draw, (200, 338), (220, 312), ORANGE)

    # decoder-side skips: bus + four drops
    resnet_x = 442
    bus_y = 330
    block_bottom = 300
    centers = [707, 812, 920, 1025]
    dashed(draw, (resnet_x, 305), (resnet_x, bus_y), AQUA)
    dashed(draw, (resnet_x, bus_y), (centers[-1], bus_y), AQUA)
    for x in centers:
        dashed_arrow(draw, (x, bus_y), (x, block_bottom), AQUA)
    badge(draw, (420, 344, 860, 402),
          ["加入 4 级 U-Net skips", "（encoder → decoder）"],
          AQUA, AQUA_FILL, f20)

    # small footnote
    draw.text((20, 410),
              "5 通道 = RGB(3) + sparse feature(1) + mask(1)；"
              "增广与 lr 为训练侧；skips 在推理时生效。",
              font=f15, fill=MUTED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT)
    print("wrote", OUT, canvas.size)


if __name__ == "__main__":
    main()
