"""Generates the Venn.Net package icon (original artwork).

A rounded-square gradient badge containing three overlapping translucent circles
with a highlighted point in their shared region: a state vector being placed among
option regions. Represents vector decisions. Intentionally distinct from any
upstream logo.
"""
from pathlib import Path

from PIL import Image, ImageDraw

S = 512  # supersample, downscaled at the end
img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)

# Vertical gradient background: deep indigo -> teal
top = (35, 30, 92)       # #231E5C
bot = (18, 140, 150)     # #128C96
for y in range(S):
    t = y / (S - 1)
    color = tuple(round(top[i] + (bot[i] - top[i]) * t) for i in range(3))
    draw.line([(0, y), (S, y)], fill=color + (255,))

radius = int(S * 0.22)
mask = Image.new("L", (S, S), 0)
ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=radius, fill=255)
img.putalpha(mask)

# Three option regions, composited as translucent layers
circles = [
    ((0.38, 0.40), (255, 255, 255, 95)),
    ((0.62, 0.40), (255, 255, 255, 95)),
    ((0.50, 0.62), (255, 255, 255, 95)),
]
r = S * 0.22
w = max(3, int(S * 0.012))
for (cx, cy), fill in circles:
    layer = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    x, y = cx * S, cy * S
    ImageDraw.Draw(layer).ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=(255, 255, 255, 230), width=w)
    img = Image.alpha_composite(img, layer)

# The decided state: an accent point in the shared region
draw = ImageDraw.Draw(img)
accent = (245, 197, 66, 255)  # amber
x, y = 0.50 * S, 0.48 * S
outer = S * 0.07
inner = S * 0.05
draw.ellipse([x - outer, y - outer, x + outer, y + outer], fill=(255, 255, 255, 255))
draw.ellipse([x - inner, y - inner, x + inner, y + inner], fill=accent)

out = img.resize((128, 128), Image.LANCZOS)
out.save(Path(__file__).with_name("icon.png"), "PNG")
print("wrote eng/icon.png")
