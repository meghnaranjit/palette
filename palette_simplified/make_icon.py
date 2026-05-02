# -*- coding: utf-8 -*-
"""
Generate icon.png for the Palette app.
Run:  python make_icon.py
"""
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

SIZE = 512
OUT  = Path(__file__).parent / "icon.png"

# palette colours
MIDNIGHT    = np.array([0x0a, 0x16, 0x28], dtype=float)
DEEP_PURPLE = np.array([0x3d, 0x00, 0x66], dtype=float)
DEEP_RED    = np.array([0x7a, 0x15, 0x00], dtype=float)
INDIGO      = np.array([0x3d, 0x52, 0xd5], dtype=float)
AMBER       = np.array([0xe8, 0x6a, 0x00], dtype=float)

# gradient background
Y, X = np.mgrid[0:SIZE, 0:SIZE]
nx = X / (SIZE - 1)   # 0..1  left to right
ny = Y / (SIZE - 1)   # 0..1  top to bottom

def blend(a, b, t):
    return a + (b - a) * t[..., None]

# four-corner bilinear: midnight(tl) deep-purple(tr) / deep-red(bl) indigo(br)
top  = blend(MIDNIGHT, DEEP_PURPLE, nx)
bot  = blend(DEEP_RED,  INDIGO,     nx)
grad = blend(top, bot, ny)

# warm amber glow from center
cx, cy = SIZE // 2, SIZE // 2
dist   = np.sqrt((X - cx)**2 + (Y - cy)**2) / (SIZE * 0.50)
glow   = np.clip(1.0 - dist, 0.0, 1.0)[..., None]
grad   = grad + glow * AMBER * 0.28

grad = np.clip(grad, 0, 255).astype(np.uint8)
img  = Image.fromarray(grad, "RGB")
draw = ImageDraw.Draw(img)

WHITE = (255, 255, 255)
LW    = 4   # main line width

# bezier helpers
def cbez(p0, p1, p2, p3, n=100):
    pts = []
    for i in range(n + 1):
        t = i / n; u = 1 - t
        x = u**3*p0[0] + 3*u**2*t*p1[0] + 3*u*t**2*p2[0] + t**3*p3[0]
        y = u**3*p0[1] + 3*u**2*t*p1[1] + 3*u*t**2*p2[1] + t**3*p3[1]
        pts.append((round(x), round(y)))
    return pts

def qbez(p0, p1, p2, n=60):
    pts = []
    for i in range(n + 1):
        t = i / n; u = 1 - t
        x = u**2*p0[0] + 2*u*t*p1[0] + t**2*p2[0]
        y = u**2*p0[1] + 2*u*t*p1[1] + t**2*p2[1]
        pts.append((round(x), round(y)))
    return pts

def polyline(pts, color=WHITE, w=LW):
    for a, b in zip(pts, pts[1:]):
        draw.line([a, b], fill=color, width=w)

s = float(SIZE)

# stem (slight S-curve)
polyline(cbez(
    (s*.50, s*.88),
    (s*.46, s*.76), (s*.54, s*.64),
    (s*.50, s*.54),
), w=LW + 1)

# flower: cup base
base_l = (s*.34, s*.54); base_r = (s*.66, s*.54)
polyline(qbez(base_l, (s*.50, s*.60), base_r))

# left outer petal
lp_tip = (s*.20, s*.24)
polyline(cbez(base_l, (s*.20, s*.48), (s*.12, s*.36), lp_tip))
polyline(cbez(lp_tip, (s*.26, s*.34), (s*.35, s*.44), (s*.40, s*.49)))

# center petal (tallest)
cp_tip = (s*.50, s*.09)
polyline(cbez((s*.40, s*.49), (s*.35, s*.34), (s*.42, s*.16), cp_tip))
polyline(cbez(cp_tip, (s*.58, s*.16), (s*.65, s*.34), (s*.60, s*.49)))

# right outer petal
rp_tip = (s*.80, s*.24)
polyline(cbez(base_r, (s*.80, s*.48), (s*.88, s*.36), rp_tip))
polyline(cbez(rp_tip, (s*.74, s*.34), (s*.65, s*.44), (s*.60, s*.49)))

# save
img.save(str(OUT))
print("Saved %s  (%dx%d)" % (OUT, SIZE, SIZE))
