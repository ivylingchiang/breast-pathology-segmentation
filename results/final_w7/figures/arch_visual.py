"""Visual architecture figure of DualPFM-ISE for the README: docs/figures/ens_w7/architecture.svg and .png.

Drawn in the style of the UPerNet and HookNet papers: real images as input and output, thin slabs as feature maps.
The images are Validation ROI roi_0153: the H&E image is inputs/roi_0153_he.jpg (800 px wide), the mask is the saved
prediction ../out/rois_validation/pred/ens_w7/roi_0153.png. The probability maps were not kept, so the two maps in
the middle are drawn from that final mask: "tumour" = Invasive + In situ, "In situ share" = In situ inside the tumour.

    python arch_visual.py [out_dir]      # needs numpy and pillow; the PNG needs Chrome or Edge (set CHROME=path)
    python arch_visual.py --us [out_dir] # for the report: "tumor" instead of "tumour", only architecture_us.png
"""
import base64
import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
US = "--us" in sys.argv                              # American spelling
args = [v for v in sys.argv[1:] if v != "--us"]
NAME = "architecture_us" if US else "architecture"
OUT = Path(args[0]) if args else HERE.parents[2] / "docs" / "figures" / "ens_w7"
W, H = 1660, 1040
RW, RH, PATCH = 1248, 1174, 512                      # ROI size and patch size in pixels

INK, MUTE, LINE = "#2F3545", "#5F6779", "#8A93A5"
OTHER, INV, INS, NORM, TUM = "#DAD7CF", "#E79A96", "#86AEDD", "#A3CDA2", "#B796C4"
UNI, HOPT, DEC = "#F3D3A0", "#A5D6D4", "#D3DAE6"     # the two encoders and the decoder
UNI_D, HOPT_D, DEC_D = "#D9A95C", "#62AFAD", "#94A2B9"
rgb = lambda c: tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))

# ---------------------------------------------------------------- images
he = Image.open(HERE / "inputs" / "roi_0153_he.jpg").convert("RGB")
lab = np.asarray(Image.open(HERE.parent / "out" / "rois_validation" / "pred" / "ens_w7" / "roi_0153.png"))
assert lab.shape == (RH, RW)


def paint(colors):
    return Image.fromarray(np.array([rgb(c) for c in colors], np.uint8)[lab]).resize(he.size, Image.LANCZOS)


mask, tumour, share = paint([OTHER, INV, INS, NORM]), paint([OTHER, TUM, TUM, NORM]), paint(["#FFFFFF", "#E3ECF7", INS, "#FFFFFF"])
k = he.size[0] / RW
crop = lambda im: im.crop(tuple(round(v * k) for v in (PATCH, PATCH, 2 * PATCH, 2 * PATCH)))   # patch y00512_x00512


def uri(im, fmt="PNG"):
    b = io.BytesIO()
    im.save(b, fmt, **({"quality": 92} if fmt == "JPEG" else {"optimize": True}))
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(b.getvalue()).decode()}"


# ---------------------------------------------------------------- SVG helpers
o, clips = [], 0


def text(x, y, t, size=20, color=INK, bold=False, anchor="middle", italic=False):
    o.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}"'
             f'{" font-weight=\"600\"" if bold else ""}{" font-style=\"italic\"" if italic else ""}>{t}</text>')


def rect(x, y, w, h, fill, r=10, stroke="none", sw=1.5, extra=""):
    o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>')


def clip(x, y, w, h, r):
    global clips
    clips += 1
    o.append(f'<clipPath id="c{clips}"><rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}"/></clipPath>')
    return f"url(#c{clips})"


def image(x, y, w, h, name, r=9, border="#C3C8D2", window=None):
    """Picture `name` stretched to w x h at (x, y); window = the part (x, y, w, h) of the page that is shown."""
    c = clip(*(window or (x, y, w, h)), r)
    o.append(f'<g clip-path="{c}"><use href="#{name}" transform="translate({x:.2f},{y:.2f}) scale({w / 100:.4f},{h / 100:.4f})"/></g>')
    if not window:
        rect(x, y, w, h, "none", r, border, 1.2)


def arrow(*p, head=True, dash=False, color=LINE, sw=2.4):
    d = "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in p)
    o.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round"'
             f'{" stroke-dasharray=\"5 5\"" if dash else ""}{" marker-end=\"url(#a)\"" if head else ""}/>')


def network(x, cy, name, fill, edge, w=138, h=56):
    """Encoder box + decoder trapezoid (narrow to wide)."""
    rect(x, cy - h / 2, w, h, fill, 9, edge)
    x2 = x + w + 7
    o.append(f'<path d="M{x2},{cy - 14} L{x2 + 46},{cy - h / 2} L{x2 + 46},{cy + h / 2} L{x2},{cy + 14} Z" fill="{DEC}" stroke="{DEC_D}" stroke-width="1.5" stroke-linejoin="round"/>')
    if name:
        text(x + w / 2, cy + 7, name, 20, bold=True)
    return x2 + 46


def average(x, y):
    o.append(f'<circle cx="{x}" cy="{y}" r="21" fill="#fff" stroke="{LINE}" stroke-width="2"/>')
    text(x, y + 6, "avg", 17, MUTE)


def slab(cx, cy, w, d, fill, edge, n, label):
    """A flat feature map seen from above; n x n grid lines show its resolution."""
    s, t = d * 0.75, 7                                # skew, thickness
    P = lambda u, v: (cx - w / 2 - s / 2 + u * w + (1 - v) * s, cy - d / 2 + v * d)
    q = lambda pts: " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
    A, B, C, D = P(0, 0), P(1, 0), P(1, 1), P(0, 1)
    dn = lambda p: (p[0], p[1] + t)
    o.append(f'<polygon points="{q([D, C, dn(C), dn(D)])}" fill="{edge}"/><polygon points="{q([C, B, dn(B), dn(C)])}" fill="{edge}" opacity=".8"/>')
    o.append(f'<polygon points="{q([A, B, C, D])}" fill="{fill}" stroke="{edge}" stroke-width="1.2" stroke-linejoin="round"/>')
    g = "".join(f'M{P(i / n, 0)[0]:.1f},{P(0, 0)[1]:.1f} L{P(i / n, 1)[0]:.1f},{P(0, 1)[1]:.1f} M{P(0, i / n)[0]:.1f},{P(0, i / n)[1]:.1f} L{P(1, i / n)[0]:.1f},{P(1, i / n)[1]:.1f} '
                for i in range(1, n))
    o.append(f'<path d="{g}" stroke="{edge}" stroke-width=".7" opacity=".55"/>')
    if label:
        o.append(f'<text x="{cx}" y="{cy + 7}" font-size="19" font-weight="600" fill="{INK}" text-anchor="middle" stroke="{fill}" stroke-width="5" paint-order="stroke">{label}</text>')
    return cx - w / 2, cx + w / 2


PICTURES = {"he": uri(he, "JPEG"), "mask": uri(mask), "tumour": uri(tumour), "share": uri(share),
            "he_patch": uri(crop(he), "JPEG"), "mask_patch": uri(crop(mask))}

# ================================================================ a. inference on one ROI
text(30, 42, "a", 26, bold=True, anchor="start")
text(62, 41, "DualPFM-ISE", 22, bold=True, anchor="start")
iw, ih = 192, round(192 * RH / RW)
cy = 296
image(30, cy - ih / 2, iw, ih, "he")
text(30 + iw / 2, cy - ih / 2 - 16, "H&amp;E ROI", 22, bold=True)
text(30 + iw / 2, cy + ih / 2 + 30, "1248 × 1174 × 3", 20, MUTE)

LX, LW, LH, T1, T2 = 270, 764, 232, 52, 308
for y, a, b in ((T1, "Dual PFM", "what is tumour?"), (T2, "In Situ Expert", "which part of it is In situ?")):
    rect(LX, y, LW, LH, "#F7F8FA", 18, "#E3E6EC")
    o.append(f'<text x="{LX + 22}" y="{y + 34}" font-size="22" fill="{INK}"><tspan font-weight="600">{a}</tspan><tspan dx="12" fill="{MUTE}">{b}</tspan></text>')
c1, c2 = T1 + 128, T2 + 128
xs = 30 + iw
arrow((xs + 6, cy), (xs + 26, cy), (xs + 26, c1), (LX + 16, c1))
arrow((xs + 26, cy), (xs + 26, c2), (LX + 16, c2))

# windows: the same 512 px window on the ROI at scale 1 and 0.75
tw, th = 140, round(140 * RH / RW)
for x, f in ((LX + 22, 1.0), (LX + 176, 0.75)):
    w, h = tw * f, th * f
    y, s = c1 - 4 - h / 2, tw * PATCH / RW
    image(x, y, w, h, "he", 7)
    wins = [(s / 2, s / 2), (0, 0)]                    # stride = half a window
    for dx, dy in wins:
        rect(x + 7 + dx, y + 7 + dy, s, s, "none", 3, "#fff", 4.4)
    for dx, dy in wins:
        rect(x + 7 + dx, y + 7 + dy, s, s, "none", 3, INK, 2, 'stroke-dasharray="5 3.5"' if dx else "")
text(LX + 22 + 129, c1 + th / 2 + 23, "512 px windows, 1× and 0.75×", 19, MUTE)
# patches: 512 px cells without overlap
x0, y0, gap = LX + 58, c2 - th / 2 - 10, 6
xe, ye = [0, PATCH, 2 * PATCH, RW], [0, PATCH, 2 * PATCH, RH]
f = tw / RW
for j in range(3):
    for i in range(3):
        cx0, cy0, cw, ch = xe[i], ye[j], xe[i + 1] - xe[i], ye[j + 1] - ye[j]
        px, py = x0 + cx0 * f + i * gap, y0 + cy0 * f + j * gap
        image(px - cx0 * f, py - cy0 * f, tw, th, "he", 3, window=(px, py, cw * f, ch * f))
text(x0 + tw / 2 + gap, c2 + th / 2 + 26, "512 px patches", 19, MUTE)

# networks
nx = LX + 330
arrow((LX + 288, c1 - 4), (nx - 24, c1 - 4), head=False)
for d, nm, a, b in ((-38, "UNI2-h", UNI, UNI_D), (38, "H-optimus-0", HOPT, HOPT_D)):
    arrow((nx - 24, c1 - 4), (nx - 24, c1 - 4 + d), (nx - 4, c1 - 4 + d))
    xr = network(nx, c1 - 4 + d, nm, a, b)
    arrow((xr + 4, c1 - 4 + d), (xr + 34, c1 - 4 + d), (xr + 34, c1 - 4 + (-23 if d < 0 else 23)))
average(xr + 34, c1 - 4)
arrow((LX + 58 + tw + 2 * gap + 8, c2 - 2), (nx - 31, c2 - 2))
for i in (2, 1, 0):
    network(nx - 27 + 9 * i, c2 - 2 - 9 * i, "" if i else "UNI2-h", UNI, UNI_D)
text(nx + 74, c2 + 56, "×3, trained on 1024 px crops", 19, MUTE)
arrow((xr - 5, c2 - 2), (xr + 13, c2 - 2), head=False)
average(xr + 34, c2 - 2)

# the two decisions
mx = LX + LW - tw - 20
for c, name, lb, xa in ((c1, "tumour", "Tumour", xr + 57), (c2, "share", "In situ share <tspan font-style=\"italic\">r</tspan>", xr + 57)):
    image(mx, c - 4 - th / 2, tw, th, name)
    text(mx + tw / 2, c + th / 2 + 23, lb, 20, bold=True)
    arrow((xa, c - (4 if c == c1 else 2)), (mx - 6, c - (4 if c == c1 else 2)))

# fusion: the tumour bar is split by r
fx, bw, tb = LX + LW + 42, 36, 104
yu, yd, bh = cy - 62, cy + 30, 34
text(fx + (2 * bw + tb + 12) / 2, yu - 20, "Split by <tspan font-style=\"italic\">r</tspan>", 22, bold=True)
for y, parts in ((yu, ((OTHER, bw, ""), (NORM, bw, ""), (TUM, tb, "tumour"))),
                 (yd, ((OTHER, bw, ""), (NORM, bw, ""), (INV, tb / 2 - 3, "1−r"), (INS, tb / 2 - 3, "r")))):
    x = fx
    for c, w, lb in parts:
        rect(x, y, w, bh, c, 6)
        if lb:
            text(x + w / 2, y + 23, lb, 18, italic=lb != "tumour")
        if y == yu and not lb:
            arrow((x + w / 2, yu + bh + 5), (x + w / 2, yd - 5))
        x += w + 6
tx = fx + 2 * bw + 12
for d in (tb / 4 - 2, 3 * tb / 4 + 2):
    arrow((tx + tb / 2, yu + bh + 4), (tx + d, yd - 5))
ex = LX + LW
arrow((mx + tw + 5, c1 - 4), (ex + 20, c1 - 4), (ex + 20, yu + bh / 2), (fx - 5, yu + bh / 2))
arrow((mx + tw + 5, c2 - 2), (ex + 20, c2 - 2), (ex + 20, yd + bh / 2), (fx - 5, yd + bh / 2))

# filter
gx, gs = fx + 2 * bw + tb + 12 + 42, 100
arrow((fx + 2 * bw + tb + 18, cy), (gx - 6, cy))
rect(gx, cy - gs / 2, gs, gs, "#F1EFEA", 12, "#D5D1C7")
o.append(f'<path d="M{gx + 20},{cy + 4} c-2,-28 22,-42 42,-32 c20,8 26,32 12,50 c-14,18 -50,16 -54,-18 Z" fill="{INS}"/>')
for dx, dy, r in ((82, -34, 8), (83, 33, 6.5), (18, -35, 5.5)):
    o.append(f'<circle cx="{gx + dx}" cy="{cy + dy}" r="{r}" fill="#fff" stroke="{INS}" stroke-width="2" stroke-dasharray="3 2.5"/>')
text(gx + gs / 2, cy - gs / 2 - 16, "Filter", 22, bold=True)
text(gx + gs / 2, cy + gs / 2 + 28, "drops small or", 19, MUTE)
text(gx + gs / 2, cy + gs / 2 + 52, "unsure In situ", 19, MUTE)

# output
ox = W - 30 - iw
arrow((gx + gs + 6, cy), (ox - 7, cy))
image(ox, cy - ih / 2, iw, ih, "mask")
text(ox + iw / 2, cy - ih / 2 - 16, "4-class mask", 22, bold=True)
text(ox + iw / 2, cy + ih / 2 + 30, "1248 × 1174", 20, MUTE)
lx = fx
for c, e, t, w in ((OTHER, "#BDB9AE", "Other", 98), (INV, "#CF7772", "Invasive", 119), (INS, "#5F8CC4", "In situ", 104), (NORM, "#7FB07E", "Normal gland", 0)):
    rect(lx, T2 + LH - 36, 18, 18, c, 4, e)
    text(lx + 26, T2 + LH - 20, t, 19, MUTE, anchor="start")
    lx += w

# ================================================================ b. one network
B = 628
o.append(f'<path d="M30,{B - 62} L{W - 30},{B - 62}" stroke="#E3E6EC" stroke-width="1.5"/>')
text(30, B - 20, "b", 26, bold=True, anchor="start")
text(62, B - 21, "Each of the 5 networks", 22, bold=True, anchor="start")
r1, r2, r3, r4 = B + 98, B + 200, B + 268, B + 346
ps = 172
px, py = 40, r1 - 42
image(px, py, ps, ps, "he_patch")
g = "".join(f"M{px + ps * i / 37:.2f},{py} v{ps} M{px},{py + ps * i / 37:.2f} h{ps} " for i in range(1, 37))
o.append(f'<path d="{g}" stroke="#fff" stroke-width=".7" opacity=".55"/>')
text(px + ps / 2, py + ps + 29, "512 × 512 × 3", 20, MUTE)
text(px + ps / 2, py + ps + 55, "37 × 37 tokens", 20, MUTE)

# ViT: 4 groups of blocks, one output after each group
vx, vw = 262, 446
rect(vx, B - 4, vw, 168, "#FCF6EC", 16, "#EFE0C6")
o.append(f'<text x="{vx + 20}" y="{B + 28}" font-size="21" fill="{INK}"><tspan font-weight="600">Pathology ViT</tspan></text>')
for x, c, e, t in ((vx + 188, UNI, UNI_D, "UNI2-h"), (vx + 288, HOPT, HOPT_D, "H-optimus-0")):
    rect(x, B + 13, 17, 17, c, 4, e)
    text(x + 24, B + 28, t, 19, MUTE, anchor="start")
arrow((px + ps + 6, r1 + 6), (vx + 16, r1 + 6))
taps = []
arrow((vx + 40, r1 + 6), (vx + vw - 20, r1 + 6), head=False)
for gi in range(4):
    for j in range(3):
        x, last = vx + 34 + gi * 102 + j * 25, j == 2
        h2, sk, w = 38, 15, 17
        y = r1 + 8
        o.append(f'<polygon points="{x},{y - h2 + sk} {x + w},{y - h2} {x + w},{y + h2 - sk} {x},{y + h2}" fill="{UNI_D if last else UNI}" stroke="{UNI_D}" stroke-width="1.3" stroke-linejoin="round"/>')
        if last:
            taps.append(x + w / 2)

# feature pyramid and FPN
P1, P2 = 874, 1204
S = {r1 + 6: (64, 26, 3, "1/32", "×½"), r2: (96, 34, 6, "1/16", "×1"), r3: (138, 42, 12, "1/8", "×2"), r4: (190, 52, 24, "1/4", "×4")}
rect(1000, B - 4, 462, 400, "#F6F8FB", 16, "#DFE5EE")
text(1020, B + 28, "UPerNet decoder", 21, bold=True, anchor="start")
for (y, (w, d, n, lb, op)), tp in zip(S.items(), (taps[3], taps[2], taps[1], taps[0])):
    start = (vx + vw - 22, y) if y == r1 + 6 else (tp, r1 + 40)
    end = (P1 - w / 2 - d * .375 - 3 + d * .375, y)
    arrow(start, *([] if y == r1 + 6 else [(tp, y)]), end)
    text(vx + vw + 27, y - 9, op, 19, MUTE)
ys = list(S)
for y in ys:
    w, d, n, lb, _ = S[y]
    slab(P1, y, w, d, UNI, UNI_D, n, lb)
    if y != ys[0]:
        arrow((P1 + w / 2 + 6, y), (P2 - w / 2 - 6, y))
# pyramid pooling on the 1/32 level
bx, by = 1034, ys[0]
arrow((P1 + 38, by), (bx - 8, by))
for i, n in enumerate((1, 2, 3, 6)):
    x, y, q = bx + (i % 2) * 31, by - 29 + (i // 2) * 31, 27
    rect(x, y, q, q, DEC, 3, DEC_D, 1.2)
    o.append('<path d="' + "".join(f"M{x + q * t / n:.1f},{y} v{q} M{x},{y + q * t / n:.1f} h{q} " for t in range(1, n)) + f'" stroke="{DEC_D}" stroke-width="1"/>')
text(bx + 29, by + 54, "PPM", 19, MUTE)
arrow((bx + 66, by), (P2 - 38, by))
for a, b in zip(ys, ys[1:]):
    arrow((P2, a + S[a][1] / 2 + 8), (P2, b - S[b][1] / 2 - 3))
for y in ys:
    w, d, n, lb, _ = S[y]
    slab(P2, y, w, d, DEC, DEC_D, n, lb)
text(P2 + 60, ys[0] - 16, "FPN", 19, MUTE, anchor="start")
# fuse
qx, qy = 1352, (ys[1] + ys[2]) / 2
for y in ys:
    w = S[y][0]
    arrow((P2 + w / 2 + 8, y), (qx - 22, y), (qx - 22, qy), head=False)
arrow((qx - 22, qy), (qx - 2, qy))
slab(qx + 48, qy, 80, 46, DEC, DEC_D, 12, "1/4")
mx2 = W - 30 - 150
arrow((qx + 96, qy), (mx2 - 7, qy))
image(mx2, qy - 75, 150, 150, "mask_patch")
text(mx2 + 75, qy + 104, "512 × 512 × 4", 20, MUTE)

defs = "".join(f'<image id="{n}" width="100" height="100" preserveAspectRatio="none" href="{u}"/>' for n, u in PICTURES.items())
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="\'Segoe UI\',\'Helvetica Neue\',Arial,sans-serif" role="img" aria-label="Architecture of DualPFM-ISE">'
       f'<defs><marker id="a" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto"><path d="M0,0.6 L9.5,5 L0,9.4 Z" fill="{LINE}"/></marker>{defs}</defs>'
       f'<rect width="{W}" height="{H}" fill="#fff"/>' + "\n".join(o) + "</svg>")
if US:
    svg = svg.replace("tumour?", "tumor?").replace(">Tumour<", ">Tumor<").replace(">tumour<", ">tumor<")
OUT.mkdir(parents=True, exist_ok=True)
SVG = OUT / f"{NAME}.svg"
PNG = OUT / f"{NAME}.png"
SVG.write_text(svg, encoding="utf-8")
exe = os.environ.get("CHROME") or next((p for p in (
    shutil.which("google-chrome"), shutil.which("chromium"), r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome") if p and os.path.exists(p)), None)
if exe:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2", f"--user-data-dir={tmp}",
                        f"--window-size={W},{H}", f"--screenshot={PNG.resolve()}", SVG.resolve().as_uri()],
                       check=True, capture_output=True, timeout=60)
    im = Image.open(PNG).convert("RGB")
    assert im.size == (2 * W, 2 * H), im.size
    im.save(PNG, optimize=True)
    if US:
        SVG.unlink()
print("wrote", PNG if exe else f"{SVG} (no browser found, no PNG)")
