"""Architecture of the final model DualPFM-ISE (internal name ens_w7, 2026-12-20), in English.
DualPFM-ISE = the two base models (Dual PFM), inferred with overlapping 512 px windows + a 0.75 scale pass,
+ the In Situ Expert, which decides the In situ share of the tumour, + the In situ filter.
Uses the SVG helper diagrams.py next to this file.

    python arch_ens_w7.py [out_dir]    # default: docs/figures/ens_w7/ of the repository

Writes 00_architecture.svg and 00_architecture.png (resvg-py, Segoe UI; any sans-serif font works).
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # diagrams.py, the SVG helper, sits next to this file
import diagrams  # noqa: E402
from diagrams import FILE_COL, SVG  # noqa: E402

FONT_NAME = "Segoe UI"
diagrams.FONT = f"'{FONT_NAME}','Helvetica Neue',Arial,sans-serif"
FILE_COL["new"] = "#7c3aed"
W, H = 1400, 960
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[2] / "docs" / "figures" / "ens_w7"
TEST_FINAL = 0.6012  # Test run once on 2026-12-20 (results/final_w7/out/metrics_test.json)


def table(s, x0, y0, cols, rows, widths):
    y = y0
    for i, c in enumerate(cols):
        s.text(x0 + sum(widths[:i]) + 10, y, c, anchor="start", bold=True, size=12.5)
    s.out.append(f'<path d="M{x0},{y + 9} L{x0 + sum(widths)},{y + 9}" stroke="{FILE_COL["border"]}" stroke-width="1.2"/>')
    for r in rows:
        y += 27
        for i, c in enumerate(r):
            s.text(x0 + sum(widths[:i]) + 10, y, c, anchor="start", muted=i > 0, bold=i == 0, size=12)
        s.out.append(f'<path d="M{x0},{y + 9} L{x0 + sum(widths)},{y + 9}" stroke="{FILE_COL["border"]}" stroke-width="0.8"/>')
    return y


def diagram():
    s = SVG(W, H, "file", "DualPFM-ISE: two base models, inferred with overlapping 512 px windows at two scales, decide "
            "Other, Normal gland and the tumour probability; three UNI2-h models trained on 1024 px crops with a subtype loss "
            "decide the In situ share of the tumour; after stitching the ROI, the In situ filter removes small or uncertain "
            "In situ regions.")
    o = 60
    # ------------------------------------------------------------ A. one model
    s.section(20, o + 24, "A. One model: pretrained pathology ViT encoder + UPerNet decoder "
                          "(all 5 models alike; only the encoder and the training input differ)")
    y0 = o + 48
    bh = 96
    blocks = [(20, 130, "plain", "Input window", ["512×512×3", "512 px in training", "and inference"]),
              (180, 150, "plain", "Preprocessing", ["encoder's own", "mean / std", "pad to 518×518"]),
              (360, 250, "enc", "ViT encoder (pretrained)", ["patch 14 → 37×37 tokens", "outputs of 4 blocks",
                                                            "UNI2-h: 5 / 11 / 17 / 23", "H-optimus-0: 9 / 19 / 29 / 39"]),
              (640, 190, "dec", "Feature pyramid (256 ch)", ["2× ConvT → 1/4", "1× ConvT → 1/8", "1×1 conv → 1/16",
                                                            "MaxPool → 1/32"]),
              (860, 190, "dec", "UPerNet decoder", ["PPM (1/32 level)", "FPN, top-down fusion", "4 levels → 1/4 resolution"]),
              (1080, 300, "dec", "Segmentation head", ["1×1 conv → 4-class logits", "×4 upsampling, pad cropped",
                                                       "→ 512×512×4 softmax probabilities"])]
    for i, (x, w, kind, t, ls) in enumerate(blocks):
        s.box(x, y0, w, bh + (12 if kind == "enc" else 0), kind, t, ls)
        if i:
            px = blocks[i - 1][0] + blocks[i - 1][1]
            s.arrow([(px, y0 + bh / 2), (x - 2, y0 + bh / 2)])
    ty = table(s, 20, y0 + 150,
               ["Model", "Encoder", "Training input", "Loss", "Seeds"],
               [["Dual PFM, base model 1", "UNI2-h (ViT-H/14, 24 blocks)", "512 px patch", "cross-entropy", "43"],
                ["Dual PFM, base model 2", "H-optimus-0 (ViT-g/14, 40 blocks, 1.1B)", "512 px patch", "cross-entropy", "43"],
                ["In Situ Expert ×3", "UNI2-h (ViT-H/14)", "1024 px ROI crop (full resolution)",
                 "CE + 0.5 × Invasive / In situ CE (In situ weight ×2)", "42 / 43 / 44"]],
               [180, 320, 260, 480, 120])
    s.text(20, ty + 30, "Shared recipe: Train split only · 6 epochs · encoder LR 5e-5 (decoder ×10) · layer decay · "
                        "D4 augmentation · AdamW · bf16 · EMA 0.999 · last epoch (final.pt)",
           anchor="start", muted=True, size=12)
    s.text(20, ty + 50, "The subtype loss uses only the pixels labelled Invasive or In situ, and only those two logits: "
                        "it trains the model to tell which part of the tumour is In situ. "
                        "The last step in C retrains nothing; it changes only how the base models are inferred.",
           anchor="start", muted=True, size=12)

    # ------------------------------------------------------------ B. inference
    o2 = ty + 100
    s.section(20, o2, "B. Inference: the base models decide what is tumour, the In Situ Expert decides how much of it "
                      "is In situ, and the stitched ROI is filtered")
    yb = o2 + 26
    top, bot = yb + 10, yb + 130          # lane tops, lane height 80
    lh = 80
    X = dict(roi=(20, 100), tta=(140, 180), mdl=(338, 184), out=(540, 236), fus=(798, 204), sti=(1022, 76), flt=(1116, 264))
    R = lambda k: X[k][0] + X[k][1]
    s.box(X["roi"][0], yb + 60, X["roi"][1], 90, "plain", "ROI", ["whole H&E", "image"])
    sx = R("roi") + 10
    s.arrow([(R("roi"), yb + 105), (sx, yb + 105), (sx, top + lh / 2), (X["tta"][0] - 2, top + lh / 2)])
    s.arrow([(sx, yb + 105), (sx, bot + lh / 2), (X["tta"][0] - 2, bot + lh / 2)])
    lanes = [(top, ("new", "512 px windows × 2 scales", ["overlap, stride 256", "Gaussian weights + D4 TTA",
                                                         "mean of scales 1.0 and 0.75"]),
              "Dual PFM (2 base models)", ["UNI2-h + H-optimus-0"], "Average probabilities → p",
              ["per pixel: overlapping windows", "× 8 D4 views × 2 scales", "p = 4-class probabilities"]),
             (bot, ("inf", "512 px patches + D4 ×8", ["no overlap", "flips + rotations"]),
              "In Situ Expert ×3", ["UNI2-h · 1024 px + subtype loss"], "In situ share r",
              ["3 models × 8 views = 24 outputs → q", "r = q_IS ÷ (q_Inv + q_IS)"])]
    for y, (tkind, tname, tlines), mname, mlines, oname, olines in lanes:
        s.box(X["tta"][0], y, X["tta"][1], lh, tkind, tname, tlines)
        s.arrow([(R("tta"), y + lh / 2), (X["mdl"][0] - 2, y + lh / 2)])
        s.box(X["mdl"][0], y, X["mdl"][1], lh, "enc", mname, mlines)
        s.arrow([(R("mdl"), y + lh / 2), (X["out"][0] - 2, y + lh / 2)])
        s.box(X["out"][0], y, X["out"][1], lh, "inf", oname, olines)
    fx, fw = X["fus"]
    s.box(fx, top, fw, bot + lh - top, "inf", "Fusion (per pixel)",
          ["Other, Normal gland: from p", "tumour = p_Inv + p_IS", "Invasive = tumour × (1 − r)", "In situ = tumour × r",
           "→ argmax, no class bias"])
    mx = R("out") + 11
    s.arrow([(R("out"), top + lh / 2), (mx, top + lh / 2), (mx, yb + 75), (fx - 2, yb + 75)])
    s.arrow([(R("out"), bot + lh / 2), (mx, bot + lh / 2), (mx, yb + 135), (fx - 2, yb + 135)])
    gx = X["sti"][0]
    s.arrow([(fx + fw, yb + 105), (gx - 2, yb + 105)])
    s.box(gx, yb + 65, X["sti"][1], 80, "inf", "Stitch", ["whole ROI"])
    nx, nw = X["flt"]
    s.arrow([(R("sti"), yb + 105), (nx - 2, yb + 105)])
    s.box(nx, top - 20, nw, bot + lh - top + 40, "inf", "In situ filter",
          ["Each 8-connected In situ region", "smaller than 2000 px, or with", "a mean r below 0.8, is relabelled",
           "as its most likely other class.", "It uses only the prediction and", "its position, never the data source."])
    oy = bot + lh + 50
    s.arrow([(nx + nw / 2, bot + lh + 20), (nx + nw / 2, oy - 2)])
    s.box(nx, oy, nw, 56, "plain", "Final 4-class mask", ["whole ROI"])
    s.text(20, bot + lh + 40, "With windows, each pixel of the base models also sees tissue beyond its patch border "
                              "(the windows overlap by half),",
           anchor="start", muted=True, size=12)
    s.text(20, bot + lh + 58, "and the 0.75 scale lets one window cover about 683 px of the original image. "
                              "The In Situ Expert keeps per-patch inference (windows made it worse).",
           anchor="start", muted=True, size=12)
    # ------------------------------------------------------------ C. what each step adds
    cy = oy + 56 + 34
    s.section(20, cy, "C. mIoU after each step (Validation / Test; every choice was made on Validation, "
                      "Test only measures the result)")
    steps = [("Dual PFM (2 base models)", "0.625 / 0.565", "In situ IoU 0.227 / 0.271", 262, "plain"),
             ("+ In Situ Expert (fusion)", "0.655 / 0.589", "In situ IoU 0.344 / 0.366", 300, "plain"),
             ("+ In situ filter", "0.665 / 0.595", "per-ROI mean mIoU 0.710 / 0.709", 330, "plain"),
             ("+ windows at 2 scales = DualPFM-ISE", f"0.672 / {TEST_FINAL:.3f}",
              "Normal gland IoU 0.765 → 0.785 / 0.460 → 0.481", 378, "new")]
    x, ry = 20, cy + 22
    for i, (n, v, extra, w, kind) in enumerate(steps):
        s.box(x, ry, w, 70, kind, n, [v, extra])
        if i < len(steps) - 1:
            s.arrow([(x + w, ry + 35), (x + w + 28, ry + 35)])
        x += w + 30
    ly = ry + 70 + 40
    for (kind, label), lx in zip([("enc", "Pretrained encoder (fine-tuned with a small LR)"),
                                  ("dec", "Decoder / head trained from scratch"),
                                  ("inf", "Inference step (no training)"), ("new", "Last step (DualPFM-ISE)")],
                                 (20, 330, 590, 790)):
        s.out.append(f'<rect x="{lx}" y="{ly - 11}" width="14" height="14" rx="3" stroke-width="1.2" {s.box_attr(kind)}/>')
        s.text(lx + 20, ly + 1, label, anchor="start", muted=True, size=11.5)
    s.h = ly + 24
    return s.render("DualPFM-ISE: Dual Pathology Foundation Model ensemble + In Situ Expert")


def export(svg_path, png_path, zoom=2):
    """Render with resvg (pip install resvg-py), using the system fonts."""
    import resvg_py
    png = resvg_py.svg_to_bytes(svg_path=str(svg_path), zoom=zoom, font_family=FONT_NAME,
                                sans_serif_family=FONT_NAME, background="white")
    Path(png_path).write_bytes(bytes(png))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    svg = OUT / "00_architecture.svg"
    svg.write_text(diagram(), encoding="utf-8")
    export(svg, OUT / "00_architecture.png")
    print("wrote", svg.with_suffix(".png"))
