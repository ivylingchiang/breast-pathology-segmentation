"""Architecture of the final model ens_w7 (2026-12-20): filtered ens_w6 whose two base members are inferred with
overlapping 512 px windows + a 0.75 scale pass. Uses the SVG helper diagrams.py next to this file.
Writes 00_ens_w7_架構圖.svg and .png (resvg-py, Microsoft JhengHei).

TEST_W7 is None until ens_w7's single Test run; then set it to the Test mIoU and rerun.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # diagrams.py, the SVG helper, sits next to this file
from diagrams import FILE_COL, SVG  # noqa: E402

FILE_COL["new"] = "#7c3aed"
W, H = 1400, 960
TEST_W7 = 0.6012  # Test run once on 2026-12-20 (~/final_w7/out/metrics_test.json)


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
    s = SVG(W, H, "file", "最終模型 DualPFM-ISE（內部名稱 ens_w7，2026-12-20）：兩個主模型以 512 px 重疊滑窗 + 0.75 尺度推論，決定 Other、Normal gland 與腫瘤機率；"
            "三個 1024 px + 亞型 loss 的 UNI2-h 決定腫瘤內 In situ 的比例；拼回 ROI 後，In situ 過濾器刪掉小或不確定的 In situ 區塊。")
    o = 60
    # ------------------------------------------------------------ A. one member
    s.section(20, o + 24, "A. 每個模型的結構：病理基礎模型 ViT encoder + UPerNet decoder（5 個模型都一樣，只差 encoder 與訓練資料）")
    y0 = o + 48
    bh = 96
    blocks = [(20, 130, "plain", "輸入視窗", ["512×512×3", "訓練與推論都 512 px"]),
              (180, 150, "plain", "前處理", ["換成 encoder 的", "mean / std", "pad 到 518×518"]),
              (360, 250, "enc", "ViT encoder（預訓練）", ["patch 14 → 37×37 tokens", "取 4 個 block 的輸出", "UNI2-h：5 / 11 / 17 / 23",
                                                         "H-optimus-0：9 / 19 / 29 / 39"]),
              (640, 190, "dec", "特徵金字塔（256 ch）", ["2× ConvT → 1/4", "1× ConvT → 1/8", "1×1 conv → 1/16", "MaxPool → 1/32"]),
              (860, 190, "dec", "UPerNet decoder", ["PPM（1/32 層）", "FPN 由上往下融合", "4 層合併 → 1/4 解析度"]),
              (1080, 300, "dec", "Seg head", ["1×1 conv → 4 類 logits", "×4 上採樣、裁掉 pad", "→ 512×512×4 softmax 機率"])]
    for i, (x, w, kind, t, ls) in enumerate(blocks):
        s.box(x, y0, w, bh + (12 if kind == "enc" else 0), kind, t, ls)
        if i:
            px = blocks[i - 1][0] + blocks[i - 1][1]
            s.arrow([(px, y0 + bh / 2), (x - 2, y0 + bh / 2)])
    ty = table(s, 20, y0 + 150,
               ["模型", "encoder", "訓練輸入", "loss", "seed"],
               [["Dual PFM 主模型 1", "UNI2-h（ViT-H/14，24 層）", "512 px patch", "cross-entropy", "43"],
                ["Dual PFM 主模型 2", "H-optimus-0（ViT-g/14，40 層，1.1B）", "512 px patch", "cross-entropy", "43"],
                ["In Situ Expert ×3", "UNI2-h（ViT-H/14）", "1024 px ROI crop（原解析度）",
                 "CE + 0.5 × Invasive / In situ CE（In situ 權重 ×2）", "42 / 43 / 44"]],
               [170, 330, 260, 480, 120])
    s.text(20, ty + 30, "共同設定：6 epochs · encoder LR 5e-5（decoder ×10）· layer decay · D4 增強 · AdamW · bf16 · EMA 0.999 · 用最後一個 epoch（final.pt）",
           anchor="start", muted=True, size=12)
    s.text(20, ty + 50, "亞型 loss 只看真實標註為 Invasive 或 In situ 的像素，只用這兩類的 logits，專門訓練「腫瘤裡哪些是 In situ」。"
           "DualPFM-ISE 沒有重新訓練：5 個模型、權重與 ens_w6 完全相同。",
           anchor="start", muted=True, size=12)

    # ------------------------------------------------------------ B. inference
    o2 = ty + 100
    s.section(20, o2, "B. 推論：主模型在整張 ROI 上滑窗決定「是不是腫瘤」，In Situ Expert 決定「腫瘤裡多少是 In situ」，拼回 ROI 後再過濾 In situ 區塊")
    yb = o2 + 26
    top, bot = yb + 10, yb + 130          # lane tops, lane height 80
    lh = 80
    X = dict(roi=(20, 100), tta=(140, 168), mdl=(326, 196), out=(540, 222), fus=(790, 212), sti=(1022, 76), flt=(1116, 264))
    R = lambda k: X[k][0] + X[k][1]
    s.box(X["roi"][0], yb + 60, X["roi"][1], 90, "plain", "ROI", ["整張 H&E", "影像"])
    sx = R("roi") + 10
    s.arrow([(R("roi"), yb + 105), (sx, yb + 105), (sx, top + lh / 2), (X["tta"][0] - 2, top + lh / 2)])
    s.arrow([(sx, yb + 105), (sx, bot + lh / 2), (X["tta"][0] - 2, bot + lh / 2)])
    lanes = [(top, ("new", "512 滑窗 × 2 尺度", ["重疊 512 px，stride 256", "Gaussian 加權 + D4 TTA", "尺度 1.0 與 0.75 平均"]),
              "Dual PFM（2 個主模型）", ["UNI2-h + H-optimus-0"], "機率平均 → p", ["每個像素由多個重疊視窗", "× 8 方向 × 2 尺度平均", "p = 4 類機率"]),
             (bot, ("inf", "512 px patch + D4 ×8", ["不重疊切塊", "翻轉 + 旋轉"]),
              "In Situ Expert ×3", ["UNI2-h · 1024 px + 亞型 loss"], "In situ 比例 r", ["3 模型 × 8 = 24 個結果 → q",
                                                                                "r = q_IS ÷ (q_Inv + q_IS)"])]
    for y, (tkind, tname, tlines), mname, mlines, oname, olines in lanes:
        s.box(X["tta"][0], y, X["tta"][1], lh, tkind, tname, tlines)
        s.arrow([(R("tta"), y + lh / 2), (X["mdl"][0] - 2, y + lh / 2)])
        s.box(X["mdl"][0], y, X["mdl"][1], lh, "enc", mname, mlines)
        s.arrow([(R("mdl"), y + lh / 2), (X["out"][0] - 2, y + lh / 2)])
        s.box(X["out"][0], y, X["out"][1], lh, "inf", oname, olines)
    fx, fw = X["fus"]
    s.box(fx, top, fw, bot + lh - top, "inf", "融合（每個像素）",
          ["Other、Normal gland：照用 p", "腫瘤 = p_Inv + p_IS", "Invasive = 腫瘤 × (1 − r)", "In situ = 腫瘤 × r",
           "→ argmax，不加 class bias"])
    mx = R("out") + 14
    s.arrow([(R("out"), top + lh / 2), (mx, top + lh / 2), (mx, yb + 75), (fx - 2, yb + 75)])
    s.arrow([(R("out"), bot + lh / 2), (mx, bot + lh / 2), (mx, yb + 135), (fx - 2, yb + 135)])
    gx = X["sti"][0]
    s.arrow([(fx + fw, yb + 105), (gx - 2, yb + 105)])
    s.box(gx, yb + 65, X["sti"][1], 80, "inf", "拼回", ["整個 ROI"])
    nx, nw = X["flt"]
    s.arrow([(R("sti"), yb + 105), (nx - 2, yb + 105)])
    s.box(nx, top - 20, nw, bot + lh - top + 40, "inf", "In situ 過濾器（12/19）",
          ["每個 8 連通的 In situ 區塊，", "只要面積 < 2000 px，", "或區塊內平均 r < 0.8，", "就整塊改成 In situ 以外",
           "機率最高的類別。", "只看預測與位置，", "不看資料來源。"])
    oy = bot + lh + 50
    s.arrow([(nx + nw / 2, bot + lh + 20), (nx + nw / 2, oy - 2)])
    s.box(nx, oy, nw, 56, "plain", "最終 4 類 mask", ["整個 ROI"])
    s.text(20, bot + lh + 40, "主模型改滑窗後，每個像素看得到 patch 邊界外的組織（視窗重疊一半），",
           anchor="start", muted=True, size=12)
    s.text(20, bot + lh + 58, "另一個 0.75 倍縮小的尺度讓視窗涵蓋約 683 px 原圖；In Situ Expert 維持原本的 patch 推論（改滑窗反而變差）。",
           anchor="start", muted=True, size=12)
    # ------------------------------------------------------------ C. what each step adds
    cy = oy + 56 + 34
    s.section(20, cy, "C. 每一步的 mIoU（Validation / Test；模型與設定只用 Validation 選，Test 只量最後結果）")
    t7 = f"{TEST_W7:.3f}" if TEST_W7 is not None else "Test 待跑"
    steps = [("ens_w4（主模型 2 個）", "0.625 / 0.565", "In situ IoU 0.227 / 0.271", 262, "plain"),
             ("+ In Situ Expert 融合（12/18）", "0.655 / 0.589", "In situ IoU 0.344 / 0.366", 300, "plain"),
             ("+ In situ 過濾器（ens_w6，12/19）", "0.665 / 0.595", "每張 ROI 平均 mIoU 0.710 / 0.709", 330, "plain"),
             ("+ 主模型滑窗 + 0.75 尺度 = DualPFM-ISE", f"0.672 / {t7}", "Normal gland IoU 0.765 → 0.785 / 0.460 → 0.481", 378, "new")]
    x, ry = 20, cy + 22
    for i, (n, v, extra, w, kind) in enumerate(steps):
        s.box(x, ry, w, 70, kind, n, [v, extra])
        if i < len(steps) - 1:
            s.arrow([(x + w, ry + 35), (x + w + 28, ry + 35)])
        x += w + 30
    ly = ry + 70 + 40
    for (kind, label), lx in zip([("enc", "預訓練 encoder（小學習率微調）"), ("dec", "從頭訓練的 decoder / head"),
                                  ("inf", "推論步驟（不訓練）"), ("new", "12/20 改變（DualPFM-ISE）")], (20, 260, 470, 640)):
        s.out.append(f'<rect x="{lx}" y="{ly - 11}" width="14" height="14" rx="3" stroke-width="1.2" {s.box_attr(kind)}/>')
        s.text(lx + 20, ly + 1, label, anchor="start", muted=True, size=11.5)
    s.h = ly + 24
    return s.render("最終模型 DualPFM-ISE 架構：Dual Pathology Foundation Model ensemble + In Situ Expert（內部名稱 ens_w7）")


def export(svg_path, png_path, zoom=2):
    """Render with resvg (pip install resvg-py), using the system fonts (Microsoft JhengHei for Chinese)."""
    import resvg_py
    png = resvg_py.svg_to_bytes(svg_path=str(svg_path), zoom=zoom, font_family="Microsoft JhengHei",
                                sans_serif_family="Microsoft JhengHei", background="white")
    Path(png_path).write_bytes(bytes(png))


if __name__ == "__main__":
    svg = HERE / "00_ens_w7_架構圖.svg"
    svg.write_text(diagram(), encoding="utf-8")
    export(svg, HERE / "00_ens_w7_架構圖.png")
    print("ok")
