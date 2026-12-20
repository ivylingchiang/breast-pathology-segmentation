"""Draw the two diagrams of the overview: the final model (ens_w4) and the experiment pipeline.

mode "page": SVG fragments that take their colours from the dashboard's CSS classes.
mode "file": standalone SVGs with fixed colours and a white background, for PNG export.
Usage: python diagrams.py <out_dir>
"""
import sys
from html import escape
from pathlib import Path

FILE_COL = {"fg": "#1f2328", "muted": "#57606a", "line": "#8c959f", "border": "#d0d7de",
            "panel": "#f6f8fa", "bg": "#ffffff", "enc": "#2f6fdb", "dec": "#d9822b", "inf": "#1a8f66"}
FONT = "'Microsoft JhengHei','Noto Sans TC','PingFang TC',sans-serif"
CLASS_COL = {"other": "#9aa0a6", "invasive": "#d93025", "insitu": "#1a73e8", "normal": "#1e8e3e"}


class SVG:
    def __init__(self, w, h, mode, label):
        self.w, self.h, self.mode, self.label, self.out = w, h, mode, label, []

    # --- styles -------------------------------------------------------------------------
    def box_attr(self, kind):
        if self.mode == "page":
            return f'class="dg-box dg-{kind}"' + (' fill-opacity="0.13"' if kind != "plain" else "")
        if kind == "plain":
            return f'fill="{FILE_COL["panel"]}" stroke="{FILE_COL["border"]}"'
        c = FILE_COL[kind]
        return f'fill="{c}" fill-opacity="0.11" stroke="{c}"'

    def text_attr(self, muted=False, bold=False, size=12):
        w = ' font-weight="600"' if bold else ""
        if self.mode == "page":
            return f'class="{"dg-muted" if muted else "dg-text"}" font-size="{size}"{w}'
        return f'fill="{FILE_COL["muted" if muted else "fg"]}" font-size="{size}"{w}'

    def line_attr(self, dashed=False):
        d = ' stroke-dasharray="5 4"' if dashed else ""
        if self.mode == "page":
            return f'class="dg-line" fill="none" stroke-width="1.4"{d}'
        return f'stroke="{FILE_COL["line"]}" fill="none" stroke-width="1.4"{d}'

    # --- shapes -------------------------------------------------------------------------
    def text(self, x, y, s, anchor="middle", **kw):
        self.out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" {self.text_attr(**kw)}>{escape(s)}</text>')

    def box(self, x, y, w, h, kind, title, lines=(), rx=8):
        self.out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" stroke-width="1.2" {self.box_attr(kind)}/>')
        n = (1 if title else 0) + len(lines)
        top = y + h / 2 - (n * 17) / 2 + 12.5
        cx = x + w / 2
        if title:
            self.text(cx, top, title, bold=True, size=13.5)
            top += 18
        for s in lines:
            self.text(cx, top, s, muted=True, size=12)
            top += 17

    def arrow(self, pts, dashed=False, label=None, lx=None, ly=None, head=True):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        m = ' marker-end="url(#dg-arrow)"' if head else ""
        self.out.append(f'<path d="{d}" {self.line_attr(dashed)}{m}/>')
        if label:
            self.text(lx, ly, label, muted=True, size=11.5)

    def plus(self, x, y):
        a = self.line_attr()
        fill = 'class="dg-bg"' if self.mode == "page" else f'fill="{FILE_COL["bg"]}"'
        self.out.append(f'<circle cx="{x}" cy="{y}" r="7" {fill} {a.replace("fill=\"none\" ", "")}/>')
        self.out.append(f'<path d="M{x-4},{y} L{x+4},{y} M{x},{y-4} L{x},{y+4}" {a}/>')

    def swatch(self, x, y, color, s):
        self.out.append(f'<rect x="{x}" y="{y - 10}" width="12" height="12" rx="2" fill="{color}"/>')
        self.text(x + 17, y, s, anchor="start", muted=True, size=11.5)

    def section(self, x, y, s):
        self.text(x, y, s, anchor="start", bold=True, size=15)

    def render(self, title=None):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
                f'role="img" aria-label="{escape(self.label)}"')
        if self.mode == "page":
            head += ' class="dg-svg">'
            arrow_fill = 'fill="currentColor"'
        else:
            head += f' width="{self.w}" height="{self.h}" font-family="{FONT}">'
            arrow_fill = f'fill="{FILE_COL["line"]}"'
        defs = ('<defs><marker id="dg-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" {arrow_fill}/></marker></defs>')
        body = []
        if self.mode == "file":
            body.append(f'<rect width="{self.w}" height="{self.h}" fill="{FILE_COL["bg"]}"/>')
            if title:
                body.append(f'<text x="20" y="34" font-size="20" font-weight="700" fill="{FILE_COL["fg"]}">{escape(title)}</text>')
        return head + defs + "".join(body) + "".join(self.out) + "</svg>"


def model_diagram(mode):
    top = 60 if mode == "file" else 0
    s = SVG(1200, 670 + top, mode, "最終模型 ens_w4：兩個病理基礎模型（UNI2-h、H-optimus-0），各自接特徵金字塔與 "
            "UPerNet decoder；推論時每個模型做 8 種 D4 TTA，兩個模型的機率平均後取 argmax，再拼回整個 ROI。")
    o = top
    # Section A: one member
    s.section(20, o + 24, "A. 每個成員：病理基礎模型 encoder + UPerNet（兩個成員結構相同，只差 encoder）")
    y0 = o + 50
    s.box(20, y0 + 70, 120, 110, "plain", "輸入 patch", ["512×512×3", "ImageNet 正規化"])
    s.arrow([(140, y0 + 125), (168, y0 + 125)])
    s.box(170, y0 + 70, 140, 110, "plain", "前處理", ["換成 encoder 的", "mean / std", "pad 到 518×518"])
    s.arrow([(310, y0 + 125), (338, y0 + 125)])
    # encoder with blocks; 4 tapped blocks feed the pyramid
    ex, ey, ew, eh = 340, y0, 250, 252
    s.box(ex, ey, ew, eh, "enc", "", [])
    s.text(ex + ew / 2, ey + 22, "ViT encoder（預訓練）", bold=True, size=13.5)
    s.text(ex + ew / 2, ey + 39, "patch 14 → 37×37 tokens · 1536 ch", muted=True, size=11.5)
    nb, bx0, bw, gap = 12, ex + 22, 11, 6
    taps = [2, 5, 8, 11]
    tap_y = [y0 + 65, y0 + 105, y0 + 145, y0 + 185]
    solid = s.box_attr("enc").replace("0.13", "1").replace("0.11", "1")
    light = s.box_attr("enc").replace("0.13", "0.30").replace("0.11", "0.30")
    for i in range(nb):
        s.out.append(f'<rect x="{bx0 + i * (bw + gap)}" y="{ey + 50}" width="{bw}" height="150" rx="2" {light}/>')
    px = 650
    for t, ty in zip(taps, tap_y):
        bxc = bx0 + t * (bw + gap) + bw / 2
        s.arrow([(bxc, ty), (px - 2, ty)])
        s.out.append(f'<circle cx="{bxc}" cy="{ty}" r="4" {solid}/>')
    s.text(ex + ew / 2, ey + 222, "UNI2-h：24 層，取 5 / 11 / 17 / 23", muted=True, size=11.5)
    s.text(ex + ew / 2, ey + 240, "H-optimus-0：40 層，取 9 / 19 / 29 / 39", muted=True, size=11.5)
    # pyramid
    s.text(px + 75, y0 + 38, "特徵金字塔（256 ch）", bold=True, size=13)
    pyr = [("2× ConvT", "1/4"), ("1× ConvT", "1/8"), ("1×1 conv", "1/16"), ("MaxPool", "1/32")]
    for (op, scale), ty in zip(pyr, tap_y):
        s.box(px, ty - 18, 150, 36, "dec", "", [])
        s.text(px + 12, ty + 4.5, op, anchor="start", size=12.5)
        s.text(px + 138, ty + 4.5, scale, anchor="end", muted=True, size=12.5)
    # CNN adapter (optional)
    s.box(340, y0 + 272, 250, 46, "plain", "", [])
    s.text(465, y0 + 291, "CNN adapter（選用）", bold=True, size=12.5)
    s.text(465, y0 + 308, "只在 frzad 實驗；最終模型沒有", muted=True, size=11.5)
    s.arrow([(80, y0 + 180), (80, y0 + 295), (338, y0 + 295)], dashed=True)
    s.arrow([(590, y0 + 295), (620, y0 + 295), (620, tap_y[1] + 7)], dashed=True, head=False)
    s.arrow([(620, tap_y[1] - 7), (620, tap_y[0] + 7)], dashed=True, head=False)
    s.plus(620, tap_y[0])
    s.plus(620, tap_y[1])
    # decoder and head
    dx = 840
    for ty in tap_y:
        s.arrow([(px + 150, ty), (dx - 2, ty)])
    s.box(dx, y0 + 40, 160, 170, "dec", "UPerNet decoder", ["PPM（1/32 層）", "FPN 由上往下融合", "4 層合併", "→ 1/4 解析度", "256 ch"])
    s.arrow([(1000, y0 + 125), (1028, y0 + 125)])
    s.box(1030, y0 + 70, 150, 110, "dec", "Seg head", ["1×1 conv → 4 類", "×4 上採樣", "裁掉 pad → 512×512"])
    # legend for section A
    ly = y0 + 348
    s.out.append(f'<rect x="20" y="{ly - 11}" width="14" height="14" rx="3" stroke-width="1.2" {s.box_attr("enc")}/>')
    s.text(40, ly + 1, "預訓練 encoder（用小學習率微調）", anchor="start", muted=True, size=11.5)
    s.out.append(f'<rect x="270" y="{ly - 11}" width="14" height="14" rx="3" stroke-width="1.2" {s.box_attr("dec")}/>')
    s.text(290, ly + 1, "從頭訓練（decoder 學習率 ×10）", anchor="start", muted=True, size=11.5)
    s.text(530, ly + 1, "訓練：512 crop · D4 增強 · cross-entropy · 6 epochs · AdamW · layer decay · bf16 · EMA 0.999",
           anchor="start", muted=True, size=11.5)

    # Section B: inference of ens_w4
    o2 = o + 440
    s.section(20, o2 + 4, "B. 最終模型 ens_w4 的推論：2 個成員 × 8 種 TTA，機率平均")
    yb = o2 + 30
    s.box(20, yb + 60, 120, 80, "plain", "ROI", ["切成 512 px", "patch"])
    lanes = [(yb + 20, "UNI2-h + UPerNet"), (yb + 110, "H-optimus-0 + UPerNet")]
    for ly2, name in lanes:
        s.box(180, ly2, 140, 70, "inf", "D4 TTA ×8", ["翻轉 + 旋轉"])
        s.box(350, ly2, 210, 70, "enc", name, ["seed 43 · final.pt"])
        s.box(590, ly2, 150, 70, "inf", "softmax", ["8 個結果平均"])
        s.arrow([(320, ly2 + 35), (348, ly2 + 35)])
        s.arrow([(560, ly2 + 35), (588, ly2 + 35)])
    s.arrow([(140, yb + 100), (158, yb + 100), (158, yb + 55), (178, yb + 55)])
    s.arrow([(158, yb + 100), (158, yb + 145), (178, yb + 145)])
    s.box(790, yb + 60, 150, 80, "inf", "機率平均", ["2 個成員等權重", "不加 class bias"])
    s.arrow([(740, yb + 55), (765, yb + 55), (765, yb + 85), (788, yb + 85)])
    s.arrow([(740, yb + 145), (765, yb + 145), (765, yb + 115), (788, yb + 115)])
    s.arrow([(940, yb + 100), (968, yb + 100)])
    s.box(970, yb + 60, 90, 80, "inf", "argmax", ["4 類 mask"])
    s.arrow([(1060, yb + 100), (1078, yb + 100)])
    s.box(1080, yb + 60, 100, 80, "inf", "拼回", ["整個 ROI"])
    for i, (c, n) in enumerate([("other", "Other"), ("invasive", "Invasive"), ("insitu", "In situ"),
                                ("normal", "Normal gland")]):
        s.swatch(800 + i * 98, yb + 175, CLASS_COL[c], n)
    return s.render("最終模型 ens_w4 架構（UNI2-h + H-optimus-0，各接 UPerNet）")


def pipeline_diagram(mode):
    top = 60 if mode == "file" else 0
    s = SVG(1200, 330 + top, mode, "實驗流程：plan 定 stage 與決策規則，runner 在 RTX 5090 上排程訓練與推論，"
            "ensemble.py 從候選池選成員，decide_final.py 用兩個檢查決定是否換最終模型，evaluate.py 對對照組做 "
            "paired patient bootstrap，Test 只跑一次。")
    o = top
    r1 = [("plan_wN.py", ["每週的 stage 與優先序", "P0 / P1 / P2", "自動決策規則與門檻"]),
          ("runner.py", ["依 DEADLINE 排程", "OOM 時 batch 減半重試", "中斷後可續跑"]),
          ("train.py（RTX 5090）", ["bf16 · EMA · grad ckpt", "→ best.pt / final.pt", "權重備份到 HF 私有庫"]),
          ("predict.py", ["plain / tta / slide /", "tta_slide 四種推論", "→ 每像素機率 .npy"])]
    w1, g1 = 260, 40
    for i, (t, ls) in enumerate(r1):
        x = 20 + i * (w1 + g1)
        s.box(x, o + 20, w1, 100, "enc" if i == 2 else "plain", t, ls)
        if i:
            s.arrow([(x - g1, o + 70), (x - 2, o + 70)])
    r2 = [("ensemble.py", ["greedy 從候選池選成員", "class bias 要過", "held-out 檢查"]),
          ("decide_final.py", ["A：paired bootstrap", "CI 不含 0", "B：半數病人重選仍贏"]),
          ("outputs/final", ["目前 = ens_w4", "（12/12 起）"]),
          ("evaluate.py", ["完整指標面板", "對照組 paired", "patient bootstrap"]),
          ("Test", ["最終模型 + 對照組", "只跑一次（12/16）", "之後不再改"])]
    w2, g2 = 200, 40
    for i, (t, ls) in enumerate(r2):
        x = 20 + i * (w2 + g2)
        kind = "inf" if i == 2 else "dec" if i == 4 else "plain"
        s.box(x, o + 200, w2, 100, kind, t, ls)
        if i:
            s.arrow([(x - g2, o + 250), (x - 2, o + 250)])
    s.arrow([(1050, o + 120), (1050, o + 160), (120, o + 160), (120, o + 198)])
    s.text(585, o + 152, "所有 run × 推論模式 = 候選池", muted=True, size=11.5)
    return s.render("實驗流程（自動排程與決策）")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("model", model_diagram), ("pipeline", pipeline_diagram)):
        for mode in ("page", "file"):
            (out / f"{name}_{mode}.svg").write_text(fn(mode), encoding="utf-8")
    print("ok")
