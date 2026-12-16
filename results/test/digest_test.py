"""Validation vs Test digest for the final model and the control (run on the 5090, read-only).
usage: python digest_test.py ~/eval_w4_final_validation.json ~/ML2026-Pathology-Segmentation/outputs/evaluation_test.json
"""
import json
import sys

val = json.load(open(sys.argv[1]))
tst = json.load(open(sys.argv[2]))
NAMES = {0: "Other", 1: "Invasive", 2: "In situ", 3: "Normal"}


def final_key(d):
    return next(k for k in d["sources"] if k.startswith("outputs/final") and "before" not in k)


def ctrl_keys(d):
    return [k for k in d["sources"] if "t1_sf2_r0" in k]


def mean(d, keys, m):
    xs = [d["sources"][k][m] for k in keys if m in d["sources"][k]]
    return sum(xs) / len(xs) if xs else float("nan")


fv, ft = final_key(val), final_key(tst)
cv, ct = ctrl_keys(val), ctrl_keys(tst)
print("test sources:", list(tst["sources"]))
print("test baseline:", tst.get("baseline"))
rows = ["mIoU", "IoU_0", "IoU_1", "IoU_2", "IoU_3", "mDice", "pixel_acc", "tumour_Dice", "mIoU_3class",
        "insitu_as_invasive", "min_IoU"]
print(f"\n{'metric':20s} {'final val':>9s} {'final test':>10s} {'test CI95':>17s} {'ctrl val':>9s} {'ctrl test':>9s}")
for m in rows:
    ci = tst["sources"][ft].get("ci95", {}).get(m)
    cis = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
    label = m + (f" ({NAMES[int(m[-1])]})" if m.startswith("IoU_") else "")
    print(f"{label:20s} {val['sources'][fv].get(m, float('nan')):9.4f} {tst['sources'][ft].get(m, float('nan')):10.4f} "
          f"{cis:>17s} {mean(val, cv, m):9.4f} {mean(tst, ct, m):9.4f}")
print("\ncontrol seeds on test:", {k.split('/')[-2] if '/' in k else k: round(tst['sources'][k]['mIoU'], 4) for k in ct})

print("\nDelta final - control (paired patient bootstrap), validation -> test")
dv, dt = val["deltas"][fv], tst["deltas"][ft]
for m in dt:
    a, b = dv.get(m), dt[m]
    if not isinstance(b, dict) or "delta" not in b:
        continue
    va = f"{a['delta']:+.4f} [{a['ci95'][0]:+.3f}, {a['ci95'][1]:+.3f}]" if isinstance(a, dict) else ""
    print(f"  {m:22s} val {va:32s} test {b['delta']:+.4f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}]"
          f"{'  CI>0' if b['ci95'][0] > 0 else ('  CI<0' if b['ci95'][1] < 0 else '')}")

print("\nper source (final, test):")
for src, v in tst["sources"][ft].get("per_source", {}).items():
    vv = val["sources"][fv].get("per_source", {}).get(src, {})
    print(f"  {src:5s} mIoU test {v['mIoU']:.4f} (val {vv.get('mIoU', float('nan')):.4f})  "
          f"In situ {v.get('IoU_2', float('nan')):.3f} (val {vv.get('IoU_2', float('nan')):.3f})")
reg = tst["sources"][ft].get("regions", {})
print("\nregions (final, test):", {k: round(reg[k], 3) for k in ("mBF", "lesion_F1_2", "lesion_F1_3") if k in reg})
for k in ("per_roi", "per_patient"):
    x = tst["sources"][ft].get(k)
    if isinstance(x, dict):
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in list(x.items())[:6]})
