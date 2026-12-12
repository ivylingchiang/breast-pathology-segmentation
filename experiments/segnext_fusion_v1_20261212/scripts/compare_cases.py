"""Read saved Validation ROI predictions for exact case/source comparisons."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    import numpy as np
    from PIL import Image
    from tigerseg.common import manifest, write_json
    from tigerseg.metrics import summarize
    base, rois = manifest("Tiger", "roi", "validation")
    runs = [source / "runs/T2_class_weighted_context", *sorted((source / "runs/fusion_optimization_v1/exports").glob("*"))]
    cases, groups = {}, {}
    for run in runs:
        evaluation = run / "evaluation/validation"
        status = evaluation / "status.json"
        if not status.exists() or json.loads(status.read_text()).get("state") != "complete":
            continue
        cases[run.name], by_source, total = {}, {}, np.zeros((4,4), dtype=np.int64)
        for roi in rois:
            with Image.open(base / roi["mask_path"]) as im:
                target = np.asarray(im)
            with Image.open(base / roi["valid_mask_path"]) as im:
                valid = (np.asarray(im) == 1) & (target != 255)
            with Image.open(evaluation / "rois" / f"{roi['roi_id']}.png") as im:
                pred = np.asarray(im)
            assert np.isin(pred[valid],[0,1,2,3]).all()
            cm = np.bincount(target[valid].astype(np.int64)*4+pred[valid],minlength=16).reshape(4,4)
            metrics = summarize(cm)
            metrics.update(patient=roi["patient_id"],source=roi["source"],
                           dcis_recall=float(cm[2,2]/cm[2].sum()) if cm[2].sum() else None,
                           dcis_precision=float(cm[2,2]/cm[:,2].sum()) if cm[:,2].sum() else None)
            cases[run.name][roi["roi_id"]] = metrics
            by_source.setdefault(roi["source"],np.zeros((4,4),dtype=np.int64))
            by_source[roi["source"]] += cm
            total += cm
        stored=json.loads((evaluation/"metrics.json").read_text())
        assert np.array_equal(total,np.asarray(stored["confusion_matrix"]))
        groups[run.name]={k:summarize(cm) for k,cm in by_source.items()}
        print(f"Verified exact ROI/source confusion for {run.name}",flush=True)
    write_json(ROOT/"results/case_comparison.json",{"split":"validation","source":"saved full-precision-inference ROI PNG masks",
               "cases":cases,"per_source":groups,"test_evaluated":False})


if __name__ == "__main__":
    main()
