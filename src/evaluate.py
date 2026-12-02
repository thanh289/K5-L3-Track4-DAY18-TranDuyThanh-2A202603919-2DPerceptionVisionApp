"""Reproducible evaluation script on held-out test split using locked weights & threshold.

Example:
    python src/evaluate.py --weights models/final.pt --conf-file models/conf.txt --data crack-seg.yaml --split test
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

try:
    from src.analyzer import extract_prediction_mask, load_locked_conf
except ImportError:
    from analyzer import extract_prediction_mask, load_locked_conf

ROOT = Path(__file__).resolve().parent.parent


def label_path_for(img_path: Path) -> Path:
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def gt_binary_mask(img_path: Path, height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    lbl = label_path_for(img_path)
    if not lbl.exists():
        return mask
    for line in lbl.read_text(encoding="utf-8").splitlines():
        vals = line.strip().split()
        if len(vals) < 7 or (len(vals) - 1) % 2 != 0:
            continue
        coords = np.array([float(x) for x in vals[1:]], dtype=np.float32).reshape(-1, 2)
        coords[:, 0] *= width
        coords[:, 1] *= height
        pts = np.round(coords).astype(np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts], 1)
    return mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained YOLO11-Seg model on test split")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "final.pt")
    parser.add_argument("--conf-file", type=Path, default=ROOT / "models" / "conf.txt")
    parser.add_argument("--data", type=str, default="crack-seg.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "test-metrics.txt")
    args = parser.parse_args()

    conf = load_locked_conf(args.conf_file)
    model = YOLO(str(args.weights))
    metrics = model.val(data=args.data, split=args.split, imgsz=args.imgsz, device=args.device, plots=False)

    data_info = check_det_dataset(args.data)
    split_dir = Path(data_info[args.split])
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted([p for p in split_dir.rglob("*") if p.suffix.lower() in exts])

    tp_tot = fp_tot = fn_tot = 0
    ious = []
    area_errs = []

    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = gt_binary_mask(p, h, w)
        res = model.predict(img, conf=conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]
        pred, _, _ = extract_prediction_mask(res, h, w)

        tp = int(np.logical_and(gt == 1, pred == 1).sum())
        fp = int(np.logical_and(gt == 0, pred == 1).sum())
        fn = int(np.logical_and(gt == 1, pred == 0).sum())
        tp_tot += tp
        fp_tot += fp
        fn_tot += fn
        union = tp + fp + fn
        ious.append((tp / union) if union > 0 else 1.0)
        area_errs.append(abs(pred.sum() - gt.sum()) / (h * w) * 100.0)

    prec = tp_tot / (tp_tot + fp_tot) if (tp_tot + fp_tot) > 0 else 0.0
    rec = tp_tot / (tp_tot + fn_tot) if (tp_tot + fn_tot) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    global_iou = tp_tot / (tp_tot + fp_tot + fn_tot) if (tp_tot + fp_tot + fn_tot) > 0 else 0.0

    lines = [
        f"=== EVALUATION ON {args.split.upper()} SPLIT ===",
        f"Weights: {args.weights}",
        f"Locked conf: {conf:.2f}",
        f"Images: {len(images)}",
        f"Kết quả test: Mask mAP50 = {float(metrics.seg.map50):.4f}, Mask mAP50-95 = {float(metrics.seg.map):.4f}, Box mAP50 = {float(metrics.box.map50):.4f}",
        f"Global Mask IoU:      {global_iou:.4f}",
        f"Mean Image Mask IoU:  {float(np.mean(ious)):.4f}",
        f"Pixel Precision:      {prec:.4f}",
        f"Pixel Recall:         {rec:.4f}",
        f"Pixel F1:             {f1:.4f}",
        f"Crack Area Ratio MAE: {float(np.mean(area_errs)):.4f} percentage points",
    ]
    report = "\n".join(lines) + "\n"
    print(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
