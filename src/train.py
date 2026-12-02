"""Reproducible training script for CrackSeg Inspector (Ultralytics YOLO11-Seg).

Example:
    python src/train.py --model yolo11n-seg.pt --epochs 40 --imgsz 640 --device 0
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO11-Seg on crack-seg dataset")
    parser.add_argument("--data", type=str, default="crack-seg.yaml", help="Dataset YAML path or Ultralytics name")
    parser.add_argument("--model", type=str, default="yolo11n-seg.pt", help="Pretrained YOLO segmentation checkpoint")
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device (e.g. '0') or 'cpu'")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--name", type=str, default="crack_seg_run", help="Run name")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        seed=args.seed,
        patience=15,
        name=args.name,
        exist_ok=True,
    )

    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    results_csv = save_dir / "results.csv"

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "docs").mkdir(exist_ok=True)

    if best_pt.exists():
        shutil.copy2(best_pt, ROOT / "models" / "final.pt")
        print(f"Copied best weights -> {ROOT / 'models' / 'final.pt'}")
    if results_csv.exists():
        shutil.copy2(results_csv, ROOT / "docs" / "train-log.csv")
        print(f"Copied training log -> {ROOT / 'docs' / 'train-log.csv'}")


if __name__ == "__main__":
    main()
