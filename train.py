"""
Train a custom YOLOv8 weapon detector (gun, knife).

1. Put a YOLO-format dataset in dataset/ (see data.yaml for the dataset used).
2. Run:  python train.py --epochs 50
   CPU laptop (smaller/faster):  python train.py --epochs 25 --imgsz 416
   GPU (e.g. Google Colab):      python train.py --epochs 50 --device 0
The best model is copied to models/best.pt, which detect.py and the web demos use automatically.
"""
import argparse
import os
import shutil

import yaml
from ultralytics import YOLO


def resolve_data(data_path):
    """Make the dataset path absolute (relative to the yaml file) so it works from any folder."""
    with open(data_path) as f:
        cfg = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(data_path))
    cfg["path"] = os.path.abspath(os.path.join(base, cfg.get("path", ".")))
    os.makedirs("runs", exist_ok=True)
    resolved = os.path.join("runs", "data_resolved.yaml")
    with open(resolved, "w") as f:
        yaml.safe_dump(cfg, f)
    return resolved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data.yaml")
    p.add_argument("--model", default="yolov8n.pt", help="starting weights (transfer learning)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cpu", help="'cpu' or GPU index like '0'")
    args = p.parse_args()

    data = resolve_data(args.data)
    model = YOLO(args.model)
    model.train(data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
                device=args.device, patience=10, project="runs", name="weapon", exist_ok=True)

    best = os.path.join("runs", "weapon", "weights", "best.pt")
    # Evaluate the best weights on the validation set.
    metrics = YOLO(best).val(data=data, imgsz=args.imgsz, device=args.device, workers=args.workers)
    print(f"\nmAP50: {metrics.box.map50:.3f}  mAP50-95: {metrics.box.map:.3f}  "
          f"precision: {metrics.box.mp:.3f}  recall: {metrics.box.mr:.3f}")

    os.makedirs("models", exist_ok=True)
    shutil.copy(best, os.path.join("models", "best.pt"))
    print("Saved models/best.pt")


if __name__ == "__main__":
    main()
