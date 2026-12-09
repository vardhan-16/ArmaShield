"""
Train a custom YOLOv8 weapon detector (guns, knives, ...).

1. Download a labelled weapon dataset in "YOLOv8" format (e.g. search "weapon detection"
   on universe.roboflow.com) and extract it into the dataset/ folder.
2. Edit data.yaml so the paths and class names match the dataset.
3. Run:  python train.py --epochs 50
The best model is copied to models/best.pt, which detect.py uses automatically.
"""
import argparse
import os
import shutil

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data.yaml")
    p.add_argument("--model", default="yolov8n.pt", help="starting weights (transfer learning)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="cpu", help="'cpu' or GPU index like '0'")
    args = p.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, project="runs", name="weapon", exist_ok=True)

    # Evaluate on the validation set: prints precision, recall, mAP50, mAP50-95.
    metrics = model.val(data=args.data)
    print(f"\nmAP50: {metrics.box.map50:.3f}  mAP50-95: {metrics.box.map:.3f}  "
          f"precision: {metrics.box.mp:.3f}  recall: {metrics.box.mr:.3f}")

    best = os.path.join("runs", "weapon", "weights", "best.pt")
    os.makedirs("models", exist_ok=True)
    shutil.copy(best, os.path.join("models", "best.pt"))
    print("Saved models/best.pt")


if __name__ == "__main__":
    main()
