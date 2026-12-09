"""
ArmaShield - real-time weapon detection on live camera / CCTV / video / image.

Examples:
    python detect.py                         # default webcam
    python detect.py --source video.mp4      # video file
    python detect.py --source rtsp://...     # CCTV / IP camera stream
    python detect.py --source photo.jpg      # single image
    python detect.py --weights models/best.pt --conf 0.5

Press Q to quit.
"""
import argparse
import os
import time

import cv2
from ultralytics import YOLO

from alerts import AlertManager

CUSTOM_WEIGHTS = os.path.join("models", "best.pt")
# Weapon-like classes in the pretrained COCO model, used only when no custom model exists.
COCO_WEAPON_CLASSES = {"knife", "scissors", "baseball bat"}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args():
    p = argparse.ArgumentParser(description="ArmaShield weapon detection")
    p.add_argument("--source", default="0", help="webcam index, video path, RTSP URL or image path")
    p.add_argument("--weights", default=None, help="model weights (.pt). Default: models/best.pt if present, else yolov8n.pt")
    p.add_argument("--conf", type=float, default=0.45, help="confidence threshold (0-1)")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size")
    p.add_argument("--persist", type=int, default=3, help="consecutive frames a weapon must appear before alerting")
    p.add_argument("--cooldown", type=float, default=5.0, help="seconds between alerts")
    p.add_argument("--no-sound", action="store_true", help="disable alarm beep")
    p.add_argument("--save", action="store_true", help="save annotated output video to output/")
    return p.parse_args()


def load_model(weights):
    if weights is None:
        weights = CUSTOM_WEIGHTS if os.path.exists(CUSTOM_WEIGHTS) else "yolov8n.pt"
    model = YOLO(weights)
    names = model.names
    if weights.endswith("yolov8n.pt") or set(names.values()) >= {"person", "car", "knife"}:
        # Pretrained COCO model: keep only weapon-like classes.
        weapon_ids = [i for i, n in names.items() if n in COCO_WEAPON_CLASSES]
        print(f"[ArmaShield] Using pretrained COCO model ({weights}). Detecting: {sorted(COCO_WEAPON_CLASSES)}")
        print("[ArmaShield] Train a custom model with train.py to detect guns.")
    else:
        weapon_ids = list(names.keys())
        print(f"[ArmaShield] Using custom model ({weights}). Classes: {list(names.values())}")
    return model, weapon_ids


def annotate(frame, detections, fps, alert_active):
    for (x1, y1, x2, y2), label, conf in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), (0, 0, 255), -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if alert_active:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 255), -1)
        cv2.putText(frame, "WEAPON DETECTED", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    if fps is not None:
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame


def detect_frame(model, frame, weapon_ids, conf, imgsz):
    result = model.predict(frame, conf=conf, imgsz=imgsz, classes=weapon_ids, verbose=False)[0]
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_id = int(box.cls[0])
        detections.append(((x1, y1, x2, y2), model.names[cls_id], float(box.conf[0])))
    return detections


def run_image(model, weapon_ids, args, alerts):
    frame = cv2.imread(args.source)
    if frame is None:
        raise SystemExit(f"Could not read image: {args.source}")
    detections = detect_frame(model, frame, weapon_ids, args.conf, args.imgsz)
    if detections:
        alerts.trigger(frame, detections, force=True)
    annotate(frame, detections, None, bool(detections))
    os.makedirs("output", exist_ok=True)
    out_path = os.path.join("output", "result_" + os.path.basename(args.source))
    cv2.imwrite(out_path, frame)
    print(f"[ArmaShield] {len(detections)} weapon(s) found. Saved: {out_path}")
    cv2.imshow("ArmaShield", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_stream(model, weapon_ids, args, alerts):
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    writer = None
    if args.save:
        os.makedirs("output", exist_ok=True)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 20
        out_path = os.path.join("output", time.strftime("armashield_%Y%m%d_%H%M%S.mp4"))
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
        print(f"[ArmaShield] Saving output to {out_path}")

    streak = 0
    fps = 0.0
    prev = time.time()
    print("[ArmaShield] Running. Press Q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        detections = detect_frame(model, frame, weapon_ids, args.conf, args.imgsz)
        # Require detection in several consecutive frames to cut false positives.
        streak = streak + 1 if detections else 0
        alert_active = streak >= args.persist
        if alert_active:
            alerts.trigger(frame, detections)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
        prev = now

        annotate(frame, detections, fps, alert_active)
        if writer:
            writer.write(frame)
        cv2.imshow("ArmaShield", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"[ArmaShield] Stopped. Alerts raised: {alerts.count}")


def main():
    args = parse_args()
    model, weapon_ids = load_model(args.weights)
    alerts = AlertManager(cooldown=args.cooldown, sound=not args.no_sound)
    if args.source.lower().endswith(IMAGE_EXTS):
        run_image(model, weapon_ids, args, alerts)
    else:
        run_stream(model, weapon_ids, args, alerts)


if __name__ == "__main__":
    main()
