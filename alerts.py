"""Alert handling: alarm sound, snapshot of the frame, and a CSV log of every alert."""
import csv
import os
import sys
import threading
import time

import cv2


class AlertManager:
    def __init__(self, cooldown=5.0, sound=True, out_dir="alerts"):
        self.cooldown = cooldown
        self.sound = sound
        self.out_dir = out_dir
        self.last_alert = 0.0
        self.count = 0
        os.makedirs(out_dir, exist_ok=True)
        self.log_path = os.path.join(out_dir, "alert_log.csv")
        if not os.path.exists(self.log_path):
            with open(self.log_path, "w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "weapons", "max_confidence", "snapshot"])

    def trigger(self, frame, detections, force=False):
        now = time.time()
        if not force and now - self.last_alert < self.cooldown:
            return
        self.last_alert = now
        self.count += 1

        stamp = time.strftime("%Y%m%d_%H%M%S")
        snap = os.path.join(self.out_dir, f"alert_{stamp}_{self.count}.jpg")
        cv2.imwrite(snap, frame)

        labels = sorted({label for _, label, _ in detections})
        max_conf = max(conf for _, _, conf in detections)
        with open(self.log_path, "a", newline="") as f:
            csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), "|".join(labels), f"{max_conf:.2f}", snap])

        print(f"[ALERT] {time.strftime('%H:%M:%S')} weapon detected: {', '.join(labels)} "
              f"(conf {max_conf:.2f}) -> {snap}")
        if self.sound:
            threading.Thread(target=self._beep, daemon=True).start()

    @staticmethod
    def _beep():
        if sys.platform.startswith("win"):
            import winsound
            for _ in range(3):
                winsound.Beep(1500, 250)
        else:
            print("\a", end="", flush=True)
