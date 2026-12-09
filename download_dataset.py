"""
Download the HARIS weapon detection dataset (YOLO format, classes: gun, knife) into dataset/.
Source: https://huggingface.co/datasets/Turki-Alshuaibi/haris-weapon-detection-dataset-curated (CC-BY-4.0)

    python download_dataset.py                       # full dataset (~11.5k images, ~1.3 GB)
    python download_dataset.py --train 2600 --val 500 # random subset for CPU training
"""
import argparse
import json
import os
import random
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO = "Turki-Alshuaibi/haris-weapon-detection-dataset-curated"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
IMG_EXT = (".jpg", ".jpeg", ".png")


def fetch(rel, out_dir):
    dest = os.path.join(out_dir, *rel.split("/"))
    if os.path.exists(dest):
        return 0
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(BASE + urllib.parse.quote(rel), timeout=60) as r, open(dest, "wb") as f:
                f.write(r.read())
            return os.path.getsize(dest)
        except Exception as e:
            if attempt == 2:
                print("FAILED", rel, e)
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="dataset")
    p.add_argument("--train", type=int, default=0, help="number of train images (0 = all)")
    p.add_argument("--val", type=int, default=0, help="number of val images (0 = all)")
    args = p.parse_args()

    info = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{REPO}", timeout=60))
    files = {s["rfilename"] for s in info["siblings"]}

    random.seed(42)
    jobs = []
    for split, n in (("train", args.train), ("val", args.val)):
        imgs = sorted(f for f in files if f.startswith(f"{split}/images/") and f.lower().endswith(IMG_EXT))
        picked = random.sample(imgs, n) if 0 < n < len(imgs) else imgs
        for img in picked:
            label = f"{split}/labels/" + os.path.splitext(os.path.basename(img))[0] + ".txt"
            jobs.append(img)
            if label in files:
                jobs.append(label)
        print(f"{split}: {len(imgs)} available, using {len(picked)}")

    total = 0
    with ThreadPoolExecutor(16) as ex:
        for i, size in enumerate(ex.map(lambda r: fetch(r, args.out), jobs), 1):
            total += size
            if i % 500 == 0:
                print(f"{i}/{len(jobs)} files, {total / 1e6:.0f} MB", flush=True)
    print(f"Done: {len(jobs)} files downloaded to {args.out}/")


if __name__ == "__main__":
    main()
