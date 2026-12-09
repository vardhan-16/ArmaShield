# ArmaShield: AI-Based Weapon Detection System

Real-time weapon detection on live CCTV / webcam / video feeds using **YOLOv8** and **OpenCV**.
When a weapon is detected it draws a bounding box, shows a red **WEAPON DETECTED** banner,
plays an alarm, saves a snapshot and logs the event.

## Features
- Works on webcam, video files, RTSP/IP CCTV streams and single images
- Bounding boxes with class name and confidence score, live FPS counter
- **False-positive reduction:** alert only fires if a weapon appears in N consecutive frames (`--persist`)
- **Alert system:** alarm beep, snapshot saved to `alerts/`, every event logged in `alerts/alert_log.csv`
- Cooldown between alerts so one incident doesn't spam alarms
- Optional saving of the annotated video to `output/`
- Training script for a custom gun/knife model (transfer learning from YOLOv8n)

## Project structure
```
ArmaShield/
├── streamlit_app.py  # web demo (Streamlit), deployed on Streamlit Community Cloud
├── app.py            # alternative web demo (Gradio, local)
├── detect.py         # real-time detection (desktop app)
├── alerts.py         # alarm, snapshot and CSV logging
├── train.py          # train the gun + knife model
├── train_colab.ipynb # same training on a free Colab GPU
├── download_dataset.py
├── data.yaml         # dataset config
├── requirements.txt
├── models/best.pt    # trained gun + knife model
├── alerts/           # snapshots + alert_log.csv (created at runtime)
└── output/           # saved results (created at runtime)
```

## Setup
```
pip install -r requirements.txt
```

## Web demo
**Live demo:** _add your Streamlit link here_

```
streamlit run streamlit_app.py
```
Image upload, webcam photo and video detection in the browser.

Alternative Gradio version with live webcam streaming (local only): `pip install gradio` then `python app.py`.

## Run (desktop app with alarm)
```
python detect.py                          # webcam
python detect.py --source video.mp4 --save
python detect.py --source rtsp://user:pass@ip:554/stream
python detect.py --source test.jpg
python detect.py --conf 0.5 --persist 5 --no-sound
```
Press **Q** to quit.

The app uses the custom trained model `models/best.pt` (classes: **gun, knife**).
If that file is missing, it falls back to the pretrained COCO `yolov8n.pt`, which detects knife,
scissors and baseball bat but **not guns**.

## Dataset
[HARIS Weapon Detection Dataset (curated)](https://huggingface.co/datasets/Turki-Alshuaibi/haris-weapon-detection-dataset-curated),
licensed CC-BY-4.0. About 11.5k images in YOLO format with two classes, `gun` and `knife`, including
"hard negative" CCTV frames with no weapon to reduce false alarms.

## Train the gun + knife model
**On a CPU laptop** (random subset, smaller images):
```
python download_dataset.py --train 2600 --val 500
python train.py --epochs 25 --imgsz 416
```
**On a free Google Colab GPU** (full dataset, best accuracy): open `train_colab.ipynb` in Colab,
choose *Runtime → T4 GPU* and run all cells.

Training uses transfer learning from YOLOv8n, prints **precision, recall, mAP50 and mAP50-95**,
and saves `models/best.pt`, which all the apps use automatically.

## How it works
1. OpenCV reads the video stream frame by frame.
2. Each frame is passed to YOLOv8, a single-stage detector that predicts boxes and classes in one pass,
   which makes it fast enough for real time.
3. Detections below the confidence threshold are dropped; Non-Max Suppression removes duplicate boxes.
4. If a weapon persists across N frames, the alert system fires (sound + snapshot + log).

## Future scope
- Email / SMS / Telegram notifications with the snapshot
- Web dashboard for multiple cameras
- Person tracking to follow the armed individual across frames
- Deployment on edge devices (Jetson Nano, Raspberry Pi)

