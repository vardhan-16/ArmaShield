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
├── train.py          # train a custom weapon model
├── data.yaml         # dataset config
├── requirements.txt
├── models/best.pt    # your trained model (created by train.py)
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

Without a trained model, the app uses the pretrained COCO `yolov8n.pt`, which can detect
**knife, scissors and baseball bat** but **not guns**. Train a custom model for guns (below).

## Train a custom gun + knife model
1. Download a weapon dataset in **YOLOv8 format** (e.g. search "weapon detection" on
   https://universe.roboflow.com) and extract it into `dataset/`.
2. Update `data.yaml` with the dataset's folders and class names.
3. Train (CPU works but is slow; use Google Colab with a free GPU for faster training):
   ```
   python train.py --epochs 50
   python train.py --epochs 50 --device 0     # with GPU
   ```
4. The script prints **precision, recall, mAP50 and mAP50-95** and saves `models/best.pt`.
   `detect.py` uses it automatically.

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

