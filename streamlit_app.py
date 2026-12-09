"""
ArmaShield web demo (Streamlit). Runs locally or on Streamlit Community Cloud.
    streamlit run streamlit_app.py
"""
import os
import tempfile

import cv2
import numpy as np
import streamlit as st

from detect import annotate, detect_frame, load_model

MAX_VIDEO_FRAMES = 300  # keep processing time reasonable on free hosting

st.set_page_config(page_title="ArmaShield - Weapon Detection", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_model():
    return load_model(None)


model, weapon_ids = get_model()
classes = ", ".join(model.names[i] for i in weapon_ids)

st.title("🛡️ ArmaShield: AI-Based Weapon Detection")
st.write(f"Real-time weapon detection with **YOLOv8** and **OpenCV**. Current model detects: **{classes}**.")
conf = st.sidebar.slider("Confidence threshold", 0.1, 0.9, 0.45, 0.05)
st.sidebar.markdown("[Source code on GitHub](https://github.com/vardhan-16/ArmaShield)")


def show_result(detections):
    if detections:
        st.error(f"WEAPON DETECTED ({len(detections)})")
        for _, label, c in detections:
            st.write(f"- **{label}**: {c:.0%} confidence")
    else:
        st.success("No weapon detected.")


def process_image(file_bytes):
    frame = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        st.warning("Could not read that image.")
        return
    detections = detect_frame(model, frame, weapon_ids, conf, 640)
    annotate(frame, detections, None, bool(detections))
    col1, col2 = st.columns([2, 1])
    col1.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption="Result")
    with col2:
        show_result(detections)


tab_img, tab_cam, tab_vid = st.tabs(["Image", "Webcam photo", "Video"])

with tab_img:
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up:
        process_image(up.getvalue())

with tab_cam:
    shot = st.camera_input("Take a photo")
    if shot:
        process_image(shot.getvalue())

with tab_vid:
    vid = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
    if vid and st.button("Detect weapons in video", type="primary"):
        tmp = tempfile.mkdtemp()
        in_path = os.path.join(tmp, "input" + os.path.splitext(vid.name)[1])
        with open(in_path, "wb") as f:
            f.write(vid.getvalue())

        cap = cv2.VideoCapture(in_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or MAX_VIDEO_FRAMES, MAX_VIDEO_FRAMES)
        out_path = os.path.join(tmp, "result.webm")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))

        bar = st.progress(0.0, text="Processing video...")
        frames, weapon_frames, labels = 0, 0, set()
        while frames < MAX_VIDEO_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            detections = detect_frame(model, frame, weapon_ids, conf, 640)
            if detections:
                weapon_frames += 1
                labels.update(label for _, label, _ in detections)
            writer.write(annotate(frame, detections, None, bool(detections)))
            frames += 1
            bar.progress(min(frames / max(total, 1), 1.0), text=f"Processing frame {frames}/{total}")
        cap.release()
        writer.release()
        bar.empty()

        st.video(out_path)
        note = f" (first {MAX_VIDEO_FRAMES} frames only)" if frames == MAX_VIDEO_FRAMES else ""
        if weapon_frames:
            st.error(f"WEAPON DETECTED in {weapon_frames} of {frames} frames{note}. Types: {', '.join(sorted(labels))}")
        else:
            st.success(f"No weapon detected in {frames} frames{note}.")
