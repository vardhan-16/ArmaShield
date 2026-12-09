"""
ArmaShield web demo (Gradio). Runs locally or on Hugging Face Spaces.
    python app.py   ->  open http://127.0.0.1:7860
"""
import os
import tempfile

import cv2
import gradio as gr

from detect import annotate, detect_frame, load_model

MAX_VIDEO_FRAMES = 300  # keep processing time reasonable on free CPU hosting

model, weapon_ids = load_model(None)
CLASSES = ", ".join(model.names[i] for i in weapon_ids)


def summarize(detections):
    if not detections:
        return "No weapon detected."
    lines = [f"- {label}: {conf:.0%} confidence" for _, label, conf in detections]
    return f"WEAPON DETECTED ({len(detections)})\n" + "\n".join(lines)


def detect_image(image, conf):
    if image is None:
        return None, "Upload an image or take a webcam photo."
    frame = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    detections = detect_frame(model, frame, weapon_ids, conf, 640)
    annotate(frame, detections, None, bool(detections))
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), summarize(detections)


def detect_stream(image, conf):
    if image is None:
        return None
    return detect_image(image, conf)[0]


def detect_video(video_path, conf):
    if video_path is None:
        return None, "Upload a video."
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = os.path.join(tempfile.mkdtemp(), "armashield_result.webm")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))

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
    cap.release()
    writer.release()

    note = f" (first {MAX_VIDEO_FRAMES} frames only)" if frames == MAX_VIDEO_FRAMES else ""
    if weapon_frames:
        summary = (f"WEAPON DETECTED in {weapon_frames} of {frames} frames{note}.\n"
                   f"Types: {', '.join(sorted(labels))}")
    else:
        summary = f"No weapon detected in {frames} frames{note}."
    return out_path, summary


with gr.Blocks(title="ArmaShield - Weapon Detection") as demo:
    gr.Markdown(
        "# ArmaShield: AI-Based Weapon Detection\n"
        f"Real-time weapon detection with **YOLOv8** and **OpenCV**. Current model detects: **{CLASSES}**."
    )
    conf = gr.Slider(0.1, 0.9, value=0.45, step=0.05, label="Confidence threshold")

    with gr.Tab("Image / Webcam photo"):
        with gr.Row():
            img_in = gr.Image(sources=["upload", "webcam"], type="numpy", label="Input")
            img_out = gr.Image(label="Result")
        img_text = gr.Textbox(label="Result summary", lines=4)
        gr.Button("Detect", variant="primary").click(detect_image, [img_in, conf], [img_out, img_text])

    with gr.Tab("Live webcam"):
        with gr.Row():
            cam_in = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Webcam")
            cam_out = gr.Image(label="Live detection")
        cam_in.stream(detect_stream, [cam_in, conf], cam_out, stream_every=0.3)

    with gr.Tab("Video"):
        with gr.Row():
            vid_in = gr.Video(label="Input video")
            vid_out = gr.Video(label="Result")
        vid_text = gr.Textbox(label="Result summary", lines=3)
        gr.Button("Detect", variant="primary").click(detect_video, [vid_in, conf], [vid_out, vid_text])

if __name__ == "__main__":
    demo.launch()
