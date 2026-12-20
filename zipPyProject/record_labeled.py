"""Record webcam video and log a label for every frame.

Keys: a=alert  t=tired  y=yawning  f=fixed stare (eyes open)  s=falling asleep  q=quit
Outputs: recording_<time>.mp4 and recording_<time>_labels.csv (frame_idx,time_s,label)
"""
import csv
import time
from datetime import datetime

import cv2

CAMERA_INDEX = 0
FALLBACK_FPS = 20.0
KEYS = {"a": "alert", "t": "tired", "y": "yawning", "f": "fixed_stare", "s": "falling_asleep"}

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or FALLBACK_FPS

stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
video_name = f"recording_{stamp}.mp4"
label_name = f"recording_{stamp}_labels.csv"
writer = cv2.VideoWriter(video_name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

label = "alert"
print(f"Recording to {video_name}. Keys: {KEYS}. Press q to stop.")

start = time.time()
frame_idx = 0
with open(label_name, "w", newline="") as f:
    csv_writer = csv.writer(f)
    csv_writer.writerow(["frame_idx", "time_s", "label"])
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            writer.write(frame)  # save the clean frame (no text on it)
            csv_writer.writerow([frame_idx, round(time.time() - start, 3), label])

            preview = frame.copy()
            cv2.putText(preview, f"label: {label}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("Recording (q to quit)", preview)

            key = chr(cv2.waitKey(1) & 0xFF)
            if key == "q":
                break
            if key in KEYS:
                label = KEYS[key]
            frame_idx += 1
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

# Webcams often deliver fewer frames per second than they report.
# Compare real fps with the fps stored in the video, so you know if timing drifts.
real_fps = frame_idx / max(time.time() - start, 1e-6)
print(f"Saved {video_name} and {label_name}")
print(f"Reported fps: {fps:.1f} | real fps: {real_fps:.1f}")