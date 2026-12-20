import cv2
from datetime import datetime

CAMERA_INDEX = 0        # 0 = default webcam; try 1 if you have several
FALLBACK_FPS = 20.0     # used if the camera doesn't report its FPS(frames per second)

# 1. Open the webcam
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

# 2. Read the actual frame size and FPS from the camera.
#    The writer's size must match the frames exactly, or the file will be corrupt/blank.
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or FALLBACK_FPS

# 3. Build a timestamped filename, e.g. recording_2026-11-21_14-30-05.mp4
filename = datetime.now().strftime("recording_%Y-%m-%d_%H-%M-%S.mp4")

# 4. Create the VideoWriter (mp4v codec works for .mp4 on most systems)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(filename, fourcc, fps, (width, height))

print(f"Recording to {filename} - press 'q' to stop.")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        writer.write(frame)                 # save frame to file
        cv2.imshow("Recording (q to quit)", frame)  # live preview

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    # 5. Always release resources so the file is finalized properly
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Saved: {filename}")