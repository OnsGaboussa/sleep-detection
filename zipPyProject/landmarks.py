import sys
import time
import cv2
import mediapipe as mp

MODEL_PATH = "face_landmarker.task"

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [78, 308, 82, 87, 13, 14, 312, 317]

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


def print_landmarks(frame_idx, landmarks, w, h):
    """Print raw pixel coordinates of eye and mouth landmarks for one frame."""
    def pts(indices):
        return [(i, round(landmarks[i].x * w, 1), round(landmarks[i].y * h, 1))
                for i in indices]

    print(f"--- frame {frame_idx} ---")
    print("right eye:", pts(RIGHT_EYE))
    print("left eye: ", pts(LEFT_EYE))
    print("mouth:    ", pts(MOUTH))


def main():
    # Usage: py landmarks.py            -> webcam
    #        py landmarks.py video.mp4  -> video file
    source = sys.argv[1] if len(sys.argv) > 1 else 0
    is_file = source != 0

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    start = time.time()

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_faces=1)

    with FaceLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:  # end of video file, or camera failure
                break

            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # Timestamps must increase on every frame
            if is_file:
                ts_ms = int(frame_idx * 1000 / fps)
            else:
                ts_ms = int((time.time() - start) * 1000)

            result = landmarker.detect_for_video(mp_image, ts_ms)

            if result.face_landmarks:
                print_landmarks(frame_idx, result.face_landmarks[0], w, h)
            else:
                print(f"--- frame {frame_idx}: no face ---")

            cv2.imshow("landmarks (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_idx += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()