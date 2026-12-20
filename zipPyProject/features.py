"""Extract EAR, MAR, head pose, blinks and PERCLOS from a video.

Usage: py features.py video.mp4 [video_labels.csv]
Outputs: <video>_frames.csv (per frame) and <video>_windows.csv (per 10 s window)
"""
import math
import sys

import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

MODEL_PATH = "face_landmarker.task"
WINDOW_S = 10
EAR_CLOSED = 0.20   # below this the eye counts as closed (tune on your own face!)
MAR_YAWN = 0.60     # above this the mouth counts as wide open (tune!)
MIN_BLINK_FRAMES = 2
MICROSLEEP_S = 0.5  # eyes closed this long (seconds) = microsleep, not a blink

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
# mouth: corners 78/308, vertical pairs (82,87) (13,14) (312,317)

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode


def dist(lm, a, b, w, h):
    return math.hypot((lm[a].x - lm[b].x) * w, (lm[a].y - lm[b].y) * h)


def ear(lm, idx, w, h):
    p1, p2, p3, p4, p5, p6 = idx
    return (dist(lm, p2, p6, w, h) + dist(lm, p3, p5, w, h)) / (2 * dist(lm, p1, p4, w, h))


def mar(lm, w, h):
    vertical = dist(lm, 82, 87, w, h) + dist(lm, 13, 14, w, h) + dist(lm, 312, 317, w, h)
    return vertical / (3 * dist(lm, 78, 308, w, h))


def head_pose(matrix):
    """Pitch (nod), yaw (turn), roll (tilt) in degrees from MediaPipe's 4x4 matrix."""
    r = np.array(matrix)[:3, :3]
    r = r / np.linalg.norm(r, axis=0)
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    yaw = math.degrees(math.atan2(-r[2, 0], math.hypot(r[2, 1], r[2, 2])))
    roll = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return pitch, yaw, roll


def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_faces=1,
        output_facial_transformation_matrixes=True)

    rows = []
    with FaceLandmarker.create_from_options(options) as landmarker:
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, int(idx * 1000 / fps))

            row = {"frame_idx": idx, "time_s": idx / fps, "face": 0}
            if result.face_landmarks:
                lm = result.face_landmarks[0]
                row["face"] = 1
                row["ear"] = (ear(lm, RIGHT_EYE, w, h) + ear(lm, LEFT_EYE, w, h)) / 2
                row["mar"] = mar(lm, w, h)
                if result.facial_transformation_matrixes:
                    row["pitch"], row["yaw"], row["roll"] = head_pose(
                        result.facial_transformation_matrixes[0])
            rows.append(row)
            idx += 1
    cap.release()
    return pd.DataFrame(rows), fps


def count_blinks(closed):
    """Return list of (start_index, length) for runs of closed frames >= MIN_BLINK_FRAMES."""
    blinks, run_start = [], None
    for i, c in enumerate(list(closed) + [False]):
        if c and run_start is None:
            run_start = i
        elif not c and run_start is not None:
            if i - run_start >= MIN_BLINK_FRAMES:
                blinks.append((run_start, i - run_start))
            run_start = None
    return blinks


def build_windows(df, fps):
    total = df.groupby((df["time_s"] // WINDOW_S).astype(int)).size()
    df = df[df["face"] == 1].copy()
    df["closed"] = df["ear"] < EAR_CLOSED
    df["yawn"] = df["mar"] > MAR_YAWN
    df["window"] = (df["time_s"] // WINDOW_S).astype(int)

    out = []
    for win, g in df.groupby("window"):
        blinks = count_blinks(g["closed"].values)
        all_durs = [n / fps for _, n in blinks]
        durations = [d for d in all_durs if d < MICROSLEEP_S]     # normal blinks
        micro = [d for d in all_durs if d >= MICROSLEEP_S]        # long closures
        row = {
            "window": win,
            "ear_mean": g["ear"].mean(),
            "ear_std": g["ear"].std(),
            "perclos": g["closed"].mean(),
            "blink_count": len(blinks),
            "blink_dur_mean": float(np.mean(durations)) if durations else 0.0,
            "microsleep_count": len(micro),
            "max_closure_s": max(all_durs) if all_durs else 0.0,
            "face_frac": len(g) / total[win],
            "mar_mean": g["mar"].mean(),
            "yawn_frac": g["yawn"].mean(),
            "pitch_mean": g["pitch"].mean() if "pitch" in g else np.nan,
            "pitch_std": g["pitch"].std() if "pitch" in g else np.nan,
            "frames": len(g),
        }
        if "label" in g:
            labs = g["label"].dropna()
            row["label"] = labs.mode().iloc[0] if len(labs) else "unlabeled"
        out.append(row)
    return pd.DataFrame(out)


def main():
    video = sys.argv[1]
    labels = sys.argv[2] if len(sys.argv) > 2 else None
    base = video.rsplit(".", 1)[0]

    df, fps = extract_frames(video)
    if labels:
        if not labels.startswith(base):
            raise SystemExit(f"Labels file '{labels}' does not match video '{video}'. "
                             f"Expected '{base}_labels.csv'.")
        lab = pd.read_csv(labels)[["frame_idx", "label"]]
        df = df.merge(lab, on="frame_idx", how="left")
    df.to_csv(f"{base}_frames.csv", index=False)

    windows = build_windows(df, fps)
    windows.to_csv(f"{base}_windows.csv", index=False)
    print(f"{len(df)} frames, face found in {df['face'].mean():.0%}")
    print(f"Saved {base}_frames.csv and {base}_windows.csv")
    print(windows.head())


if __name__ == "__main__":
    main()