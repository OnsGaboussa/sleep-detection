"""Run features.py on every recording_*.mp4 and merge all windows into all_windows.csv.

Usage: py process_all.py
Skips recordings already processed (delete their *_windows.csv to redo them).
"""
import glob
import os

import pandas as pd

import features as F

# The first test clip had eyes closed while labeled "alert": it would confuse the model.
EXCLUDE = ["recording_2026-11-27_00-35-48"]
videos = [v for v in sorted(glob.glob("recording_*.mp4"))
          if v.rsplit(".", 1)[0] not in EXCLUDE]
print(f"Found {len(videos)} recordings")

all_windows = []
for video in videos:
    base = video.rsplit(".", 1)[0]
    labels = f"{base}_labels.csv"
    out = f"{base}_windows.csv"
    if not os.path.exists(labels):
        print(f"SKIP {video}: no labels file")
        continue
    stale = os.path.exists(out) and "microsleep_count" not in pd.read_csv(out, nrows=1).columns
    if stale or not os.path.exists(out):
        print(f"Processing {video} ...")
        df, fps = F.extract_frames(video)
        lab = pd.read_csv(labels)[["frame_idx", "label"]]
        df = df.merge(lab, on="frame_idx", how="left")
        df.to_csv(f"{base}_frames.csv", index=False)
        F.build_windows(df, fps).to_csv(out, index=False)
    w = pd.read_csv(out)
    w["session"] = base
    all_windows.append(w)

data = pd.concat(all_windows, ignore_index=True)
data.to_csv("all_windows.csv", index=False)
print(f"\nSaved all_windows.csv with {len(data)} windows")
print(data["label"].value_counts())