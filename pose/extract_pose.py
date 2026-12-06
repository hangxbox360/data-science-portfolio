"""Extract MediaPipe pose landmarks from action video clips.

Each class is a sub-folder of video clips (jump, kick, point, punch, run, stand, walk).
For every clip we sample T frames evenly, run the MediaPipe Pose Landmarker on each frame,
and store the 33 body landmarks (x, y, z, visibility). Clips shorter than T frames are skipped.

Output: one .npz file with
    X      (N, T, 33, 4) float32 landmarks (zeros where no person was found)
    found  (N, T) bool, True where a pose was detected
    y      (N,) int class index
    group  (N,) str source recording, used for leakage-free splits
    view   (N,) str camera view ("E" / "F" for multi-view recordings, "-" otherwise)
    files  (N,) str clip file name

Usage:
    python pose/extract_pose.py --data <ActionDATA folder> --model models/pose_landmarker_full.task \
        --out data/pose_landmarks.npz
"""
import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

CLASSES = ["jump", "kick", "point", "punch", "run", "stand", "walk"]
VIDEO_EXT = {".avi", ".mp4"}


def source_of(name: str):
    """Return (group, view) for a clip file name.

    ISLDAS_federico_10_E_t1021.avi -> ("federico_10", "E")   segments of one long recording
    daria_jump.avi                 -> ("daria", "-")         one subject
    28_15_3.avi                    -> ("p28", "-")           one subject
    """
    stem = Path(name).stem
    m = re.match(r"ISLDAS_(\w+?_\d+)_([EF])_t\d+$", stem)
    if m:
        return m.group(1), m.group(2)
    m = re.match(r"(\d+)_\d+_\d+$", stem)
    if m:
        return "p" + m.group(1), "-"
    return stem.split("_")[0], "-"


def read_frames(path: Path, n_frames: int):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    if len(frames) < n_frames:
        return None, fps
    idx = np.linspace(0, len(frames) - 1, n_frames).round().astype(int)
    return [frames[i] for i in idx], fps


def landmarks_for_clip(frames, model_path: str, fps: float):
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    out = np.zeros((len(frames), 33, 4), np.float32)
    found = np.zeros(len(frames), bool)
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for t, frame in enumerate(frames):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(t * 1000 / fps))
            if result.pose_landmarks:
                lm = result.pose_landmarks[0]
                out[t] = [[p.x, p.y, p.z, p.visibility] for p in lm]
                found[t] = True
    return out, found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="models/pose_landmarker_full.task")
    ap.add_argument("--out", default="data/pose_landmarks.npz")
    ap.add_argument("--frames", type=int, default=30)
    args = ap.parse_args()

    root = Path(args.data)
    X, F, y, groups, views, files = [], [], [], [], [], []
    skipped = 0
    for ci, cls in enumerate(CLASSES):
        clips = sorted(p for p in (root / cls).iterdir() if p.suffix.lower() in VIDEO_EXT)
        # one Weizmann clip exists as both .avi and .mp4: keep only the first copy of each name
        seen = set()
        for path in clips:
            if path.stem in seen:
                continue
            seen.add(path.stem)
            frames, fps = read_frames(path, args.frames)
            if frames is None:
                skipped += 1
                continue
            lm, found = landmarks_for_clip(frames, args.model, fps)
            g, v = source_of(path.name)
            X.append(lm); F.append(found); y.append(ci)
            groups.append(g); views.append(v); files.append(path.name)
        print(f"{cls:6s} clips kept: {sum(1 for c in y if c == ci)}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=np.stack(X), found=np.stack(F), y=np.array(y),
                        group=np.array(groups), view=np.array(views), files=np.array(files),
                        classes=np.array(CLASSES))
    print(f"saved {len(y)} clips to {out} (skipped {skipped} clips shorter than {args.frames} frames)")


if __name__ == "__main__":
    main()
