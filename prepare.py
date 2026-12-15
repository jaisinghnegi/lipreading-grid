"""Crop the mouth from every GRID video and save one .npz per clip.

    python prepare.py
"""
import multiprocessing
import os
import pathlib

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from common import read_align

DATA = pathlib.Path(__file__).parent / "data"


def mouth_crop(frame, landmarks):
    """100x50 grayscale box centred between the mouth corners (points 61 and 291)."""
    h, w = frame.shape[:2]
    a, b = landmarks[61], landmarks[291]
    cx, cy = (a.x + b.x) / 2 * w, (a.y + b.y) / 2 * h
    half_w = max(np.hypot((a.x - b.x) * w, (a.y - b.y) * h) * 0.8, 1.0)
    crop = cv2.getRectSubPix(frame, (int(2 * half_w), int(half_w)), (cx, cy))
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (100, 50))


def crop_video(path, landmarker):
    cap = cv2.VideoCapture(str(path))
    frames, last, missed = [], None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        found = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if found.face_landmarks:
            last = found.face_landmarks[0]
        else:
            missed += 1
        if last is not None:
            frames.append(mouth_crop(frame, last))
        else:
            frames.append(None)
    cap.release()
    # skip clips that are unreadable or mostly without a face
    if not frames or missed > len(frames) // 4:
        return None
    first = next(f for f in frames if f is not None)
    return np.stack([first if f is None else f for f in frames])


def init_worker():
    global landmarker
    cv2.setNumThreads(1)  # one core per worker process
    options = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(
            model_asset_buffer=(DATA / "face_landmarker.task").read_bytes()),
        num_faces=1)
    landmarker = vision.FaceLandmarker.create_from_options(options)


def prepare_clip(job):
    video, align, out = job
    if out.exists():
        return True
    frames = crop_video(video, landmarker) if align else None
    if frames is None:
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.stem + ".part.tmp")  # never leave a half-written clip
    with open(part, "wb") as f:
        np.savez_compressed(f, frames=frames, text=read_align(align))
    part.replace(out)
    return True


def main():
    videos = sorted(p for p in (DATA / "raw").rglob("*.mpg")
                    if "__MACOSX" not in p.parts)  # the zips carry macOS junk copies
    if not videos:
        raise SystemExit("no .mpg files under data/raw: run download.py first")
    aligns = {(p.parent.name, p.stem): p for p in (DATA / "alignments").rglob("*.align")
              if "__MACOSX" not in p.parts}
    # Some alignment folders are mislabelled (s5 and s6 are swapped, s10's files sit in s13).
    # A GRID filename encodes its sentence, so a same-named file holds the same text.
    by_name = {stem: p for (_, stem), p in aligns.items()}
    jobs = []
    for video in videos:
        speaker = next(p for p in video.relative_to(DATA / "raw").parts
                       if p[0] == "s" and p[1:].isdigit())
        jobs.append((video, aligns.get((speaker, video.stem)) or by_name.get(video.stem),
                     DATA / "mouths" / speaker / f"{video.stem}.npz"))

    done = skipped = 0
    with multiprocessing.Pool(max(1, (os.cpu_count() or 2) // 2), init_worker) as pool:
        for ok in pool.imap_unordered(prepare_clip, jobs, chunksize=4):
            done += ok
            skipped += not ok
            if (done + skipped) % 200 == 0:
                print(done + skipped, "of", len(jobs), flush=True)
    print(f"prepared {done} clips, skipped {skipped}")


if __name__ == "__main__":
    main()
