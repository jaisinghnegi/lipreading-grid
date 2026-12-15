"""Live demo: camera on the left, what the model reads from your lips on the right.

    python webcam.py [--camera 0] [--model model7.pt]

Uses model_me.pt (made by record.py and finetune.py) when it exists, else model7.pt.

SPACE records 3 seconds while you say the sentence shown, N picks another, Q quits.
The model only knows GRID's six-word sentences. Video stays in memory and is not saved.
"""
import argparse
import pathlib
import random
import time

import cv2
import mediapipe as mp
import numpy as np
import torch

import prepare
from common import LipReader, greedy

HERE = pathlib.Path(__file__).parent
SECONDS, FPS = 3.0, 25  # GRID clips are 75 frames at 25 fps
GRAMMAR = [
    "bin lay place set", "blue green red white", "at by in with",
    " ".join("abcdefghijklmnopqrstuvxyz"),  # GRID has no w
    "zero one two three four five six seven eight nine", "again now please soon"]
PANEL = 520
KEYS = "SPACE record   N new sentence   Q quit"


def sentence():
    return " ".join(random.choice(words.split()) for words in GRAMMAR)


def find_face(frame, landmarker):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    found = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    return found.face_landmarks[0] if found.face_landmarks else None


def mouth_clip(frames, times, landmarker):
    """Resample to 25 fps and crop the mouth: (75, 50, 100), or None without a face."""
    wanted = np.arange(int(SECONDS * FPS)) / FPS
    picks = np.searchsorted(times, wanted).clip(0, len(frames) - 1)
    crops, last, missed, cache = [], None, 0, {}
    for i in picks:
        if i not in cache:
            face = find_face(frames[i], landmarker)
            last = face or last
            cache[i] = (None if last is None else prepare.mouth_crop(frames[i], last), face is None)
        crop, lost = cache[i]
        crops.append(crop)
        missed += lost
    if missed > len(crops) // 4 or all(c is None for c in crops):
        return None
    first = next(c for c in crops if c is not None)
    return np.stack([first if c is None else c for c in crops])


def normalise(clip):
    """By the clip's own brightness and contrast, since webcam lighting differs from GRID."""
    x = torch.from_numpy(clip).float()
    return (x - x.mean()) / (x.std() + 1e-6)


def read_clip(clip, model, device):
    with torch.no_grad():
        return greedy(model(normalise(clip)[None, None].to(device))[0].cpu())


def load_model(path, device):
    model = LipReader().to(device).eval()
    model.load_state_dict(torch.load(path, weights_only=False, map_location=device)["model"])
    return model


def draw(frame, prompt, status, history, mouth, heading="The model read:", keys=KEYS):
    """Mirrored camera picture plus the text panel."""
    view = cv2.flip(frame, 1)
    view = cv2.resize(view, (int(view.shape[1] * 540 / view.shape[0]), 540))
    panel = np.full((540, PANEL, 3), 30, np.uint8)

    def put(text, y, color=(230, 230, 230), scale=0.65):
        cv2.putText(panel, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    put("Say this:", 35, (150, 150, 150))
    put(prompt, 68, (80, 220, 255), 0.8)
    put(status, 110, (120, 220, 120))
    put(heading, 165, (150, 150, 150))
    for row, (said, read) in enumerate(history[-4:][::-1]):
        y = 200 + row * 68
        put(read or "(nothing)", y, scale=0.8)
        put(f"prompt was: {said}", y + 26, (130, 130, 130), 0.5)
    if mouth is not None:
        panel[470:520, 400:500] = cv2.cvtColor(mouth, cv2.COLOR_GRAY2BGR)
    put(keys, 535, (150, 150, 150), 0.45)
    return np.hstack([view, panel])


def capture(camera_index, on_clip, on_undo=None, **labels):
    """The camera window. on_clip(prompt, clip) returns the line to show for that recording;
    on_undo() (key U) removes the last one and returns a status message."""
    prepare.init_worker()
    landmarker = prepare.landmarker
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise SystemExit("could not open the camera: close other apps using it, or try --camera 1")

    prompt, status, history = sentence(), "Press SPACE, then speak", []
    recording, frames, times, mouth, start = False, [], [], None, 0.0
    title = "Lip reader"
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        if recording:
            elapsed = time.monotonic() - start
            frames.append(frame.copy())
            times.append(elapsed)
            status = f"RECORDING  {max(SECONDS - elapsed, 0):.1f} s"
        else:
            face = find_face(frame, landmarker)
            mouth = None if face is None else prepare.mouth_crop(frame, face)
        cv2.imshow(title, draw(frame, prompt, status, history, mouth, **labels))
        key = cv2.waitKey(1) & 0xFF
        if recording and times[-1] >= SECONDS:
            recording = False
            cv2.imshow(title, draw(frame, prompt, "Working...", history, mouth, **labels))
            cv2.waitKey(1)
            clip = mouth_clip(frames, np.array(times), landmarker)
            if clip is None:
                status = "No face found. Face the camera and retry"
            else:
                history.append((prompt, on_clip(prompt, clip)))
                prompt, status = sentence(), "Press SPACE, then speak"
        elif key == ord(" ") and not recording:
            recording, frames, times, start = True, [], [], time.monotonic()
        elif key == ord("n") and not recording:
            prompt = sentence()
        elif key == ord("u") and on_undo and not recording:
            status = on_undo()
            history = history[:-1]
        if key == ord("q") or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            break
    camera.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--model", type=pathlib.Path)
    args = ap.parse_args()

    path = args.model or HERE / "model_me.pt"
    if not path.exists() and not args.model:
        path = HERE / "model7.pt"
    print("using", path.name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(path, device)
    capture(args.camera, lambda prompt, clip: read_clip(clip, model, device))


if __name__ == "__main__":
    main()
