"""Read lips from video clips with a trained model.

    python demo.py data/raw/s4/bbae9n.mpg [more clips] [--model model7.pt]

With no clips given, it picks a few held-out GRID clips and shows the true sentence too.
"""
import argparse
import pathlib
import random

import torch

import prepare
from common import LipReader, greedy, read_align
from train import split

HERE = pathlib.Path(__file__).parent
TRAIN, TEST = ["s1", "s2", "s3", "s5", "s6", "s7", "s10"], ["s4"]


def examples(n=4):
    """n held-out clips from training speakers and n from the unseen speaker."""
    parts = split(prepare.DATA / "mouths", TRAIN, TEST)
    picks = []
    for name in ("seen", "unseen"):
        for clip in random.Random(1).sample(parts[name], n):
            picks.append((name, prepare.DATA / "raw" / clip.parent.name / f"{clip.stem}.mpg"))
    return picks


def truth(video):
    """The GRID sentence for this clip, if an alignment file with its name exists."""
    found = [p for p in (prepare.DATA / "alignments").rglob(f"{video.stem}.align")
             if "__MACOSX" not in p.parts]
    return read_align(found[0]) if found else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*", type=pathlib.Path)
    ap.add_argument("--model", type=pathlib.Path, default=HERE / "model7.pt")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.model, weights_only=False, map_location=device)
    model = LipReader().to(device).eval()
    model.load_state_dict(ckpt["model"])
    prepare.init_worker()  # loads the face landmarker

    for label, video in [("yours", v) for v in args.videos] or examples():
        frames = prepare.crop_video(video, prepare.landmarker)
        if frames is None:
            print(f"{video}: could not read the video or find a face")
            continue
        x = (torch.from_numpy(frames).float() - ckpt["mean"]) / ckpt["std"]
        with torch.no_grad():
            text = greedy(model(x[None, None].to(device))[0].cpu())
        print(f"[{label}] {video.parent.name}/{video.name}")
        print(f"   model: {text}")
        if (actual := truth(video)) is not None:
            print(f"   truth: {actual}")


if __name__ == "__main__":
    main()
