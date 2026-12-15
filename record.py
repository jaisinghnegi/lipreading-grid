"""Record yourself saying prompted sentences, to fine-tune the model on your face.

    python record.py [--camera 0]

SPACE records 3 seconds, U deletes the last one, N picks another sentence, Q quits.
Only the small grayscale mouth crops are saved, in data/mouths/me.
"""
import argparse

import numpy as np

import prepare
import webcam

OUT = prepare.DATA / "mouths" / "me"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    saved = []  # this session only, so U never removes older recordings

    def total():
        return len(list(OUT.glob("*.npz")))

    def save(prompt, clip):
        number = max((int(p.stem) for p in OUT.glob("*.npz")), default=0) + 1
        path = OUT / f"{number:04d}.npz"
        np.savez_compressed(path, frames=clip, text=prompt)
        saved.append(path)
        return f"saved, {total()} clips so far"

    def undo():
        if not saved:
            return "Nothing from this session to delete"
        saved.pop().unlink()
        return f"Deleted the last clip, {total()} left"

    print(f"{total()} clips recorded so far; aim for about 300")
    webcam.capture(args.camera, save, undo, heading="Recorded:",
                   keys="SPACE record   U delete last   N new sentence   Q quit")
    print(f"{total()} clips in {OUT}")


if __name__ == "__main__":
    main()
