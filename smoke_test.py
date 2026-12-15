"""Check the code runs end to end on random fake clips. No dataset needed.

    python smoke_test.py
"""
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch

from common import encode, error_rates, greedy, read_align

HERE = pathlib.Path(__file__).parent


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        (tmp / "a.align").write_text("0 1 sil\n1 2 bin\n2 3 blue\n3 4 sp\n4 5 now\n")
        assert read_align(tmp / "a.align") == "bin blue now"

        # decoding: a blank between equal letters keeps both, a plain repeat merges
        ids = [encode("a")[0]] * 2 + [0] + encode("a") + encode("b") * 2
        assert greedy(torch.eye(28)[ids]) == "aab"
        assert error_rates([("bin blue", "bin blue")]) == (0.0, 0.0)
        assert error_rates([("bin blue", "bin glue")]) == (1 / 8, 1 / 2)

        rng = np.random.default_rng(0)
        for speaker in ("s1", "s2"):
            (tmp / speaker).mkdir()
            for i in range(20):
                np.savez(tmp / speaker / f"{i}.npz", text="bin blue at f two now",
                         frames=rng.integers(0, 256, (75, 50, 100), np.uint8))
        subprocess.run(
            [sys.executable, HERE / "train.py", "--train", "s1", "--test", "s2",
             "--data", tmp, "--out", tmp / "model.pt", "--epochs", "2",
             "--batch", "4", "--workers", "2"], check=True)
    print("smoke test passed")


if __name__ == "__main__":
    main()
