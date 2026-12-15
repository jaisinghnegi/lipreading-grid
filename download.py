"""Download a few GRID speakers, the alignments and the MediaPipe face model.

    python download.py                 # speakers 1-4, about 1.7 GB
    python download.py --speakers 1 2  # fewer
"""
import argparse
import hashlib
import json
import pathlib
import urllib.request
import zipfile

RECORD = "https://zenodo.org/api/records/3625687"
FACE_MODEL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
              "face_landmarker/float16/1/face_landmarker.task")
DATA = pathlib.Path(__file__).parent / "data"


def fetch(url, dest, md5=None):
    if not dest.exists():
        print("downloading", dest.name, flush=True)
        part = dest.with_name(dest.name + ".part")
        urllib.request.urlretrieve(url, part)
        part.replace(dest)
    if md5:
        h = hashlib.md5()
        with open(dest, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != md5:
            raise SystemExit(f"{dest} is corrupt: delete it and run again")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", type=int, nargs="+", default=[1, 2, 3, 4])
    args = ap.parse_args()

    DATA.mkdir(exist_ok=True)
    fetch(FACE_MODEL, DATA / "face_landmarker.task")
    with urllib.request.urlopen(RECORD) as r:
        files = {f["key"]: f for f in json.load(r)["files"]}
    for name in ["alignments.zip"] + [f"s{n}.zip" for n in args.speakers]:
        info = files[name]
        fetch(info["links"]["self"], DATA / name, info["checksum"].removeprefix("md5:"))
        out = DATA / ("alignments" if name == "alignments.zip" else "raw")
        with zipfile.ZipFile(DATA / name) as z:
            z.extractall(out)
    print("done")


if __name__ == "__main__":
    main()
