# Lip reading from silent video

A 3D CNN and a bidirectional LSTM read GRID mouth frames and write out the sentence, trained with CTC.

## Run

```powershell
py -3.12 -m venv --system-site-packages .venv
.\.venv\Scripts\Activate.ps1
pip install opencv-python mediapipe
python download.py
python prepare.py
python train.py --train s1 s2 s3 --test s4
```

`python demo.py` reads a few held-out clips with `model7.pt` and prints the model's sentence
next to the true one. Pass video paths to read your own clips.

`python webcam.py` opens your camera with the text beside it: press SPACE, say the sentence
shown, and read what the model saw.

To tune it to your own face, record about 300 sentences with `python record.py`, then run
`python finetune.py`. It writes `model_me.pt`, which `webcam.py` uses from then on. In a test
with 300 clips from the unseen speaker s4 standing in for a new user, the error on 700 other
s4 clips fell from 40.0% to 8.2% CER (61.0% to 22.4% WER). A real webcam is harder: tuned
on only 51 clips of the author's own webcam footage, the error stayed near 50% CER (it
overfit those clips), so expect to need a few hundred recordings and still to fall well short
of the studio numbers.

`python smoke_test.py` checks the training code on fake clips, without the dataset.

## Results

Speaker s4 is never trained on; the same 1,000 s4 clips score both models. Checkpoints were
picked on held-out clips from the training speakers.

| Training speakers | Train clips | Seen CER | Seen WER | Unseen CER | Unseen WER |
| :-- | :-: | :-: | :-: | :-: | :-: |
| s1-s3 (`model.pt`) | 2,701 | 15.6% | 40.3% | 47.7% | 76.2% |
| s1-s3, s5-s7, s10 (`model7.pt`) | 6,301 | 5.4% | 16.6% | 39.6% | 60.6% |

The seen-speaker columns use 149 and 349 clips from different speaker sets, so compare them
loosely. `model7.pt` was trained for 28 epochs, then 32 more from that checkpoint with a fresh
optimizer. The unseen numbers come from a single speaker.

To rebuild the second model:

```powershell
python download.py --speakers 1 2 3 4 5 6 7 10
python prepare.py
python train.py --train s1 s2 s3 s5 s6 s7 s10 --test s4 --out model7.pt
```

Some GRID alignment folders are mislabelled (s5 and s6 are swapped, s10's files sit in s13),
so `prepare.py` falls back to matching by filename, which encodes the sentence.

## Limits

GRID is recorded in controlled conditions and every sentence follows the same six-word grammar,
so it is far easier than real CCTV footage. With only a few training speakers, expect the error on
new speakers to be much higher than on seen ones. A match or transcript is a lead for an expert to
check, not proof.

## Data

GRID Audio-Visual Speech Corpus (Cooke, Barker, Cunningham, Shao), CC BY 4.0,
<https://zenodo.org/records/3625687>. The data is not included here.
