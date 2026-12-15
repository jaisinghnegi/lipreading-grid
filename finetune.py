"""Fine-tune the trained model on your own recordings.

    python finetune.py

Takes about 10% of the clips to pick the checkpoint and 10% to report the error
before and after, and trains on the rest. Writes model_me.pt, which webcam.py picks up.
"""
import argparse
import pathlib
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import webcam
from common import encode
from train import collate, evaluate

HERE = pathlib.Path(__file__).parent


class MyClips(Dataset):
    def __init__(self, paths, augment=False):
        self.paths, self.augment = paths, augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with np.load(self.paths[i]) as z:
            clip, text = z["frames"], str(z["text"])
        if self.augment:  # small shifts and mirroring, so it does not memorise the framing
            padded = np.pad(clip, ((0, 0), (4, 4), (6, 6)), mode="edge")
            y, x = random.randint(0, 8), random.randint(0, 12)
            clip = padded[:, y:y + 50, x:x + 100]
            if random.random() < 0.5:
                clip = clip[:, :, ::-1]
            clip = clip.copy()
        return webcam.normalise(clip), text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, default=HERE / "data" / "mouths" / "me")
    ap.add_argument("--base", type=pathlib.Path, default=HERE / "model7.pt")
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "model_me.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    clips = sorted(args.data.glob("*.npz"))
    if len(clips) < 50:
        raise SystemExit(f"only {len(clips)} clips in {args.data}: record at least 50 (300 is better)")
    random.seed(0)
    torch.manual_seed(0)
    random.shuffle(clips)
    n = len(clips) // 10
    test, val, train = clips[:n], clips[n:2 * n], clips[2 * n:]
    print(f"train {len(train)}, val {len(val)}, test {len(test)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = webcam.load_model(args.base, device)

    def loader(paths, shuffle=False):
        return DataLoader(MyClips(paths, augment=shuffle), args.batch,
                          shuffle=shuffle, collate_fn=collate)

    train_loader, val_loader, test_loader = loader(train, True), loader(val), loader(test)
    (cer, wer), _ = evaluate(model, test_loader, device)
    print(f"before fine-tuning: CER {cer:.3f} WER {wer:.3f}", flush=True)
    before = cer, wer

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    best = evaluate(model, val_loader, device)[0][0]
    torch.save({"model": model.state_dict()}, args.out)  # kept if no epoch beats it
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, lengths, texts in train_loader:
            targets = torch.tensor([i for t in texts for i in encode(t)])
            target_lengths = torch.tensor([len(t) for t in texts])
            opt.zero_grad()
            logp = model(x.to(device))
            loss = ctc(logp.transpose(0, 1), targets.to(device), lengths, target_lengths)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(texts)
        (cer, wer), _ = evaluate(model, val_loader, device)
        print(f"epoch {epoch}: loss {total / len(train):.3f} val CER {cer:.3f} WER {wer:.3f}",
              flush=True)
        if cer < best:
            best = cer
            torch.save({"model": model.state_dict()}, args.out)

    model = webcam.load_model(args.out, device)
    (cer, wer), _ = evaluate(model, test_loader, device)
    print(f"test clips before: CER {before[0]:.3f} WER {before[1]:.3f}")
    print(f"test clips after:  CER {cer:.3f} WER {wer:.3f}")


if __name__ == "__main__":
    main()
