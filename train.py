"""Train with CTC, then report error rates on seen and unseen speakers.

    python train.py --train s1 s2 s3 --test s4
"""
import argparse
import pathlib
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from common import LipReader, encode, error_rates, greedy

HERE = pathlib.Path(__file__).parent


class Clips(Dataset):
    def __init__(self, paths, mean, std, augment=False):
        self.paths, self.mean, self.std, self.augment = paths, mean, std, augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with np.load(self.paths[i]) as z:
            frames, text = z["frames"], str(z["text"])
        x = (torch.from_numpy(frames).float() - self.mean) / self.std
        if self.augment and random.random() < 0.5:
            x = x.flip(-1)
        return x, text


def collate(batch):
    xs, texts = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs])
    x = nn.utils.rnn.pad_sequence(xs, batch_first=True).unsqueeze(1)
    return x, lengths, texts


def split(data, train_speakers, test_speakers):
    """Test speakers are never trained on. Each training speaker also gives 5% of its
    clips to pick the checkpoint (val) and 5% to report seen-speaker error (seen)."""
    overlap = set(train_speakers) & set(test_speakers)
    if overlap:
        raise SystemExit(f"speakers in both train and test: {sorted(overlap)}")
    parts = {"train": [], "val": [], "seen": [], "unseen": []}
    for s in train_speakers + test_speakers:
        clips = sorted((data / s).glob("*.npz"))
        if len(clips) < 3:
            raise SystemExit(f"not enough clips for {s} in {data}: run prepare.py")
        if s in test_speakers:
            parts["unseen"] += clips
            continue
        random.Random(0).shuffle(clips)
        n = max(1, len(clips) // 20)
        parts["val"] += clips[:n]
        parts["seen"] += clips[n:2 * n]
        parts["train"] += clips[2 * n:]
    return parts


def statistics(paths):
    """Pixel mean and std from training clips only."""
    total = square = count = 0.0
    for p in paths:
        with np.load(p) as z:
            f = z["frames"].astype(np.float64)
        total += f.sum()
        square += (f ** 2).sum()
        count += f.size
    mean = total / count
    return mean, max((square / count - mean ** 2) ** 0.5, 1e-6)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    pairs = []
    for x, lengths, texts in loader:
        logp = model(x.to(device)).cpu()
        pairs += [(t, greedy(lp[:n])) for t, lp, n in zip(texts, logp, lengths)]
    return error_rates(pairs), pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["s1", "s2", "s3"])
    ap.add_argument("--test", nargs="+", default=["s4"])
    ap.add_argument("--data", type=pathlib.Path, default=HERE / "data" / "mouths")
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "model.pt")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true",
                    help="continue from the weights in --out for --epochs more epochs")
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parts = split(args.data, args.train, args.test)
    mean, std = statistics(parts["train"])
    print(device, {k: len(v) for k, v in parts.items()})

    def loader(name):
        train = name == "train"
        return DataLoader(Clips(parts[name], mean, std, augment=train), args.batch,
                          shuffle=train, collate_fn=collate, num_workers=args.workers,
                          persistent_workers=args.workers > 0)

    loaders = {k: loader(k) for k in parts}
    model = LipReader().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    best = float("inf")
    if args.resume:  # the optimizer starts fresh; only the weights are saved
        model.load_state_dict(torch.load(args.out, weights_only=False)["model"])
        best = evaluate(model, loaders["val"], device)[0][0]
        print(f"resumed from {args.out.name}: val CER {best:.3f}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, lengths, texts in loaders["train"]:
            targets = torch.tensor([i for t in texts for i in encode(t)])
            target_lengths = torch.tensor([len(t) for t in texts])
            opt.zero_grad()
            with torch.autocast(device, enabled=device == "cuda"):
                logp = model(x.to(device))
            loss = ctc(logp.transpose(0, 1), targets.to(device), lengths, target_lengths)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(texts)

        (cer, wer), pairs = evaluate(model, loaders["val"], device)
        print(f"epoch {epoch}: loss {total / len(parts['train']):.3f} "
              f"val CER {cer:.3f} WER {wer:.3f} e.g. {pairs[0]}", flush=True)
        if cer < best:
            best = cer
            torch.save({"model": model.state_dict(), "mean": mean, "std": std}, args.out)

    model.load_state_dict(torch.load(args.out, weights_only=False)["model"])
    for name in ("seen", "unseen"):
        (cer, wer), _ = evaluate(model, loaders[name], device)
        print(f"{name} speakers: CER {cer:.3f} WER {wer:.3f}")


if __name__ == "__main__":
    main()
