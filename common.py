"""Text targets, model, decoding and error rates. No video libraries needed here."""
import torch
import torch.nn as nn

VOCAB = " abcdefghijklmnopqrstuvwxyz"  # index 0 is the CTC blank, so add 1


def read_align(path):
    """GRID alignment lines are 'start end word'; silence markers are dropped."""
    with open(path) as f:
        words = [line.split()[2] for line in f if line.strip()]
    return " ".join(w for w in words if w not in ("sil", "sp"))


def encode(text):
    return [VOCAB.index(c) + 1 for c in text]


class LipReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = nn.Sequential(  # 3D convolutions see motion over time
            nn.Conv3d(1, 32, (3, 5, 5), padding=(1, 2, 2)), nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(32, 64, (3, 5, 5), padding=(1, 2, 2)), nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.AdaptiveAvgPool3d((None, 4, 8)))
        self.rnn = nn.LSTM(64 * 4 * 8, 256, 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(512, len(VOCAB) + 1)

    def forward(self, x):  # x: (batch, 1, frames, 50, 100)
        f = self.front(x).permute(0, 2, 1, 3, 4).flatten(2)
        return self.out(self.rnn(f)[0]).float().log_softmax(-1)


def greedy(logp):
    """logp: (frames, classes). Merge repeats, then drop blanks."""
    out, prev = [], 0
    for i in logp.argmax(-1).tolist():
        if i != prev and i != 0:
            out.append(VOCAB[i - 1])
        prev = i
    return "".join(out)


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def error_rates(pairs):
    """pairs: list of (reference, hypothesis). Returns (CER, WER)."""
    cer = sum(edit_distance(r, h) for r, h in pairs) / sum(len(r) for r, _ in pairs)
    wer = (sum(edit_distance(r.split(), h.split()) for r, h in pairs)
           / sum(len(r.split()) for r, _ in pairs))
    return cer, wer
