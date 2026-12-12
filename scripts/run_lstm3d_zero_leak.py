#!/usr/bin/env python3
"""
Baseline reproduction: Panuwid's exact PyTorch Tuned LSTM3D (1,319,105 params, L=128)
trained on our Zero-TCR-Leakage 80/10/10 (or 60/20/20) dataset without undersampling.
Usage:
  python scripts/run_lstm3d_zero_leak.py --split 80_10_10
"""
import argparse
import copy
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
SEED = 1757
L_TARGET = 128


class Embed(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.aa = nn.Embedding(20, d // 2)
        self.ch = nn.Embedding(4, d // 4)
        self.ft = nn.Linear(6, d - d // 2 - d // 4)
        self.norm = nn.LayerNorm(d)

    def forward(self, aa, ch, ft):
        return self.norm(torch.cat([self.aa(aa), self.ch(ch), self.ft(ft)], dim=-1))


class LSTM3DTunable(nn.Module):
    def __init__(self, d=256, layers=1, bidir=True, drop=0.1):
        super().__init__()
        self.emb = Embed(d)
        self.rnn = nn.LSTM(d, d, num_layers=layers, batch_first=True,
                           bidirectional=bidir, dropout=drop if layers > 1 else 0.0)
        k = (2 if bidir else 1) * 2
        self.head = nn.Sequential(nn.Linear(k * d, d), nn.ReLU(),
                                  nn.Dropout(drop + 0.1), nn.Linear(d, 1))

    def forward(self, aa, ch, ft, mask):
        x = self.emb(aa, ch, ft)
        h, _ = self.rnn(x)
        m = mask.unsqueeze(-1).float()
        avg = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = h.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
        return self.head(torch.cat([avg, mx], dim=-1)).squeeze(-1)


def pad_128(arr, val=0):
    if arr.shape[1] == L_TARGET:
        return arr
    pw = [(0, 0), (0, L_TARGET - arr.shape[1])] + [(0, 0)] * (arr.ndim - 2)
    return np.pad(arr, pw, mode="constant", constant_values=val)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["80_10_10", "60_20_20"], default="80_10_10")
    args = parser.parse_args()

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Device: {dev} | Split: {args.split} | Panuwid Exact Tuned LSTM3D")

    data_dir = ROOT / f"data/splits_{args.split}"
    tr_df = pd.read_csv(data_dir / "train_natural.csv")
    va_df = pd.read_csv(data_dir / "val_natural.csv")
    te_df = pd.read_csv(data_dir / "test_natural.csv")

    z = np.load(ROOT / "data/tok3d/our_tok3d_all.npz", allow_pickle=True)
    id_to_pos = {str(k): i for i, k in enumerate(z["pdb_ids"])}
    AA, CH, FT, MK = pad_128(z["aa"]), pad_128(z["ch"]), pad_128(z["ft"]), pad_128(z["mask"], False)

    def fetch(df):
        idx = np.array([id_to_pos[str(x).split(";")[0].strip()] for x in df["pan_indices"]], dtype=np.int64)
        return {
            "aa": AA[idx].astype(np.int64), "ch": CH[idx].astype(np.int64),
            "ft": FT[idx].astype(np.float32), "mask": MK[idx].astype(bool),
        }, df["label"].values.astype(np.float32)

    X_tr, y_tr = fetch(tr_df)
    X_va, y_va = fetch(va_df)
    X_te, y_te = fetch(te_df)

    model = LSTM3DTunable(256, 1, True, 0.1).to(dev)
    pw = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)], dtype=torch.float32, device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    def batches(X, y, shuf=False):
        order = np.random.permutation(len(y)) if shuf else np.arange(len(y))
        for i in range(0, len(y), 256):
            b = order[i : i + 256]
            yield (torch.from_numpy(X["aa"][b]).to(dev), torch.from_numpy(X["ch"][b]).to(dev),
                   torch.from_numpy(X["ft"][b]).to(dev), torch.from_numpy(X["mask"][b]).to(dev),
                   torch.from_numpy(y[b]).to(dev))

    @torch.no_grad()
    def pred(X, y):
        model.eval()
        return np.concatenate([model(a, c, f, m).float().cpu().numpy() for a, c, f, m, _ in batches(X, y, False)])

    best, best_state, bad = -1.0, None, 0
    for ep in range(1, 41):
        model.train()
        for a, c, f, m, yb in batches(X_tr, y_tr, True):
            opt.zero_grad()
            loss = lossf(model(a, c, f, m), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        va_auc = roc_auc_score(y_va, pred(X_va, y_va))
        print(f"Epoch {ep:2d}/40 | val_auc={va_auc:.4f}", flush=True)
        if va_auc > best:
            best, bad, best_state = va_auc, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= 8:
                break

    model.load_state_dict(best_state)
    te_auc = roc_auc_score(y_te, pred(X_te, y_te))
    print(f"\nBest Val ROC-AUC = {best:.4f} | Test Natural ROC-AUC = {te_auc:.4f}")


if __name__ == "__main__":
    main()
