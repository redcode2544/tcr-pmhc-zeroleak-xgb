#!/usr/bin/env python3
"""
Train our best Tuned XGBoost models from scratch on Zero-TCR-Leakage 80/10/10 (or 60/20/20).
Usage:
  python scripts/train_xgb_tuned.py --split 80_10_10
  python scripts/train_xgb_tuned.py --split 60_20_20
"""
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from features import (
    build_seq_dense_features,
    fit_transform_kmer_svd,
    build_3d_interface_features,
    compute_oof_tcr_kernel_features,
)

ROOT = Path(__file__).resolve().parent.parent


def train_and_eval(name, cfg, X_tr, y_tr, X_va, y_va, X_te, y_te, seeds=(42, 101, 202, 303, 404)):
    va_preds, te_preds = [], []
    first_va_auc = first_te_auc = None
    for idx, s in enumerate(seeds):
        clf = xgb.XGBClassifier(
            n_estimators=2500,
            learning_rate=cfg["lr"],
            max_depth=cfg["max_depth"],
            min_child_weight=cfg["min_child_weight"],
            subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample_bytree"],
            reg_alpha=cfg["reg_alpha"],
            reg_lambda=cfg["reg_lambda"],
            scale_pos_weight=cfg["spw"],
            eval_metric="auc",
            early_stopping_rounds=80,
            tree_method="hist",
            random_state=s,
            n_jobs=-1,
        )
        clf.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        vp = clf.predict_proba(X_va)[:, 1]
        tp = clf.predict_proba(X_te)[:, 1]
        if idx == 0:
            first_va_auc = roc_auc_score(y_va, vp)
            first_te_auc = roc_auc_score(y_te, tp)
        va_preds.append(vp)
        te_preds.append(tp)

    bag_va = roc_auc_score(y_va, np.mean(va_preds, axis=0))
    bag_te = roc_auc_score(y_te, np.mean(te_preds, axis=0))
    print(f"  {name:34s} | Single: Val={first_va_auc:.4f}, Test={first_te_auc:.4f} | 5-Seed Bag: Val={bag_va:.4f}, Test={bag_te:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["80_10_10", "60_20_20"], default="80_10_10")
    args = parser.parse_args()

    t0 = time.time()
    data_dir = ROOT / f"data/splits_{args.split}"
    tok3d_path = ROOT / "data/tok3d/our_tok3d_all.npz"

    tr_df = pd.read_csv(data_dir / "train_natural.csv")
    va_df = pd.read_csv(data_dir / "val_natural.csv")
    te_df = pd.read_csv(data_dir / "test_natural.csv")

    tr_t = set(zip(tr_df["tcra_seq"], tr_df["tcrb_seq"]))
    va_t = set(zip(va_df["tcra_seq"], va_df["tcrb_seq"]))
    te_t = set(zip(te_df["tcra_seq"], te_df["tcrb_seq"]))
    assert len(tr_t & va_t) == 0 and len(tr_t & te_t) == 0 and len(va_t & te_t) == 0
    print(f"Split {args.split} | ZERO TCR Leakage verified | Train={len(tr_df)}, Val={len(va_df)}, Test={len(te_df)}")

    y_tr, y_va, y_te = tr_df["label"].values, va_df["label"].values, te_df["label"].values
    spw_full = float((y_tr == 0).sum() / (y_tr == 1).sum())

    X_tr_d = build_seq_dense_features(tr_df)
    X_va_d = build_seq_dense_features(va_df)
    X_te_d = build_seq_dense_features(te_df)
    X_tr_k, [X_va_k, X_te_k] = fit_transform_kmer_svd(tr_df, [va_df, te_df])
    X_tr_seq = np.hstack([X_tr_d, X_tr_k])
    X_va_seq = np.hstack([X_va_d, X_va_k])
    X_te_seq = np.hstack([X_te_d, X_te_k])

    X_tr_3d = build_3d_interface_features(tr_df, tok3d_path)
    X_va_3d = build_3d_interface_features(va_df, tok3d_path)
    X_te_3d = build_3d_interface_features(te_df, tok3d_path)
    X_tr_s3d = np.hstack([X_tr_seq, X_tr_3d])
    X_va_s3d = np.hstack([X_va_seq, X_va_3d])
    X_te_s3d = np.hstack([X_te_seq, X_te_3d])

    K_tr, K_va, K_te = compute_oof_tcr_kernel_features(tr_df, va_df, te_df)

    print(f"\n=== Training Best Tuned XGBoost Configs ({args.split}, Test Natural ROC-AUC) ===")
    train_and_eval(
        "XGB (SeqOnly + OOF TCR-Kernel)",
        dict(max_depth=4, min_child_weight=8, colsample_bytree=0.35, subsample=0.8, reg_alpha=2.0, reg_lambda=10.0, lr=0.03, spw=spw_full),
        np.hstack([X_tr_seq, K_tr]), y_tr,
        np.hstack([X_va_seq, K_va]), y_va,
        np.hstack([X_te_seq, K_te]), y_te,
    )
    train_and_eval(
        "XGB (Seq+3D + OOF TCR-Kernel)",
        dict(max_depth=4, min_child_weight=3, colsample_bytree=0.5, subsample=0.85, reg_alpha=0.5, reg_lambda=5.0, lr=0.02, spw=1.0),
        np.hstack([X_tr_s3d, K_tr]), y_tr,
        np.hstack([X_va_s3d, K_va]), y_va,
        np.hstack([X_te_s3d, K_te]), y_te,
    )
    print(f"\nElapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
