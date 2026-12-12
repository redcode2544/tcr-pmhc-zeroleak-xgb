#!/usr/bin/env python3
"""
Quick verification script: loads our saved XGBoost models and evaluates
Test Natural ROC-AUC on Zero-TCR-Leakage 80/10/10 (runs in ~15 seconds).
"""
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
DATA_DIR = ROOT / "data/splits_80_10_10"
TOK3D_PATH = ROOT / "data/tok3d/our_tok3d_all.npz"
MODELS_DIR = ROOT / "models"


def main():
    tr_df = pd.read_csv(DATA_DIR / "train_natural.csv")
    va_df = pd.read_csv(DATA_DIR / "val_natural.csv")
    te_df = pd.read_csv(DATA_DIR / "test_natural.csv")

    # Verify ZERO TCR leakage
    tr_t = set(zip(tr_df["tcra_seq"], tr_df["tcrb_seq"]))
    va_t = set(zip(va_df["tcra_seq"], va_df["tcrb_seq"]))
    te_t = set(zip(te_df["tcra_seq"], te_df["tcrb_seq"]))
    assert len(tr_t & va_t) == 0 and len(tr_t & te_t) == 0 and len(va_t & te_t) == 0
    print(f"Verified ZERO TCR leakage | Train={len(tr_df)}, Val={len(va_df)}, Test={len(te_df)}")

    y_va = va_df["label"].values
    y_te = te_df["label"].values

    X_va_d = build_seq_dense_features(va_df)
    X_te_d = build_seq_dense_features(te_df)
    _, [X_va_k, X_te_k] = fit_transform_kmer_svd(tr_df, [va_df, te_df])
    X_va_seq = np.hstack([X_va_d, X_va_k])
    X_te_seq = np.hstack([X_te_d, X_te_k])

    X_va_3d = build_3d_interface_features(va_df, TOK3D_PATH)
    X_te_3d = build_3d_interface_features(te_df, TOK3D_PATH)
    X_va_s3d = np.hstack([X_va_seq, X_va_3d])
    X_te_s3d = np.hstack([X_te_seq, X_te_3d])

    _, K_va, K_te = compute_oof_tcr_kernel_features(tr_df, va_df, te_df)

    checks = [
        ("XGB Tuned (Seq+3D + OOF TCR-Kernel)", "xgb_tuned_seqplus3dplustcrkernel.json", np.hstack([X_va_s3d, K_va]), np.hstack([X_te_s3d, K_te])),
        ("XGB Tuned (SeqOnly + OOF TCR-Kernel)", "xgb_tuned_seqonlyplustcrkernel.json", np.hstack([X_va_seq, K_va]), np.hstack([X_te_seq, K_te])),
        ("XGB Tuned (SeqOnly)", "xgb_tuned_seqonly.json", X_va_seq, X_te_seq),
        ("XGB Tuned (Seq+3D)", "xgb_tuned_seqplus3d.json", X_va_s3d, X_te_s3d),
    ]

    print("\n=== Verified Zero-Leak 80/10/10 Test Natural ROC-AUC ===")
    for name, fname, Xv, Xt in checks:
        clf = xgb.XGBClassifier()
        clf.load_model(MODELS_DIR / fname)
        va_auc = roc_auc_score(y_va, clf.predict_proba(Xv)[:, 1])
        te_auc = roc_auc_score(y_te, clf.predict_proba(Xt)[:, 1])
        print(f"  {name:38s} | Val ROC-AUC = {va_auc:.4f} | Test Natural ROC-AUC = {te_auc:.4f}")


if __name__ == "__main__":
    main()
