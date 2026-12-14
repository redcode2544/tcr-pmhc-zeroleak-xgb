# Zero-TCR-Leakage TCR–pMHC Binding Dataset & Tuned XGBoost Benchmark

Clean, conflict-free, **100% Zero-TCR-Leakage** paired $\alpha\beta$ TCR–pMHC dataset curated from [`KavrakiLab/STAG_public`](https://github.com/KavrakiLab/STAG_public), together with our **Tuned XGBoost** models (`Seq+3D + OOF TCR-Kernel` and `SeqOnly + OOF TCR-Kernel`) and precomputed 3D contact-residue tokens (`our_tok3d_all.npz`) for direct comparison against [`Panuwid/lstm3d-tcr-pmhc`](https://github.com/Panuwid/lstm3d-tcr-pmhc).

> 📊 **Visual Model Architecture, Real Decision Tree Diagrams & Zero-Leak Tuning Guide:** See [`docs/xgboost_architecture.md`](docs/xgboost_architecture.md)
> 🔬 **Real 2-Class Sample Files (Raw + Exact 673 Model-Input Features) & Live Tree Trace:** See [`examples/README.md`](examples/README.md)

---

## 1. Benchmark Summary (`Test Natural ROC-AUC`)

All Zero-Leak splits guarantee **0 shared `(TCRα, TCRβ)` pairs** across `Train / Val / Test`, and all OOF TCR-Kernel features are computed strictly **5-fold Out-of-TCR-Fold inside Train only** (Val/Test compared against Train only).

| Model | Dataset & Split | Input | **Test Natural ROC-AUC** |
| :--- | :--- | :--- | ---: |
| **🥇 `XGBoost` Tuned (`Seq+3D + OOF TCR-Kernel`)** | **Zero-Leak 80/10/10** | Seq + 3D + OOF Kernel | **0.8332** *(5-seed bag: 0.8323)* |
| **🥈 `XGBoost` Tuned (`SeqOnly + OOF TCR-Kernel`)** | **Zero-Leak 80/10/10** | **Sequence only (no `.pdb`)** | **0.8297** *(single: 0.8284)* |
| *Reference: `LSTM3D` (Panuwid GitHub)* | *Random 5-fold (with TCR leak)* | *3D Tokens* | *0.8241 ± 0.0109* |
| **`XGBoost` Tuned (`SeqOnly`, HPO only)** | **Zero-Leak 80/10/10** | Sequence only (397 feats) | **0.8120** |
| **`XGBoost` Tuned (`Seq+3D`, HPO only)** | **Zero-Leak 80/10/10** | Seq + 3D (636 feats) | **0.8120** *(5-seed bag)* |
| `LSTM3D` (Exact PyTorch Panuwid, 1.32M params) | Zero-Leak 80/10/10 | 3D Tokens (`L=128`) | **0.7530** |
| `LSTM3D` (Panuwid) | Zero-Leak 60/20/20 | 3D Tokens | **0.7488** |

---

## 2. Dataset Curation & Zero-Leakage Guarantee

Starting from `STAG_public/datasets/pan_peptide` (which contains 100% of all 8 peptide-specific datasets):

1. **Deduplicated indices & sequences:** 22,410 CSV rows → 19,282 unique indices → 18,871 unique `(MHC, Peptide, TCRα, TCRβ)` complexes.
2. **Removed 396 contradictory label conflicts:** We discovered **396 exact duplicate complexes** in `STAG_public` that appear with **both `label=0` and `label=1`** simultaneously (saved separately in `data/stag_label_conflicts.csv` for audit) → **18,475** clean unique complexes (`data/stag_clean_unique.csv`).
3. **Complete CDR3$\alpha$/CDR3$\beta$ + Two-Class Peptides:** Filtered 5 complexes missing CDR3 extraction and 25 single-class peptides → **17,822** clean complexes (**3,723 Positive / 14,099 Negative**, 319 peptides, 59 MHCs).
4. **TCR-Disjoint Group Split (Zero TCR Leakage):** Grouped strictly by `(tcra_seq, tcrb_seq)` so **no TCR ever appears in more than one split**:
   * **80/10/10 (`data/splits_80_10_10/`):** Train `14,259` (Pos 2,984 / Neg 11,275) · Val `1,783` (Pos 364 / Neg 1,419) · Test `1,780` (Pos 375 / Neg 1,405)
   * **60/20/20 (`data/splits_60_20_20/`):** Train `10,696` (Pos 2,232 / Neg 8,464) · Val `3,563` (Pos 752 / Neg 2,811) · Test `3,563` (Pos 739 / Neg 2,824)
   * *(1:1 per-peptide undersampled splits are also included in both split folders.)*

> **Note on Negative Class:** Consistent with `STAG_public`, Class `1` represents positive binders (VDJdb/McPAS/IEDB/10x-ITRAP) and Class `0` represents 10x Genomics background/decoy pairings filtered for CDR3 similarity.

---

## 3. Direct Mapping Guide for Panuwid (`STAG_public` PDBs)

If you already have `STAG_public/datasets/pan_peptide/structures/*.pdb` (or your own `tok3d`), you can map directly using our lightweight index tables:

* `data/panuwid_mapping_80_10_10.csv` (`17,822` rows)
* `data/panuwid_mapping_60_20_20.csv` (`17,822` rows)

Columns: `pan_index, all_pan_indices, split, label, peptide, cdr3a, cdr3b` — where `pan_index` corresponds directly to `datasets/pan_peptide/structures/<pan_index>.pdb`.

We also include precomputed 3D contact-residue tokens (`CA < 8 Å`, Kabsch-aligned MHC frame, 6D geometric features) in `data/tok3d/our_tok3d_all.npz` (7.8 MB) so every script runs out-of-the-box without needing the 10 GB raw `.pdb` files.

---

## 4. Quick Start & Reproduction

```bash
pip install -r requirements.txt

# 1. Verify our saved best XGBoost models (~15 seconds) -> reproduces 0.8332 / 0.8284 / 0.8120
python scripts/eval_saved_models.py

# 2. Retrain Tuned XGBoost from scratch on 80/10/10 or 60/20/20
python scripts/train_xgb_tuned.py --split 80_10_10
python scripts/train_xgb_tuned.py --split 60_20_20

# 3. Reproduce Panuwid's exact PyTorch LSTM3D on our Zero-Leak split (requires torch)
python scripts/run_lstm3d_zero_leak.py --split 80_10_10
```

---

## 5. Repository Structure

```text
├── data/
│   ├── stag_clean_unique.csv                # 18,475 clean unique complexes
│   ├── stag_label_conflicts.csv             # 396 contradictory pairs removed from STAG_public
│   ├── panuwid_mapping_80_10_10.csv         # Lightweight pan_index -> split/label mapping (80/10/10)
│   ├── panuwid_mapping_60_20_20.csv         # Lightweight pan_index -> split/label mapping (60/20/20)
│   ├── splits_80_10_10/                     # Train/Val/Test (natural & 1:1 balanced)
│   ├── splits_60_20_20/                     # Train/Val/Test (natural & 1:1 balanced)
│   └── tok3d/our_tok3d_all.npz              # 3D contact tokens for all 17,822 complexes (7.8 MB)
├── models/
│   ├── xgb_tuned_seqplus3dplustcrkernel.json # Best model (Test Natural ROC-AUC = 0.8332)
│   ├── xgb_tuned_seqonlyplustcrkernel.json   # Best Seq-Only model (0.8284 / bag 0.8297)
│   ├── xgb_tuned_seqonly.json                # Tuned SeqOnly HPO (0.8120)
│   └── xgb_tuned_seqplus3d.json              # Tuned Seq+3D HPO (0.8053 / bag 0.8120)
├── scripts/
│   ├── features.py
│   ├── eval_saved_models.py
│   ├── train_xgb_tuned.py
│   └── run_lstm3d_zero_leak.py
└── results/
    └── xgb_tuned_test_natural_preds.csv
```
