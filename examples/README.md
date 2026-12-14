# ตัวอย่างข้อมูลจริง 2 คลาส (Class `1` vs Class `0`) ก่อนเข้าเทรน XGBoost

โฟลเดอร์นี้เก็บ **ตัวอย่างข้อมูลจริง 2 ตัวอย่าง** จากชุดเทรน Zero-Leak 80/10/10 ([`data/splits_80_10_10/train_natural.csv`](../data/splits_80_10_10/train_natural.csv)) บนเปปไทด์เดียวกัน (**`GILGFVFTL`** — Influenza A M1 epitope) เพื่อเทียบให้เห็นแบบตัวต่อตัวว่าข้อมูลดิบถูกแปลงเป็น **673 ฟีเจอร์ตัวเลข** และถูก **328 ต้นไม้ของ XGBoost** ตัดสินใจแยก Class `1` ออกจาก Class `0` อย่างไร

---

## 1. รายการไฟล์ตัวอย่างในโฟลเดอร์นี้

### ก. ไฟล์ข้อมูลดิบก่อนทำ Feature Engineering (8 คอลัมน์)
* 🟢 **Class `1` (Positive / Binding):** [`sample_raw_class1_positive.csv`](sample_raw_class1_positive.csv)
* 🔴 **Class `0` (Negative / Non-binding):** [`sample_raw_class0_negative.csv`](sample_raw_class0_negative.csv)
* 📊 **รวมทั้ง 2 คลาสเทียบกัน:** [`sample_raw_both_classes.csv`](sample_raw_both_classes.csv)

### ข. ไฟล์ตัวเลขจริง 673 ฟีเจอร์ ก่อนส่งเข้า `XGBClassifier.fit(X, y)` โดยตรง (676 คอลัมน์)
*(คอลัมน์ 1–3 คือ metadata `peptide, pan_index, label` ส่วนคอลัมน์ 4–676 คือเวกเตอร์ฟีเจอร์ `X` ทั้ง 673 มิติที่ส่งเข้าโมเดลจริง 100%)*
* 🟢 **Class `1` (Positive):** [`sample_model_input_class1_positive_673feats.csv`](sample_model_input_class1_positive_673feats.csv)
* 🔴 **Class `0` (Negative):** [`sample_model_input_class0_negative_673feats.csv`](sample_model_input_class0_negative_673feats.csv)
* 📊 **รวมทั้ง 2 คลาสเทียบกัน:** [`sample_model_input_both_classes_673feats.csv`](sample_model_input_both_classes_673feats.csv)

---

## 2. เปรียบเทียบข้อมูลดิบของทั้ง 2 ตัวอย่าง

| ฟิลด์ | 🟢 Class `1` (Positive — Binding) | 🔴 Class `0` (Negative — Non-binding) |
| :--- | :--- | :--- |
| **`pan_index` (`.pdb`)** | `1105` | `1585` |
| **`peptide`** | `GILGFVFTL` (9 aa) | `GILGFVFTL` (9 aa) |
| **`cdr3a`** | `CAFMKGAGGTSYGKLTF` (17 aa) | `CVVSDIYNNAGNMLTF` (16 aa) |
| **`cdr3b`** | `CASSVRSSMNTEAFF` (15 aa — มี motif `RS` เฉพาะของ GILGFVFTL) | `CASSRFRDSTNEQFF` (15 aa) |
| **ความยาวสายเต็ม (`MHC / TCRα / TCRβ`)** | `180 / 122 / 115` aa | `179 / 115 / 112` aa |

---

## 3. โครงสร้าง 673 คอลัมน์ในไฟล์ `*_673feats.csv`

| ช่วงคอลัมน์ (ใน `X`) | จำนวนฟีเจอร์ | กลุ่มฟีเจอร์ | ตัวอย่างคอลัมน์และค่าจริง (`Pos` vs `Neg`) |
| :--- | :---: | :--- | :--- |
| **1 – 217** | 217 | **Seq & Physicochemical** | `len_c3a` (`17` vs `16`), `hydro_p_b` (`-2.14` vs `-4.79`), `mhc_p_vol_std` (`0.291` vs `0.291`), Atchley factors, AA% |
| **218 – 397** | 180 | **k-mer TF-IDF + SVD** *(fit บน Train เท่านั้น)* | `svd_peptide_0..23`, `svd_cdr3a_0..31`, `svd_cdr3b_0..31`, `svd_tcra_seq_0..35`, `svd_tcrb_seq_0..35`, `svd_mhc_seq_0..19` |
| **398 – 636** | 239 | **3D Contact Interface** *(CA < 8 Å จาก `our_tok3d_all.npz`)* | `3d_n_tot` (`54` vs `58`), `3d_P_cnt` (`8` vs `6`), `3d_A_cnt` (`12` vs `14`), `3d_B_cnt` (`13` vs `14`), contact chemistry |
| **637 – 673** | 37 | **OOF TCR-Kernel** *(5-fold Out-of-TCR-Fold)* | `tcrk_tcra_seq_diff_top3` (**`+0.2196`** vs **`-0.4211`**), `tcrk_comb_top3_pos` (**`+0.4854`** vs **`+0.1497`**), `tcrk_comb_kern_ratio` (**`0.577`** vs **`0.487`**) |

---

## 4. แกะรอยจริง: ทั้ง 2 ตัวอย่างเดินผ่าน Tree #0 และ 328 ต้นไม้ของ XGBoost อย่างไร?

```mermaid
flowchart TD
    START["Root N0 (Tree #0)\ntcrk_tcra_seq_diff_top3 < 0.0376"]

    subgraph POS["🟢 Class 1 (pan_index=1105 | GILGFVFTL)"]
        P1["N2: tcrk_comb_top3_pos = +0.4854\n(>= 0.2626 -> NO)"]
        P2["N6: mhc_p_vol_std = +0.2912\n(>= 0.2705 -> NO)"]
        P3["Leaf 14: w0 = +0.08306\n(Strongest Bind Leaf!)"]
        P4["Sum 328 Trees: -1.3293 + 5.1173 = +3.7880\nSigmoid -> P(bind) = 0.9779 (97.8%)"]
        P1 --> P2 --> P3 --> P4
    end

    subgraph NEG["🔴 Class 0 (pan_index=1585 | GILGFVFTL)"]
        N1["N1: tcrk_log1p_n_pos_ref = +5.7683\n(< 6.1312 -> YES)"]
        N2["N3: tcrk_tcra_seq_diff_top3 = -0.4211\n(< -0.2395 -> YES)"]
        N3["N7: svd_mhc_seq_2 = -0.0354\n(< 0.4534 -> YES)"]
        N4["Leaf 15: w0 = -0.01711\n(Strongest Non-bind Leaf!)"]
        N5["Sum 328 Trees: -1.3293 - 1.4298 = -2.7591\nSigmoid -> P(bind) = 0.0596 (6.0%)"]
        N1 --> N2 --> N3 --> N4 --> N5
    end

    START -->|"Pos = +0.2196 (>= 0.0376)"| P1
    START -->|"Neg = -0.4211 (< 0.0376)"| N1
```

* **Class `1` (`pan_index = 1105`):** แยกไปฝั่งขวาของ Tree #0 ตั้งแต่ Root (`+0.2196 ≥ 0.0376`) จนตก **`Leaf 14` (`+0.0831`)** และเมื่อรวมครบทั้ง 328 ต้นได้ `logit = +3.7880` → ความน่าจะเป็น **`97.79%`**
* **Class `0` (`pan_index = 1585`):** แยกไปฝั่งซ้ายของ Tree #0 ตั้งแต่ Root (`-0.4211 < 0.0376`) จนตก **`Leaf 15` (`-0.0171`)** และเมื่อรวมครบทั้ง 328 ต้นได้ `logit = -2.7591` → ความน่าจะเป็น **`5.96%`**

*(ดูรายละเอียดโครงสร้างภายในทั้ง 328 ต้นและการจูนได้ที่ [`docs/xgboost_architecture.md`](../docs/xgboost_architecture.md))*
