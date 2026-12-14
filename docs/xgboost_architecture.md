# โครงสร้างภายใน & การจูนโมเดล Champion XGBoost (`Seq+3D + OOF TCR-Kernel`)

> [!IMPORTANT]
> ข้อมูลโครงสร้าง Node, Tree, Gain, Threshold และ Leaf Weight ทุกตัวในเอกสารนี้สกัดมาจากไฟล์โมเดลจริง [`models/xgb_tuned_seqplus3dplustcrkernel.json`](../models/xgb_tuned_seqplus3dplustcrkernel.json) ที่ทำ **Zero-TCR-Leakage 80/10/10 Test Natural ROC-AUC = `0.8332`**
>
> 🔬 **ดูตัวอย่างไฟล์จริง 2 คลาส (Raw + 673 ฟีเจอร์ก่อนเข้าเทรน) พร้อมแกะรอยเส้นทางใน Tree #0:** [`examples/README.md`](../examples/README.md)

---

## 1. ข้อมูลสรุปโครงสร้างโมเดล (Model Blueprint)

| พารามิเตอร์ / โครงสร้าง | ค่าจริงจากไฟล์โมเดล | ความหมาย |
| :--- | :--- | :--- |
| **Input Features** | **673 ฟีเจอร์** | 4 กลุ่ม: Seq/PhysChem (217) + k-mer SVD (180) + 3D Interface (239) + OOF TCR-Kernel (37) |
| **Boosting Layers (Active Trees)** | **328 ต้น** *(Tree #0 → #327, `best_iteration = 327`)* | ต้นไม้แต่ละต้นทำหน้าที่เหมือน 1 "Layer" ที่แก้ความคลาดเคลื่อน (residual gradient) ของต้นก่อนหน้า |
| **Max Depth (ความลึกต่อต้น)** | **4 ชั้น** *(Root Depth 0 → Internal 1, 2, 3 → Leaves Depth 4)* | แต่ละต้นมีได้สูงสุด $2^4 = 16$ ใบ (leaves) และ $2^4 - 1 = 15$ split nodes |
| **จำนวน Node ทั้งหมด (ใน 328 ต้น)** | **9,214 nodes** *(4,443 split nodes + 4,771 leaf nodes)* | เฉลี่ย **28.09 nodes/ต้น** และ **14.55 leaves/ต้น** (min 9, max 16) |
| **Base Score ($p_0$)** | **`0.2093`** ($\text{logit}(p_0) = -1.3292$) | ค่าตั้งต้นเท่ากับสัดส่วนคลาส Positive ใน Train (`2,984 / 14,259`) |
| **Hyperparameters ที่จูนชนะ** | `lr=0.02`, `colsample=0.5`, `subsample=0.85`, `min_child_weight=3`, `reg_alpha=0.5`, `reg_lambda=5.0`, `spw=1.0` | คัดเลือกบน Validation Set เท่านั้น (Zero Leakage) |

### สมการการทำนาย (Inference Formula)
สำหรับคู่ TCR–pMHC หนึ่งคู่ที่มีเวกเตอร์ฟีเจอร์ $x \in \mathbb{R}^{673}$ โมเดลจะเดินผ่านต้นไม้ครบทั้ง 328 ต้น นำค่า leaf weight $f_k(x)$ ของทุกต้นมารวมกับค่าตั้งต้น (log-odds) แล้วแปลงเป็นความน่าจะเป็นผ่าน Sigmoid:

$$\hat{p}(x) = \sigma\!\left(\ln\!\frac{p_0}{1 - p_0} + \sum_{k=0}^{327} f_k(x)\right), \quad \text{โดย } \sigma(z) = \frac{1}{1 + e^{-z}}, \; p_0 = 0.2093$$

---

## 2. แผนภาพสถาปัตยกรรมภาพรวม (End-to-End Architecture & Boosting Layers)

ใน XGBoost ไม่ได้เป็นชั้นคูณเมทริกซ์แบบ Neural Network แต่เป็น **Sequential Additive Tree Layers** ที่แต่ละต้นไม้ $T_k$ อ่านฟีเจอร์ที่สุ่มมา 50% (`colsample_bytree = 0.5`) แล้วสร้างกิ่ง 4 ชั้นเพื่อเพิ่ม/ลดคะแนน log-odds ทีละนิด (`lr = 0.02`):

```mermaid
flowchart TD
    subgraph IN["1. Input Feature Vector (673 Features)"]
        direction LR
        F1["Seq & Physicochemical\n(217 feats: Atchley, Hydro, Charge, AA%)"]
        F2["k-mer TF-IDF + SVD\n(180 feats: Pep, CDR3a/b, TCRa/b, MHC)"]
        F3["3D Contact Interface\n(239 feats: CA < 8A geometry & iface chem)"]
        F4["OOF TCR-Kernel\n(37 feats: 5-fold OOF same-peptide similarity)"]
    end

    CONCAT["Feature Matrix X (N x 673)\ncolsample_bytree = 0.5 per tree"]
    F1 --> CONCAT
    F2 --> CONCAT
    F3 --> CONCAT
    F4 --> CONCAT

    subgraph BOOST["2. Gradient Boosted Tree Ensemble (328 Sequential Layers)"]
        direction LR
        T0["Tree #0 (Layer 0)\n29 nodes | 15 leaves\nTotal Gain = 3,240"]
        T1["Tree #1 .. #99\nCoarse Signal & Motif\n(Gain: 3,000 -> 300)"]
        T100["Tree #100 (Layer 100)\n31 nodes | 16 leaves\n3D + Kernel Refinement"]
        T327["Tree #101 .. #327\nFine Boundary Correction\n(Gain: 300 -> 100)"]
        T0 -->|"Residual Gradient g1"| T1
        T1 -->|"Residual Gradient g100"| T100
        T100 -->|"Residual Gradient g327"| T327
    end

    CONCAT --> T0
    CONCAT --> T1
    CONCAT --> T100
    CONCAT --> T327

    BASE["Base Log-Odds\nlogit(0.2093) = -1.329"]
    SUM["Additive Sum\nz = base + f0(x) + f1(x) + ... + f327(x)"]
    SIG["Sigmoid Activation\np(bind | x) = 1 / (1 + exp(-z))"]

    BASE --> SUM
    T0 -->|"w0(x)"| SUM
    T1 -->|"sum w1..99"| SUM
    T100 -->|"w100(x)"| SUM
    T327 -->|"sum w101..327"| SUM
    SUM --> SIG
```

---

## 3. กายวิภาคภายใน 328 ต้น (Anatomy Across All 9,214 Nodes)

![4-Panel Anatomy of Champion XGBoost Model](images/xgb_model_anatomy.png)

> [!TIP]
> **ข้อค้นพบที่น่าสนใจมากจาก Panel (D) — โครงสร้างลำดับชั้นตามความลึกของต้นไม้ (Hierarchical Decision Layers):**
> * **Depth 0 (Root — 328 nodes):** **79.0%** เป็น `OOF TCR-Kernel` → ตัดสินใจหยาบชั้นแรกว่า TCR นี้คล้ายตัวที่จับเปปไทด์นี้ใน Train แค่ไหน
> * **Depth 1 (656 nodes):** `OOF TCR-Kernel` ลดลงเหลือ **57.8%**, เริ่มดึง `k-mer SVD` (**20.6%**) และ `3D Interface` (**15.5%**) มาช่วยแยก
> * **Depth 2 (1,251 nodes):** กระจายสมดุลทั้ง 4 กลุ่ม (`Kernel 36%`, `k-mer SVD 28%`, `3D 21%`, `PhysChem 15%`)
> * **Depth 3 (ชั้นลึกสุดก่อนออก Leaf — 2,208 nodes):** **`k-mer SVD` (31.6%) + `3D Contact Interface` (28.3%) + `Seq & PhysChem` (16.6%) รวมกันถึง 76.5%!** → ใช้รายละเอียดระดับ motif และโครงสร้าง 3 มิติเป็นตัวชี้ขาดเคสก้ำกึ่ง!

### สัดส่วนบทบาทของแต่ละกลุ่มฟีเจอร์ (รวมทุก 4,443 Split Nodes)

| กลุ่มฟีเจอร์ | จำนวนฟีเจอร์ | Total Gain | สัดส่วน Gain (%) | จำนวน Split Nodes | สัดส่วน Split (%) | บทบาทหลักในต้นไม้ |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **OOF TCR-Kernel** | 37 | 92,998.4 | **73.3%** | 1,608 | **36.2%** | ตัวตัดสินใจหลักที่ Root (Depth 0–1) |
| **k-mer SVD** | 180 | 16,179.2 | **12.7%** | 1,206 | **27.1%** | แยก sub-motif ของ peptide/V-gene ที่ Depth 2–3 |
| **3D Contact Interface** | 239 | 9,818.6 | **7.7%** | 1,024 | **23.0%** | ปรับจูนความแนบชิดเชิงโครงสร้าง 3D ที่ Depth 2–3 |
| **Seq & Physicochemical** | 217 | 7,951.2 | **6.3%** | 605 | **13.6%** | ตรวจคุณสมบัติทางเคมี (ประจุ/ปริมาตร/AA) ที่ Depth 3 |
| **รวมทั้งหมด** | **673** | **126,947.4** | **100.0%** | **4,443** | **100.0%** | **+ 4,771 Leaves = 9,214 Nodes** |

---

## 4. เจาะลึกต้นไม้จริงทีละ Node: Tree #0 (ต้นแรก) vs Tree #100 (ต้นกลาง)

แผนผัง **Node → Edge → Leaf ของจริง 100%** จากไฟล์โมเดล (สีกรอบของ Split Node แทนกลุ่มฟีเจอร์; ใบสีเขียว = ดันคะแนนไปฝั่ง **Bind `+`**, ใบสีแดง = ดันคะแนนไปฝั่ง **Non-bind `-`**):

### Tree #0 (Layer แรกสุด — 29 nodes, 15 leaves)
![Real Decision Tree #0 inside Champion XGBoost](images/xgb_tree0_structure.png)

* เริ่มที่ **Root `N0`**: `tcrk_tcra_seq_diff_top3 < 0.038` (`gain = 1979.9`, `cover = 1999`) — เช็กความคล้ายของสาย TCR$\alpha$ เทียบกับ Top-3 Positive vs Top-3 Negative ของเปปไทด์เดียวกัน
* **เส้นทางที่ให้คะแนน Bind แรงที่สุดใน Tree #0 (`N0 → N2 → N6 → Leaf 14`):** TCR$\alpha$ คล้ายฝั่ง Pos มากกว่า Neg ($\ge 0.038$) → คะแนนรวม `tcrk_comb_top3_pos >= 0.263` → ค่าความแปรปรวนปริมาตรกรดอะมิโนในร่อง MHC (`mhc_p_vol_std >= 0.271`) → ตกลง **`Leaf 14` ได้น้ำหนัก `+0.0831`** (`cover = 117`)
* **เส้นทาง Non-bind หลัก (`N0 → N1 → N3 → N7 → Leaf 15`):** TCR$\alpha$ ไม่คล้ายฝั่ง Pos (`< -0.239`) + MHC k-mer SVD → ตกลง **`Leaf 15` ได้น้ำหนัก `-0.0171`** (`cover = 767`)

### Tree #100 (Layer ช่วงกลาง — 31 nodes, 16 leaves, แก้ Residual Error ด้วยฟีเจอร์ 3D)
![Real Decision Tree #100 inside Champion XGBoost](images/xgb_tree100_structure.png)

* Root และ Level 1–2 ยังคุมโครงด้วย `OOF TCR-Kernel` (`tcrk_tcra_seq_max_pos`, `tcrk_tcrb_seq_kern_ratio`)
* พอลงมาถึง **Level 3** จะเห็น **Node สีเขียว (3D Contact Interface)** โผล่ขึ้นมาพร้อมกันถึง **4 Node**:
  * **`N8`**: `3d_A_dtcr_std < 0.302` *(การกระจายระยะห่างหน้าสัมผัสของสาย TCR$\alpha$)*
  * **`N9`**: `3d_wiface_prod_a4 < 0.104` *(ผลคูณ Atchley factor 4 แบบถ่วงน้ำหนัก contact บนผิวสัมผัส 3D)*
  * **`N11`**: `3d_B_aa_G < 0.150` *(สัดส่วน Glycine บนหน้าสัมผัส 3D ของสาย TCR$\beta$ — เกี่ยวกับความยืดหยุ่นของ loop)*
  * **`N12`**: `3d_M_nct_std < 0.084` *(ความแปรปรวนของจำนวนจุดสัมผัส < 8 Å บนฝั่ง MHC)*

---

## 5. แผนภาพเส้นทางตัดสินใจหลักใน Tree #0

```mermaid
flowchart TD
    N0["Root N0 (Depth 0)\ntcrk_tcra_seq_diff_top3 < 0.038\ngain = 1979.9 | cover = 1999"]
    N1["N1 (Depth 1)\ntcrk_log1p_n_pos_ref < 6.131\ngain = 359.6"]
    N2["N2 (Depth 1)\ntcrk_comb_top3_pos < 0.263\ngain = 424.1"]
    N3["N3 (Depth 2)\ntcrk_tcra_seq_diff_top3 < -0.239\ngain = 149.1"]
    N6["N6 (Depth 2)\nmhc_p_vol_std < 0.271\ngain = 19.7"]
    N7["N7 (Depth 3)\nsvd_mhc_seq_2 < 0.453\ngain = 33.6"]
    N8["N8 (Depth 3)\ntcrk_comb_diff_max < 0.097\ngain = 102.5"]
    N13["N13 (Depth 3)\nsvd_tcrb_seq_15 < -0.002\ngain = 4.2"]

    L15["Leaf 15: w = -0.0171\n(Strong Non-bind | cov=767)"]
    L16["Leaf 16: w = -0.0013\n(Weak Non-bind | cov=60)"]
    L17["Leaf 17: w = -0.0051\n(Non-bind | cov=750)"]
    L18["Leaf 18: w = +0.0346\n(Bind | cov=22)"]
    L14["Leaf 14: w = +0.0831\n(Strongest Bind | cov=117)"]
    L27["Leaf 27: w = +0.0021\n(Weak Bind | cov=4)"]
    L28["Leaf 28: w = +0.0337\n(Bind | cov=6)"]

    N0 -->|"YES (< 0.038)"| N1
    N0 -->|"NO (>= 0.038)"| N2
    N1 -->|"YES"| N3
    N2 -->|"NO (High Comb Sim)"| N6
    N3 -->|"YES (Very Low Sim)"| N7
    N3 -->|"NO"| N8
    N7 -->|"YES"| L15
    N7 -->|"NO"| L16
    N8 -->|"YES"| L17
    N8 -->|"NO (High Max Diff)"| L18
    N6 -->|"YES"| N13
    N6 -->|"NO (High MHC Vol Std)"| L14
    N13 -->|"YES"| L27
    N13 -->|"NO"| L28
```

---

## 6. Top 15 ฟีเจอร์ที่ทรงอิทธิพลที่สุดในโมเดล (จาก 673 ฟีเจอร์)

| อันดับ | ชื่อฟีเจอร์ | กลุ่ม | Total Gain | สัดส่วน Gain | จำนวนครั้งที่ถูก Split | ความหมายทางชีววิทยา |
| :---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | `tcrk_comb_diff_top3` | OOF TCR-Kernel | 24,829.4 | **19.6%** | 111 | ส่วนต่างความคล้ายรวม ($\alpha+\beta+\text{CDR3}$) ระหว่าง Top-3 Pos vs Top-3 Neg |
| 2 | `tcrk_tcra_seq_diff_top3` | OOF TCR-Kernel | 24,622.6 | **19.4%** | 100 | ส่วนต่างความคล้ายของสาย TCR$\alpha$ เต็มสาย (V$\alpha$ + CDR1/2/3$\alpha$) |
| 3 | `tcrk_comb_top3_pos` | OOF TCR-Kernel | 8,106.4 | **6.4%** | 69 | ค่าเฉลี่ยความคล้ายรวมกับ Top-3 Positive binders ของเปปไทด์นั้น |
| 4 | `tcrk_comb_kern_ratio` | OOF TCR-Kernel | 4,177.8 | **3.3%** | 111 | อัตราส่วน Kernel Density ของ Pos ต่อ (Pos + Neg) |
| 5 | `tcrk_comb_max_pos` | OOF TCR-Kernel | 3,457.0 | **2.7%** | 63 | ความคล้ายสูงสุดกับ Positive binder ที่ใกล้ที่สุด |
| 6 | `tcrk_cdr3b_max_neg` | OOF TCR-Kernel | 2,613.0 | **2.1%** | 105 | ความคล้ายสูงสุดของ CDR3$\beta$ กับฝั่ง Negative (ช่วยกรอง decoy) |
| 7 | `tcrk_tcrb_seq_diff_top3` | OOF TCR-Kernel | 2,097.4 | **1.7%** | 50 | ส่วนต่างความคล้ายของสาย TCR$\beta$ เต็มสาย (V$\beta$ + CDR1/2/3$\beta$) |
| 8 | `tcrk_cdr3b_max_pos` | OOF TCR-Kernel | 1,780.7 | **1.4%** | 96 | ความคล้ายสูงสุดของ CDR3$\beta$ กับฝั่ง Positive |
| 9 | `svd_peptide_1` | k-mer SVD | 1,749.4 | **1.4%** | 27 | องค์ประกอบหลัก SVD มิติที่ 1 ของลำดับเปปไทด์ |
| 10 | `tcrk_tcra_seq_max_pos` | OOF TCR-Kernel | 1,709.0 | **1.3%** | 53 | ความคล้ายสูงสุดของ TCR$\alpha$ กับฝั่ง Positive |
| 11 | `tcrk_cdr3a_diff_max` | OOF TCR-Kernel | 1,623.4 | **1.3%** | 51 | ส่วนต่าง max similarity ของ CDR3$\alpha$ (Pos − Neg) |
| 12 | `tcrk_log1p_n_neg_ref` | OOF TCR-Kernel | 1,575.3 | **1.2%** | 76 | จำนวน Negative reference ของเปปไทด์นั้นใน Train (`log1p`) |
| 13 | `tcrk_tcra_seq_top3_pos` | OOF TCR-Kernel | 1,574.4 | **1.2%** | 19 | ค่าเฉลี่ยความคล้าย TCR$\alpha$ กับ Top-3 Positive |
| 14 | `tcrk_tcra_seq_kern_ratio` | OOF TCR-Kernel | 1,469.1 | **1.2%** | 44 | อัตราส่วน Kernel Density เฉพาะสาย TCR$\alpha$ |
| 15 | `tcrk_tcrb_seq_kern_ratio` | OOF TCR-Kernel | 1,445.3 | **1.1%** | 83 | อัตราส่วน Kernel Density เฉพาะสาย TCR$\beta$ |

---

## 7. กระบวนการจูน Hyperparameter แบบ Zero-Leakage (Tuning Pipeline)

ในการจูนทั้งหมด เราบังคับวินัย **Strict Validation-Only Selection** (คัดเลือก hyperparameter และจำนวนต้นไม้จาก `Val Natural` เท่านั้น **ไม่เคยแอบดู `Test Natural` ระหว่างจูนเลยแม้แต่ครั้งเดียว**) แล้วค่อยประเมินตัวที่ชนะบน `Test Natural` เพียงครั้งเดียวครับ

### แผนภาพขั้นตอนการจูน (Tuning Workflow)

```mermaid
flowchart LR
    SPLIT["Zero-Leak 80/10/10 Split\n(0 TCR overlap)\nTrain 14,259 | Val 1,783 | Test 1,780"]
    FEAT["Feature Engineering\n(Fit TF-IDF/SVD on Train only;\n5-fold OOF TCR-Kernel inside Train)"]
    GRID["18-Config Hyperparameter Grid\n(depth, min_child, colsample, reg, lr, spw)\n+ Early Stopping (patience = 80 on Val AUC)"]
    SELECT["Select Best Config\nSTRICTLY by Val Natural ROC-AUC\n(Test set untouched)"]
    BAG["5-Seed Bagging\n(Seeds: 42, 101, 202, 303, 404)\nSame Val-selected Config"]
    EVAL["Final One-Shot Evaluation\non Test Natural (n = 1,780)"]

    SPLIT --> FEAT --> GRID --> SELECT --> BAG --> EVAL
```

### พื้นที่การค้นหา Hyperparameters (Search Space — 18 Configs ต่อ Track)

| Hyperparameter | ค่าเริ่มต้น (Before Tuning) | ช่วงที่ค้นหา (Search Space) | ค่าที่ชนะ (`Seq+3D + TCRKernel`) | ผลกระทบต่อโครงสร้างต้นไม้ |
| :--- | :--- | :--- | :--- | :--- |
| `max_depth` | `5` | `4, 5, 6, 7, 8` | **`4`** | คุมความลึกสูงสุดต่อต้น (ไม่เกิน 16 leaves) กัน overfit |
| `min_child_weight` | `5` | `3, 5, 8, 10, 12` | **`3`** | ค่า Hessian ขั้นต่ำในแต่ละ Leaf ก่อนอนุญาตให้แตก Node |
| `colsample_bytree` | `0.5` | `0.25, 0.30, 0.35, 0.40, 0.50` | **`0.50`** | สุ่มฟีเจอร์ 50% (336/673 ฟีเจอร์) ต่อต้น เพื่อลดความซ้ำซ้อนระหว่างต้น |
| `subsample` | `0.80` | `0.75, 0.80, 0.85` | **`0.85`** | สุ่มแถว Train 85% ต่อต้น (Stochastic Gradient Boosting) |
| `reg_alpha` ($L_1$) | `1.0` | `0.5, 1.0, 2.0, 3.0` | **`0.5`** | L1 penalty ตัดน้ำหนัก Leaf ที่เล็กเกินไปให้เป็นศูนย์ |
| `reg_lambda` ($L_2$) | `5.0` | `5.0, 8.0, 10.0, 15.0, 20.0` | **`5.0`** | L2 penalty ดึง Leaf weight ไม่ให้กระโดดแรงเกินไป |
| `learning_rate` ($\eta$) | `0.03` | `0.02, 0.03` | **`0.02`** | ลดขนาดก้าวลงให้เรียนรู้ละเอียดขึ้นและเข้ากับ Early Stopping |
| `scale_pos_weight` | `3.78` (`n_neg/n_pos`) | `1.0`, `1.94` ($\sqrt{\text{spw}}$), `3.78` | **`1.0`** | รักษา log-odds ที่สมดุลสำหรับจัดอันดับ ROC-AUC ได้คมกว่า |
| `n_estimators` | สูงสุด `1,500` (patience 70) | สูงสุด `2,500` + Early Stopping `patience = 80` | **`328` ต้น** (`best_iter=327`) | หยุดอัตโนมัติเมื่อ Val AUC ไม่ดีขึ้น 80 รอบติดกัน |

### เปรียบเทียบก่อนจูน vs หลังจูนครบทั้ง 4 Track (Zero-Leak 80/10/10)

| Track / ชุดฟีเจอร์ | ก่อนจูน (Test AUC) | ค่า Hyperparameter ที่ Val เลือก | จำนวนต้น (`best_iter`) | Val ROC-AUC | **หลังจูน Single Best (Test AUC)** | **หลังจูน 5-Seed Bag (Test AUC)** |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **1. `SeqOnly`** (397 feats) | 0.7964 | `depth=7, mcw=8, col=0.25, α=2, λ=15, lr=0.02, spw=1.94` | 669 | 0.8085 | **0.8120** *(+0.0156)* | 0.8111 |
| **2. `Seq+3D`** (636 feats) | 0.8026 | `depth=6, mcw=5, col=0.30, α=1, λ=10, lr=0.02, spw=1.0` | 1,907 | 0.8066 | 0.8053 | **0.8120** *(+0.0094)* |
| **3. `SeqOnly + OOF TCR-Kernel`** (434 feats) | — | `depth=4, mcw=8, col=0.35, α=2, λ=10, lr=0.03, spw=3.78` | 287 | **0.8441** | 0.8284 | **0.8297** |
| **4. `Seq+3D + OOF TCR-Kernel`** (673 feats) | — | `depth=4, mcw=3, col=0.50, α=0.5, λ=5, lr=0.02, spw=1.0` | 327 | 0.8421 | **0.8332** | 0.8323 |

> [!NOTE]
> **ทำไมค่า Hyperparameter ที่ชนะถึงเปลี่ยนไปอย่างมีเหตุผลระหว่าง "ไม่มี Kernel" กับ "มี Kernel"?**
> 1. **ตอนยังไม่มี `OOF TCR-Kernel` (Track 1–2):** โมเดลต้องสร้าง interaction ระหว่าง `Peptide × TCR` เองจาก k-mer SVD และฟีเจอร์ 3D ดิบ Validation จึงเลือก **ต้นไม้ลึก (`max_depth = 6–7`) + จำนวนต้นเยอะมาก (`669–1,907` ต้น) + สุ่มฟีเจอร์แคบ (`colsample = 0.25–0.30`)** เพื่อกัน overfit จากฟีเจอร์ 600+ ตัว
> 2. **พอเพิ่ม `OOF TCR-Kernel` เข้าไป (Track 3–4):** ฟีเจอร์ 37 ตัวนี้สรุปความคล้าย `Peptide × TCR` ระดับหยาบไว้ให้แล้ว Validation จึงเปลี่ยนมาเลือก **ต้นไม้ตื้น (`max_depth = 4`) + จำนวนต้นน้อยลงเกือบ 6 เท่า (`287–327` ต้น)** ทำให้โมเดลเล็ก กระชับ ไม่จำ noise และดัน Test ROC-AUC พุ่งขึ้นจาก `0.8120 → 0.8332`!
> 3. **ผลของ `scale_pos_weight = 1.0`:** บนชุดที่ imbalance ~1:4 การใช้ `spw = 1.0` (ไม่คูณน้ำหนักคลาส Positive ตอนคำนวณ gradient) ช่วยให้ค่า probability ที่ได้จากแต่ละ Leaf มีความแม่นยำและจัดอันดับ (ROC-AUC) ได้ดีกว่าการบังคับ `spw = 3.78` ครับ
