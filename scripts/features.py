#!/usr/bin/env python3
"""
Standalone feature engineering module for Zero-TCR-Leakage TCR-pMHC binding prediction:
  1. Sequence + Physicochemical + Biophysical interaction features (217 feats)
  2. Train-only Char k-mer TF-IDF + TruncatedSVD features (180 feats) -> 397 SeqOnly feats
  3. 3D Contact-Residue Interface features from Kabsch-aligned CA < 8A tokens (239 feats) -> 636 Seq+3D feats
  4. Strictly 5-fold Out-of-TCR-Fold TCR-Kernel similarity features (37 feats, ZERO TCR leakage!)
"""
import time
from collections import defaultdict
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import GroupKFold

SEED = 42
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_IDX = {a: i for i, a in enumerate(AA_LIST)}
DN_STR = "CDSQKIPTFNGHLRWAVEYM"

MHC_GROOVE_POS = [
    6, 8, 23, 44, 58, 61, 62, 65, 66, 68, 69, 72, 73, 75, 76, 79, 80,
    83, 94, 96, 98, 113, 115, 117, 142, 146, 149, 151, 155, 157, 158, 162, 166, 170,
]

# [hydropathy, charge, polarity, volume/100, aromatic, Atchley1..5]
PHYS = {
    "A": [ 1.8,  0.0, 0.0, 0.67, 0.0, -0.591, -1.302, -0.733,  1.570, -0.146],
    "C": [ 2.5,  0.0, 0.0, 0.86, 0.0, -1.343,  0.465, -0.862, -1.020, -0.255],
    "D": [-3.5, -1.0, 1.0, 0.91, 0.0,  1.050,  0.302, -3.656, -0.259, -3.242],
    "E": [-3.5, -1.0, 1.0, 1.09, 0.0,  1.357, -1.453,  1.477,  0.113, -0.837],
    "F": [ 2.8,  0.0, 0.0, 1.35, 1.0, -1.006, -0.590,  1.891, -0.397,  0.412],
    "G": [-0.4,  0.0, 0.0, 0.48, 0.0, -0.384,  1.652,  1.330,  1.045,  2.064],
    "H": [-3.2,  0.5, 1.0, 1.18, 1.0,  0.336, -0.417, -1.673, -1.474, -0.078],
    "I": [ 4.5,  0.0, 0.0, 1.24, 0.0, -1.239, -0.547,  2.131,  0.393,  0.816],
    "K": [-3.9,  1.0, 1.0, 1.35, 0.0,  1.831, -0.561,  0.533, -0.277,  1.648],
    "L": [ 3.8,  0.0, 0.0, 1.24, 0.0, -1.019, -0.987, -1.505,  1.266, -0.912],
    "M": [ 1.9,  0.0, 0.0, 1.24, 0.0, -0.663, -1.524,  2.219, -1.005,  1.212],
    "N": [-3.5,  0.0, 1.0, 0.96, 0.0,  0.945,  0.828,  1.299, -0.169,  0.933],
    "P": [-1.6,  0.0, 0.0, 0.90, 0.0,  0.189,  2.081, -1.628,  0.421, -1.392],
    "Q": [-3.5,  0.0, 1.0, 1.14, 0.0,  0.931, -0.179, -3.005, -0.503, -1.853],
    "R": [-4.5,  1.0, 1.0, 1.48, 0.0,  1.538, -0.055,  1.502,  0.440,  2.897],
    "S": [-0.8,  0.0, 1.0, 0.73, 0.0, -0.228,  1.399, -4.760,  0.670, -2.647],
    "T": [-0.7,  0.0, 1.0, 0.93, 0.0, -0.032,  0.326,  2.213,  0.908,  1.313],
    "V": [ 4.2,  0.0, 0.0, 1.05, 0.0, -1.337, -0.279, -0.544,  1.242, -1.262],
    "W": [-0.9,  0.0, 0.0, 1.63, 1.0, -0.595,  0.009,  0.672, -2.128, -0.184],
    "Y": [-1.3,  0.0, 1.0, 1.41, 1.0,  0.260,  0.830,  3.097, -0.838,  1.512],
}
PHYS_DN = np.array([PHYS[a] for a in DN_STR], dtype=np.float32)


def _seq_phys_stats(seq):
    arr = np.array([PHYS[c] for c in seq if c in PHYS], dtype=np.float32)
    if len(arr) == 0:
        return np.zeros(20, dtype=np.float32)
    return np.concatenate([arr.mean(axis=0), arr.std(axis=0)])


def _seq_aa_comp(seq):
    v = np.zeros(20, dtype=np.float32)
    n = 0
    for c in seq:
        idx = AA_IDX.get(c)
        if idx is not None:
            v[idx] += 1.0
            n += 1
    if n > 0:
        v /= n
    return v


def _extract_mhc_pseudo(seq):
    return "".join(seq[p] if p < len(seq) else "X" for p in MHC_GROOVE_POS)


def build_seq_dense_features(df):
    feats = []
    for r in df.itertuples(index=False):
        pep, c3a, c3b = str(r.peptide), str(r.cdr3a), str(r.cdr3b)
        mhc_p = _extract_mhc_pseudo(str(r.mhc_seq))
        c3a_mid = c3a[3:-3] if len(c3a) > 6 else c3a
        c3b_mid = c3b[3:-3] if len(c3b) > 6 else c3b

        p_st, a_st, b_st = _seq_phys_stats(pep), _seq_phys_stats(c3a), _seq_phys_stats(c3b)
        am_st, bm_st, m_st = _seq_phys_stats(c3a_mid), _seq_phys_stats(c3b_mid), _seq_phys_stats(mhc_p)

        inter = np.array([
            len(pep), len(c3a), len(c3b), len(c3a) + len(c3b), len(c3a) - len(c3b),
            p_st[0] * am_st[0], p_st[0] * bm_st[0],
            p_st[1] * am_st[1], p_st[1] * bm_st[1],
            abs(p_st[1] + am_st[1]), abs(p_st[1] + bm_st[1]),
            p_st[3] * am_st[3], p_st[3] * bm_st[3],
            np.dot(p_st[5:10], am_st[5:10]),
            np.dot(p_st[5:10], bm_st[5:10]),
            np.dot(m_st[5:10], am_st[5:10]),
            np.dot(m_st[5:10], bm_st[5:10]),
        ], dtype=np.float32)

        feats.append(np.concatenate([
            inter, p_st, a_st, b_st, am_st, bm_st, m_st,
            _seq_aa_comp(pep), _seq_aa_comp(c3a), _seq_aa_comp(c3b), _seq_aa_comp(mhc_p),
        ]))
    return np.vstack(feats)


def fit_transform_kmer_svd(train_df, other_dfs, seed=SEED):
    specs = [
        ("peptide", (2, 4), 24),
        ("cdr3a", (2, 4), 32),
        ("cdr3b", (2, 4), 32),
        ("tcra_seq", (3, 4), 36),
        ("tcrb_seq", (3, 4), 36),
        ("mhc_seq", (4, 5), 20),
    ]
    tr_parts = []
    oth_parts = [[] for _ in other_dfs]
    for col, ng, n_comp in specs:
        vec = TfidfVectorizer(analyzer="char", ngram_range=ng, max_features=4000, sublinear_tf=True)
        Xtr_sp = vec.fit_transform(train_df[col].astype(str))
        k = min(n_comp, Xtr_sp.shape[1] - 1)
        svd = TruncatedSVD(n_components=k, random_state=seed)
        tr_parts.append(svd.fit_transform(Xtr_sp).astype(np.float32))
        for j, d in enumerate(other_dfs):
            oth_parts[j].append(svd.transform(vec.transform(d[col].astype(str))).astype(np.float32))
    return np.hstack(tr_parts), [np.hstack(p) for p in oth_parts]


def build_3d_interface_features(df, npz_path):
    z = np.load(npz_path, allow_pickle=True)
    id_to_pos = {str(k): i for i, k in enumerate(z["pdb_ids"])}
    AA, CH, FT, MK = z["aa"], z["ch"], z["ft"], z["mask"]

    pids = [str(x).split(";")[0].strip() for x in df["pan_indices"].tolist()]
    idxs = np.array([id_to_pos[p] for p in pids], dtype=np.int64)
    aa, ch, ft, mk = AA[idxs], CH[idxs], FT[idxs].astype(np.float32), MK[idxs]

    out = []
    for i in range(len(idxs)):
        m = mk[i]
        a_i, c_i, f_i = aa[i][m], ch[i][m], ft[i][m]
        n_tot = len(a_i)
        parts = [np.array([n_tot, f_i[:, 5].sum() if n_tot else 0.0], dtype=np.float32)]
        ch_counts = []
        for cid in range(4):
            cm = c_i == cid
            cnt = int(cm.sum())
            ch_counts.append(cnt)
            if cnt > 0:
                fc = f_i[cm]
                parts.append(np.concatenate([
                    [cnt, cnt / max(n_tot, 1)],
                    fc.mean(axis=0), fc.std(axis=0), fc.min(axis=0), fc.max(axis=0),
                ]))
            else:
                parts.append(np.zeros(26, dtype=np.float32))

        n_p, n_m, n_a, n_b = ch_counts
        parts.append(np.array([
            n_p / max(n_p + n_m, 1),
            n_a / max(n_a + n_b, 1),
            (n_p + n_m) / max(n_a + n_b, 1),
        ], dtype=np.float32))

        pmhc_m, tcr_m = c_i <= 1, c_i >= 2
        if pmhc_m.any() and tcr_m.any():
            p_ph, t_ph = PHYS_DN[a_i[pmhc_m]], PHYS_DN[a_i[tcr_m]]
            p_mean, t_mean = p_ph.mean(axis=0), t_ph.mean(axis=0)
            iface_inter = np.concatenate([p_mean, t_mean, p_mean * t_mean, np.abs(p_mean - t_mean)])
            w_p, w_t = f_i[pmhc_m, 5:6], f_i[tcr_m, 5:6]
            p_wmean = (p_ph * w_p).sum(axis=0) / max(w_p.sum(), 1e-6)
            t_wmean = (t_ph * w_t).sum(axis=0) / max(w_t.sum(), 1e-6)
            iface_winter = np.concatenate([p_wmean, t_wmean, p_wmean * t_wmean])
        else:
            iface_inter = np.zeros(40, dtype=np.float32)
            iface_winter = np.zeros(30, dtype=np.float32)

        aa_parts = []
        for cid in [0, 2, 3]:
            cm = c_i == cid
            cnts = np.bincount(a_i[cm], minlength=20).astype(np.float32)
            if cm.any():
                cnts /= cm.sum()
            aa_parts.append(cnts)

        out.append(np.concatenate(parts + [iface_inter, iface_winter] + aa_parts))
    return np.vstack(out)


def compute_oof_tcr_kernel_features(tr_df, va_df, te_df):
    """Strictly 5-fold Out-of-TCR-Fold kernel similarity on Train; Val/Test vs Train only."""
    t0 = time.time()
    M_tr, M_va, M_te = {}, {}, {}
    for col, ng in [("cdr3a", (2, 4)), ("cdr3b", (2, 4)), ("tcra_seq", (3, 4)), ("tcrb_seq", (3, 4))]:
        v = TfidfVectorizer(analyzer="char", ngram_range=ng, sublinear_tf=True, norm="l2")
        M_tr[col] = v.fit_transform(tr_df[col].astype(str))
        M_va[col] = v.transform(va_df[col].astype(str))
        M_te[col] = v.transform(te_df[col].astype(str))

    cols = ["cdr3a", "cdr3b", "tcra_seq", "tcrb_seq"]
    weights = {"cdr3a": 0.30, "cdr3b": 0.40, "tcra_seq": 0.15, "tcrb_seq": 0.15}

    def calc_block(q_df, M_q, q_indices, ref_df, M_ref, ref_indices):
        out = np.zeros((len(q_indices), 37), dtype=np.float32)
        ref_pep_pos, ref_pep_neg = defaultdict(list), defaultdict(list)
        ref_peps, ref_ys = ref_df["peptide"].values, ref_df["label"].values
        for ri in ref_indices:
            (ref_pep_pos if ref_ys[ri] == 1 else ref_pep_neg)[ref_peps[ri]].append(ri)

        q_peps = q_df["peptide"].values
        q_by_pep = defaultdict(list)
        for loc_i, qi in enumerate(q_indices):
            q_by_pep[q_peps[qi]].append((loc_i, qi))

        for pep, q_items in q_by_pep.items():
            loc_idxs = [x[0] for x in q_items]
            glob_q = [x[1] for x in q_items]
            p_refs, n_refs = ref_pep_pos.get(pep, []), ref_pep_neg.get(pep, [])
            out[loc_idxs, 35] = np.log1p(len(p_refs))
            out[loc_idxs, 36] = np.log1p(len(n_refs))

            comb_pos = comb_neg = None
            sims_pos, sims_neg = {}, {}
            for col in cols:
                if p_refs:
                    sp = (M_q[col][glob_q] @ M_ref[col][p_refs].T).toarray().astype(np.float32)
                    sims_pos[col] = sp
                    comb_pos = sp * weights[col] if comb_pos is None else comb_pos + sp * weights[col]
                else:
                    sims_pos[col] = None
                if n_refs:
                    sn = (M_q[col][glob_q] @ M_ref[col][n_refs].T).toarray().astype(np.float32)
                    sims_neg[col] = sn
                    comb_neg = sn * weights[col] if comb_neg is None else comb_neg + sn * weights[col]
                else:
                    sims_neg[col] = None
            sims_pos["comb"], sims_neg["comb"] = comb_pos, comb_neg

            def summarize(S):
                if S is None or S.shape[1] == 0:
                    z = np.zeros(len(glob_q), dtype=np.float32)
                    return z, z, z
                mx = S.max(axis=1)
                k3 = min(3, S.shape[1])
                top3 = np.partition(S, -k3, axis=1)[:, -k3:].mean(axis=1)
                kern = np.exp(6.0 * (S - 1.0)).mean(axis=1)
                return mx, top3, kern

            for ci, ch in enumerate(cols + ["comb"]):
                mx_p, t3_p, k_p = summarize(sims_pos[ch])
                mx_n, t3_n, k_n = summarize(sims_neg[ch])
                b = ci * 7
                out[loc_idxs, b : b + 7] = np.column_stack([
                    mx_p, t3_p, mx_n, t3_n, mx_p - mx_n, t3_p - t3_n, k_p / (k_p + k_n + 1e-6)
                ])
        return out

    tcr_groups = (tr_df["tcra_seq"].astype(str) + "|" + tr_df["tcrb_seq"].astype(str)).values
    gkf = GroupKFold(n_splits=5)
    K_tr = np.zeros((len(tr_df), 37), dtype=np.float32)
    for ref_idx, q_idx in gkf.split(tr_df, tr_df["label"].values, groups=tcr_groups):
        assert len(set(tcr_groups[ref_idx]) & set(tcr_groups[q_idx])) == 0
        K_tr[q_idx] = calc_block(tr_df, M_tr, q_idx, tr_df, M_tr, ref_idx)

    all_tr_idx = np.arange(len(tr_df))
    K_va = calc_block(va_df, M_va, np.arange(len(va_df)), tr_df, M_tr, all_tr_idx)
    K_te = calc_block(te_df, M_te, np.arange(len(te_df)), tr_df, M_tr, all_tr_idx)
    print(f"Computed strictly OOF TCR-kernel features (37 feats) in {time.time() - t0:.1f}s")
    return K_tr, K_va, K_te
