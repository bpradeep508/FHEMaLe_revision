"""wdbc_pc11_infold.py -- fills the red accuracy items of the revised manuscript (R1.7, R1.3, R1.1 S3).

What it does
  * WDBC (569 x 30, UCI copy shipped with scikit-learn), standardize -> PCA(11) -> 16-bit fixed point,
    exactly the pipeline described in "Dataset and protocol", with every step FITTED ON THE TRAINING
    FOLD ONLY (the paper's pc11 file fitted PCA on all 569 rows).
  * For comparison it also runs the old leaky variant (PCA fitted on all rows).
  * Models: linear SVM, logistic regression, KNN (K = 3, Manhattan distance, majority vote with
    threshold K//2 + 1). TFHE evaluates the integer model exactly, so the integer simulation below
    gives the encrypted accuracy bit for bit (given the same quantization and the corrected code).
  * LR also reports the approximate-sigmoid score (corrected Algorithm 1, |EPO2| = 12): label
    agreement, AUC, Brier and ECE -> Table "Effect of 16-bit quantization ... (tab:apsig)".
  * 5-fold stratified CV, seeds 0-4, mean +- s.d. over seeds.

Run (any machine, a few seconds; Colab works):
    pip install numpy scikit-learn
    python3 wdbc_pc11_infold.py            > wdbc_pc11_infold.json
    python3 wdbc_pc11_infold.py --f 4      (fractional bits, default 3)
Paste: "acc_q16" of SVM / LR into S3 of Sec. 4.4 (0.936 / 0.940 now), the LR block into tab:apsig,
"knn_acc_q16" into the KNN trace text ("accuracy unverified"), and delete the red AUTHOR CHECK notes.
"""
import json, sys
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

INT16 = (-32768, 32767)
EPO2_LEN = 12


def arg(name, default):
    a = [x for x in sys.argv[1:] if x != "-f" and not x.endswith(".json")]  # tolerate Colab's -f kernel.json
    return type(default)(a[a.index(name) + 1]) if name in a else default


F = arg("--f", 3)


def quant(v, f):
    return np.clip(np.round(v * (1 << f)).astype(np.int64), *INT16)


def wrap16(v):
    return ((v - INT16[0]) % 65536) + INT16[0]


def alg1_shift(D):
    """Corrected Algorithm 1: number of right shifts = exponent of the nearest power of two (ties up),
    saturating at 2^(EPO2_LEN-1)."""
    best = min(range(EPO2_LEN), key=lambda k: (abs((1 << k) - D), -k))
    return best


def ece(p, y, bins=10):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def knn_int(Xtr, ytr, Xte, K=3):
    pred = []
    for q in Xte:
        d = np.abs(Xtr - q).sum(axis=1)  # Manhattan, as in the TFHE code
        idx = np.argsort(d, kind="stable")[:K]
        votes = ytr[idx].sum()
        pred.append(int(votes >= K // 2 + 1))
    return np.array(pred)


def one_seed(X, y, seed, leaky):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    r = {k: [] for k in ["svm_acc_plain", "svm_acc_q16", "svm_agree", "lr_acc_plain", "lr_auc_plain", "lr_acc_q16",
                         "lr_agree", "lr_auc_apsig", "lr_apsig_label_vs_sign", "lr_brier_sigmoid", "lr_brier_apsig",
                         "lr_ece_sigmoid", "lr_ece_apsig", "knn_acc_plain", "knn_acc_q16", "x_saturation"]}
    if leaky:
        Z_all = PCA(11).fit_transform(StandardScaler().fit_transform(X))
    for tr, te in skf.split(X, y):
        if leaky:
            Ztr, Zte = Z_all[tr], Z_all[te]
        else:
            sc = StandardScaler().fit(X[tr])
            pca = PCA(11).fit(sc.transform(X[tr]))
            Ztr, Zte = pca.transform(sc.transform(X[tr])), pca.transform(sc.transform(X[te]))
        ytr, yte = y[tr], y[te]
        xq_tr, xq_te = quant(Ztr, F), quant(Zte, F)
        r["x_saturation"].append(float(np.mean(np.abs(np.round(Zte * (1 << F))) > INT16[1])))
        for name, model in [("svm", LinearSVC(C=1.0, max_iter=50000)), ("lr", LogisticRegression(max_iter=5000))]:
            m = model.fit(Ztr, ytr)
            w, b = m.coef_[0], m.intercept_[0]
            df = Zte @ w + b
            pred = (df >= 0).astype(int)
            dfq = wrap16(xq_te @ quant(w, F) + quant(np.array([b]), 2 * F)[0])
            predq = (dfq >= 0).astype(int)
            r[f"{name}_acc_plain"].append(accuracy_score(yte, pred))
            r[f"{name}_acc_q16"].append(accuracy_score(yte, predq))
            r[f"{name}_agree"].append(float(np.mean(pred == predq)))
            if name == "lr":
                r["lr_auc_plain"].append(roc_auc_score(yte, df))
                k = np.array([alg1_shift(int(1 + abs(v))) for v in dfq])
                ap = dfq >> k  # arithmetic shift, as in the corrected code
                ap_real = dfq / 2.0 ** k
                r["lr_apsig_label_vs_sign"].append(float(np.mean((ap >= 0) == (dfq >= 0))))
                r["lr_auc_apsig"].append(roc_auc_score(yte, ap + 1e-9 * ap_real))
                s = 1 / (1 + np.exp(-df))
                p_ap = np.clip((np.clip(ap_real, -1, 1) + 1) / 2, 0, 1)
                r["lr_brier_sigmoid"].append(brier_score_loss(yte, s))
                r["lr_brier_apsig"].append(brier_score_loss(yte, p_ap))
                r["lr_ece_sigmoid"].append(ece(s, yte))
                r["lr_ece_apsig"].append(ece(p_ap, yte))
        r["knn_acc_plain"].append(accuracy_score(yte, knn_int(Ztr, ytr, Zte)))
        r["knn_acc_q16"].append(accuracy_score(yte, knn_int(xq_tr, ytr, xq_te)))
    return {k: float(np.mean(v)) for k, v in r.items()}


def main():
    X, y = load_breast_cancer(return_X_y=True)
    y = 1 - y  # 1 = malignant
    out = {"protocol": f"WDBC 569x30, StandardScaler -> PCA(11) -> 16-bit, f={F}, 5-fold stratified CV, seeds 0-4",
           "positive_class": "malignant"}
    for label, leaky in [("pca_inside_fold (paper protocol)", False), ("pca_on_all_rows (old pc11 file)", True)]:
        runs = [one_seed(X, y, s, leaky) for s in range(5)]
        out[label] = {k: [round(float(np.mean([r[k] for r in runs])), 4), round(float(np.std([r[k] for r in runs])), 4)]
                      for k in runs[0]}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
