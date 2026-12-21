"""nn_infold.py -- accuracy of the 3-layer TFHE network (Appendix B "Neural Network Details", red mark
"Accuracy, plaintext and 16-bit quantized (= TFHE): 5-fold CV, seeds 0-4").

Network of SVM_LR_KNN-main/Neural Network: 11 inputs -> H hidden units (ReLU) -> 1 output -> approximate sigmoid
(Algorithm 1) -> label = sign of the output. Same protocol as the SVM/LR/KNN numbers in the paper: WDBC, standardize
and PCA(11) fitted on the training fold, 5-fold stratified CV, seeds 0-4.

The 16-bit model emulates the TFHE circuit bit for bit as far as the arithmetic goes: inputs and weights with f
fractional bits, layer-1 bias at 2f, layer-2 bias at 3f, every product and sum wrapped to 16-bit two's complement
(what the TFHE adder and multiplier do), ReLU = keep if the sign bit is 0. It reports how often a value wraps;
a wrap means the encrypted circuit computes a wrong value.

Run (seconds; Colab works):
    pip install numpy scikit-learn
    python3 nn_infold.py --hidden H                  # H = number of hidden units of your network
    python3 nn_infold.py --hidden H --f 2            # fewer fractional bits if wraps are reported
    python3 nn_infold.py --weights-dir DIR           # also check your trained integer weight files
DIR must contain the four files the C++ program reads (layer-1 weight 11 x H, layer-1 bias 1 x H, layer-2 weight
1 x H, layer-2 bias 1 x 1; names as in Neural_Network.cpp lines 257-260, or pass them in that order with --files).
"""
import json, os, sys
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def args():
    a = [x for x in sys.argv[1:] if x != "-f" and not x.endswith(".json")]  # tolerate Colab's -f kernel.json
    def get(name, default, typ=str):
        return typ(a[a.index(name) + 1]) if name in a else default
    files = a[a.index("--files") + 1:a.index("--files") + 5] if "--files" in a else None
    return get("--hidden", 0, int), get("--f", 3, int), get("--weights-dir", ""), files


def wrap(v):
    return ((np.asarray(v, dtype=np.int64) + 32768) % 65536) - 32768


def int_forward(xq, W1, b1, W2, b2):
    """16-bit integer forward pass; returns output and the number of wrapped intermediate values."""
    wraps = 0
    prod1 = xq[:, :, None] * W1[None, :, :]                 # (rows, 11, H)
    wraps += int(np.sum(wrap(prod1) != prod1))
    acc = np.zeros((xq.shape[0], W1.shape[1]), dtype=np.int64)
    for j in range(W1.shape[0]):                             # sequential adds, each wrapped
        s = acc + wrap(prod1[:, j, :]); wraps += int(np.sum(wrap(s) != s)); acc = wrap(s)
    s = acc + b1[None, :]; wraps += int(np.sum(wrap(s) != s)); h = wrap(s)
    h = np.where(h >= 0, h, 0)                               # ReLU = MSB test
    prod2 = h * W2[None, :]
    wraps += int(np.sum(wrap(prod2) != prod2))
    z = np.zeros(xq.shape[0], dtype=np.int64)
    for i in range(W2.shape[0]):
        s = z + wrap(prod2[:, i]); wraps += int(np.sum(wrap(s) != s)); z = wrap(s)
    s = z + b2; wraps += int(np.sum(wrap(s) != s)); z = wrap(s)
    return z, wraps


def find_weight_files(wdir):
    """Find layer-1/2 weight and bias files by name (any spelling with 'layer', 1/2, 'weight'/'bias')."""
    import re
    if not os.path.isdir(wdir):
        sys.exit(f"--weights-dir {wdir}: folder not found")
    txt = sorted(f for f in os.listdir(wdir) if os.path.isfile(os.path.join(wdir, f)))
    pats = [r"(layer|l)[ _-]?1\D.*(weight|w)|(weight|w).*(layer|l)[ _-]?1(\D|$)",
            r"(layer|l)[ _-]?1\D.*bias|bias.*(layer|l)[ _-]?1(\D|$)",
            r"(layer|l)[ _-]?2\D.*(weight|w)|(weight|w).*(layer|l)[ _-]?2(\D|$)",
            r"(layer|l)[ _-]?2\D.*bias|bias.*(layer|l)[ _-]?2(\D|$)"]
    found = []
    for pat, what in zip(pats, ["layer-1 weight", "layer-1 bias", "layer-2 weight", "layer-2 bias"]):
        hit = [f for f in txt if re.search(pat, f, re.I) and not (what.endswith("weight") and re.search("bias", f, re.I))]
        if len(hit) != 1:
            sys.exit(f"could not identify the {what} file in {wdir} (candidates: {hit}); files there: {txt}\n"
                     f"pass them explicitly: --files <layer1 weight> <layer1 bias> <layer2 weight> <layer2 bias>")
        found.append(hit[0])
    print("using weight files:", found, file=sys.stderr)
    return found


def quantize(m, f):
    q = lambda v, k: np.clip(np.round(v * (1 << k)), -32768, 32767).astype(np.int64)
    return (q(m.coefs_[0], f), q(m.intercepts_[0], 2 * f), q(m.coefs_[1][:, 0], f), int(q(m.intercepts_[1], 3 * f)[0]))


def main():
    H, F, wdir, files = args()
    X, y = load_breast_cancer(return_X_y=True)
    y = 1 - y  # 1 = malignant
    names = files or ["NN_Breast_Cancer_layer_1_weight.txt", "NN_Breast_cancer_layer1_bias.txt",
                      "NN_Breasr_cancer_layer_2_weight.txt", "NN_Breast_cancer_layer_2_bias.txt"]
    if wdir and not files and not all(os.path.exists(os.path.join(wdir, n)) for n in names):
        names = find_weight_files(wdir)
    if wdir and H <= 0:  # hidden size from your layer-1 weight file (11 x H)
        H = np.loadtxt(os.path.join(wdir, names[0]), dtype=np.int64, ndmin=2).shape[1]
    out = {"protocol": "WDBC 569x30, StandardScaler+PCA(11) fitted per training fold, 5-fold stratified CV, seeds 0-4",
           "f": F}
    if H > 0:
        per_seed = {"acc_plain": [], "acc_q16": [], "agreement": [], "wrapped_values_per_row": []}
        for seed in range(5):
            r = {k: [] for k in per_seed}
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
                sc = StandardScaler().fit(X[tr]); pca = PCA(11).fit(sc.transform(X[tr]))
                Ztr, Zte = pca.transform(sc.transform(X[tr])), pca.transform(sc.transform(X[te]))
                m = MLPClassifier(hidden_layer_sizes=(H,), activation="relu", max_iter=3000, random_state=seed).fit(Ztr, y[tr])
                p = m.predict(Zte)
                xq = np.clip(np.round(Zte * (1 << F)), -32768, 32767).astype(np.int64)
                z, w = int_forward(xq, *quantize(m, F))
                pq = (z >= 0).astype(int)
                r["acc_plain"].append(accuracy_score(y[te], p)); r["acc_q16"].append(accuracy_score(y[te], pq))
                r["agreement"].append(float(np.mean(p == pq))); r["wrapped_values_per_row"].append(w / len(te))
            for k in per_seed: per_seed[k].append(float(np.mean(r[k])))
        out["hidden"] = H
        out["summary"] = {k: {"mean": float(np.mean(v)), "sd_over_seeds": float(np.std(v, ddof=1))} for k, v in per_seed.items()}
        s = out["summary"]
        out["paste"] = (f"Accuracy, plaintext {100*s['acc_plain']['mean']:.1f}$\\pm${100*s['acc_plain']['sd_over_seeds']:.1f}\\% and "
                        f"16-bit quantized (= TFHE) {100*s['acc_q16']['mean']:.1f}$\\pm${100*s['acc_q16']['sd_over_seeds']:.1f}\\% "
                        f"(5-fold CV, seeds 0--4, 11--{H}--1 network, f = {F}).")
    if wdir:
        M = [np.loadtxt(os.path.join(wdir, n), dtype=np.int64, ndmin=2) for n in names]
        W1, b1, W2, b2 = M[0], M[1].ravel(), M[2].ravel(), int(M[3].ravel()[0])
        Z = PCA(11).fit_transform(StandardScaler().fit_transform(X))  # as the pc11 file: fitted on all rows
        xq = np.clip(np.round(Z * (1 << F)), -32768, 32767).astype(np.int64)
        z, w = int_forward(xq, W1, b1, W2, b2)
        acc = accuracy_score(y, (z >= 0).astype(int))
        out["your_weights"] = {"shapes": [list(m.shape) for m in M], "acc_all_569_rows": acc,
                               "acc_if_labels_inverted": 1 - acc, "wrapped_values_per_row": w / len(y),
                               "note": "weights trained outside the folds: in-sample accuracy, an upper bound"}
    if H <= 0 and not wdir:
        sys.exit("give --hidden H (and/or --weights-dir DIR); see the header")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
