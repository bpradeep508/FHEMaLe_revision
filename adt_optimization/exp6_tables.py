"""Generates exp6_tables.tex from exp6_results.json (do not hand-edit the numbers)."""
import json, os, statistics as st
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
R = json.load(open(os.path.join(HERE, "exp6_results.json")))
L = []
# A1
nice = {"SVM_Edge": "SVM, edge", "KNN_Edge": "KNN, edge", "LR_Edge": "LR, edge", "SVM_Cloud": "SVM, cloud",
        "KNN_Cloud": "KNN, cloud", "SVM_Edge_Lmax10_minNodes": "SVM, edge, $L_{\\max}{=}10$, \\textsc{MinNodes}",
        "KNN_Edge_Lmax60_minNodes": "KNN, edge, $L_{\\max}{=}60$, \\textsc{MinNodes}",
        "SVM_Cloud_exact": "SVM, cloud, exact decisions", "SVM_Edge_batch568": "SVM, edge, 568 rows"}
L += ["% ---- A1", r"\begin{tabular}{@{}lrrlrrrr@{}}", r"\toprule",
      r"Case & Binaries & Free & MILP optimum & LP relax. & B\&B nodes & MILP (ms) & $=$ enum. \\", r"\midrule"]
for k, v in R["A1_milp_vs_enumeration"].items():
    ch = v["milp_choice"].split("/"); lab = f'{ch[0]}, {ch[1]}, {ch[-1].replace("n=", "$n{=}$")}'
    lp = v["lp_relaxation_value"]; obj = v["milp_objective_min"]
    lpc = "integral" if lp is not None and abs(lp - obj) < 1e-6 else "fractional"
    L.append(f'{nice[k]} & {v["candidates"]} & {v["free_binaries"]} & {lab} ({obj:.2f} min) & {lpc} & {v["bb_nodes"]} & {v["milp_ms"]:.1f} & {"yes" if v["same_as_enumeration"] else "NO"} \\\\')
L += [r"\bottomrule", r"\end{tabular}", ""]
# A2
L += ["% ---- A2", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
      r"Workload & $n$ & $\hat L$ (min) & $\hat E$ (kJ) & Measured $L$ (min) & Energy from measured $L$ (kJ) \\", r"\midrule"]
for k, lab in (("SVM_Edge", "SVM"), ("KNN_Edge", "KNN"), ("LR_Edge", "LR")):
    fr = R["A2_pareto"][k]["front"]
    for i, f in enumerate(fr):
        m = f["measured_min"]; e = "" if m is None else f'{m * f["nodes"] * 6.4 * 60 / 1000:.2f}'
        tag = "" if m is None else ({"calibration": " c", "validation": " v"}.get(f["role"], ""))
        L.append(f'{lab if i == 0 else ""} & {f["nodes"]} & {f["pred_latency_min"]:.2f} & {f["pred_energy_kJ"]:.2f} & {"--" if m is None else str(m) + tag} & {e or "--"} \\\\')
    if k != "LR_Edge": L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", ""]
# A3
L += ["% ---- A3", r"\begin{tabular}{@{}llll@{}}", r"\toprule",
      r"Policy & SVM, edge & LR, edge & KNN, edge \\", r"\midrule"]
E = R["A3_baselines"]["edge"]
names = [n for n in E["SVM_Edge"] if n != "random_search_expected_pred_ratio"]
for n in names:
    cells = []
    for c in ("SVM_Edge", "LR_Edge", "KNN_Edge"):
        v = E[c][n]; mark = "" if v["source"] == "measured" else "$^{p}$"
        cells.append(f'{v["choice"].replace("n=", "$n{=}$")}: {v["latency_min"]}{mark}')
    L.append(f'{n.replace("n=1", "$n{=}1$")} & ' + " & ".join(cells) + r' \\')
for kk in ("random search, k=5", "random search, k=10", "random search, k=20"):
    L.append(f'{kk.replace("k=", "$k{=}$")}, expected $\\hat L$ ratio to optimum & ' + " & ".join(f'{E[c]["random_search_expected_pred_ratio"][kk]:.2f}$\\times$' for c in ("SVM_Edge", "LR_Edge", "KNN_Edge")) + r' \\')
L += [r"\bottomrule", r"\end{tabular}", ""]
# B
g = defaultdict(list)
for o in R.get("B_synthetic_scaling", []):   # absent when exp6 ran with EXP6_PART_B=skip
    g[(o["K_operators"], o["R_impl_per_op"], o["N_max"], o["n_theta"])].append(o)
L += [] if not g else ["% ---- B (SYNTHETIC)", r"\begin{tabular}{@{}rrrrrrrrrr@{}}", r"\toprule",
      r"$K$ & $R$ & $N_{\max}$ & Joint space & Binaries & MILP (s) & Enumeration (s) & Greedy & Exact-only & Two-stage \\", r"\midrule"]
fmt = lambda x: "$<$0.01" if x < 0.01 else (f"{x:.2g}" if x < 10 else f"{x:,.0f}")
for (K, Rr, nm, nt), v in g.items():
    ms = [o["milp_s"] for o in v]
    full = all(o["enum_fraction_done"] == 1 for o in v)
    en = [o["enum_s"] if o["enum_fraction_done"] == 1 else o["enum_s_full_extrapolated"] for o in v]
    rng = lambda xs: fmt(max(xs)) if fmt(min(xs)) == fmt(max(xs)) else f"{fmt(min(xs))}--{fmt(max(xs))}"
    rat = lambda key: f'{st.mean(o[key] for o in v):.2f} / {max(o[key] for o in v):.2f}'
    js = v[0]["joint_space"]; jss = f"{js:.1e}".replace("e+0", "e").replace("e+", "e")
    L.append(f'{K} & {Rr} & {nm} & {jss} & {v[0]["binaries"]:,} & {rng(ms)} & {rng(en)}{"" if full else "$^{x}$"} & {rat("ratio_greedy")} & {rat("ratio_exact_only")} & {rat("ratio_two_stage")} \\\\')
if g: L += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(HERE, "exp6_tables.tex"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
