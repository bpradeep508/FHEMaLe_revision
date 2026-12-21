"""Exp 3b: the full ADT pipeline (Algorithm 4, revised Sec. 4.4) with end-to-end decision traces.

Stages, each logged in the trace:
  S1 operator extraction    model type -> operator list (template from Table 1), per-scheme realisation
  S2 candidate generation   scheme x implementation x parameter set theta x node count x platform
  S3 model calibration      latency  L(n) = a + b/n fitted on CALIBRATION node counts {1,2,3} only;
                            memory   from measured OpenFHE sizes (exp2), per node = keys + data/n;
                            accuracy from the quantized-model protocol (exp5) where it exists
  S4 constraint filtering   operator policy, security, memory, accuracy, latency (in that order)
  S5 selection              exact argmin over the feasible set (enumeration); one objective, no weights
Validation uses only measurements NOT used in S3 (held-out largest cluster, Tables 8-9).

Every number comes from paper_tables.py (manuscript Tables 5, 8, 9), exp2_results.json (container
OpenFHE 1.4.2 sizes) or exp5_results.json (WDBC protocol). Nothing is invented: a quantity that has
never been measured is reported as null and the candidate is rejected with reason "no cost model" or
flagged "accuracy unverified".

Run:  python exp3b_adt_pipeline.py        (writes exp3b_results.json, exp3b_trace_*.json, exp3b_tables.tex)
Tolerates Colab argv ('-f kernel.json').
"""
import json, os, time, itertools

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
def _load(name):
    for d in (HERE, "."):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return json.load(open(p))
    raise FileNotFoundError(name + " (put it next to this script)")

import sys; sys.path.insert(0, HERE)
from paper_tables import EDGE, T5          # measured, minutes (EDGE) / seconds (T5)
MEM = _load("exp2_results.json")             # measured sizes, MB
ACC = _load("exp5_results.json")             # WDBC protocol, 5 seeds x 5-fold CV

# ---------------------------------------------------------------- S1 operator extraction
# Operator templates per model type (Table 1). realisation[scheme] = (kind, note)
#   kind: native | approx | none.  CKKS depth = multiplicative depth of the whole circuit as set in
#   ckks-main --revised (CHANGES.md C2); None = not determined from the code.
OPS = {
 "SVM": [("dot",      {"CKKS": ("native", "ct x pt + EvalSum"),              "TFHE": ("native", "gate-level adder/multiplier")}),
         ("sign",     {"CKKS": ("approx", "composite polynomial f3"),        "TFHE": ("native", "MSB of DF")})],
 "LR":  [("dot",      {"CKKS": ("native", "ct x pt + EvalSum"),              "TFHE": ("native", "gate-level adder/multiplier")}),
         ("sigmoid",  {"CKKS": ("approx", "Chebyshev deg 13 (EvalLogistic)"), "TFHE": ("approx", "Alg. 1 power-of-two division, labels exact")}),
         ("threshold",{"CKKS": ("approx", "client-side or sign polynomial"), "TFHE": ("native", "MSB")})],
 "KNN": [("distance", {"CKKS": ("native", "sub, square, EvalSum"),           "TFHE": ("native", "gate-level")}),
         ("top-k",    {"CKKS": ("approx", "polynomial comparisons (third-party knn_ckks)"), "TFHE": ("native", "bubble sort or K-Max")}),
         ("vote",     {"CKKS": ("approx", "polynomial comparison"),          "TFHE": ("native", "adder + MSB")})],
}
CKKS_DEPTH = {"SVM": 8, "LR": 7, "KNN": None}        # --revised flags; submitted code used 50 for all
SUBMITTED_CKKS_DEPTH = 50
FEATS = 11                                            # pc11 features per query row (authors' code)
# Memory is per node for a batch of `rows` encrypted query rows (rows=1: one prediction; rows=568: the whole
# WDBC matrix, the setting of exp2 / Table B).

def extract(workload, exact_decisions):
    ops, verdict = [], {}
    for scheme in ("CKKS", "TFHE"):
        bad = []
        for op, real in OPS[workload]:
            kind, note = real[scheme]
            if kind == "none" or (exact_decisions and kind == "approx" and op in ("sign", "threshold", "top-k", "vote")):
                bad.append(f"{op}: {note}")
        verdict[scheme] = bad
    for op, real in OPS[workload]:
        ops.append({"op": op, "CKKS": "%s (%s)" % real["CKKS"], "TFHE": "%s (%s)" % real["TFHE"]})
    return ops, verdict

# ---------------------------------------------------------------- S2 candidate parameter sets
def theta_ckks(workload):
    """Parameter sets for CKKS: every measured OpenFHE setting with depth >= required, plus the submitted one.
    Larger depth at the same packing is dominated (more memory and latency, same function); kept in the
    trace and marked, so the reviewer can see the pruning."""
    req = CKKS_DEPTH[workload]
    out = []
    for r in MEM["ckks"]:
        if req is None or r["depth"] < req:
            continue
        out.append({"name": f"depth{r['depth']}-packed", "depth": r["depth"], "N": r["N"], "towers": r["towers"],
                    "security": "128-bit (OpenFHE HEStd_128_classic)",
                    "packed": True, "slots": r["slots"], "ct_MB": r["ct_fresh_MB"],
                    "keys_MB": round(r["pk_MB"] + r["relin_key_MB"] + r["rot_keys_total_MB"], 1),
                    "mem_src": "exp2 measured sizes (pk + relin + rotation keys + ciphertexts)"})
    if out:
        best = min(o["depth"] for o in out)
        for o in out:
            o["dominated"] = o["depth"] > best
    # submitted setting: depth 50, N = 2^17, 51 towers, one value per ciphertext (ckks-main as submitted)
    ct_mb = 2 * 2**17 * (SUBMITTED_CKKS_DEPTH + 1) * 8 / 2**20
    out.append({"name": "depth50-unpacked (submitted)", "depth": 50, "N": 2**17, "towers": 51,
                "security": "128-bit", "packed": False, "ct_MB": round(ct_mb, 1), "keys_MB": 0.0,
                "mem_src": f"formula 2N(L+1)8B = {ct_mb:.1f} MB per ciphertext, one value per ciphertext; keys not measured (lower bound)",
                "dominated": False})
    return out

THETA_TFHE = [{"name": "STD128/GINX", "security": "128-bit (OpenFHE STD128)", "n_lwe": MEM["tfhe"]["n"]}]

def ckks_mem(th, rows):
    if "ct_MB" not in th: return None
    import math
    n_ct = math.ceil(rows * FEATS / th["slots"]) if th["packed"] else rows * FEATS
    return round(th["keys_MB"] + n_ct * th["ct_MB"], 1)

def tfhe_mem_per_node(n, rows):
    keys = MEM["tfhe"]["bootstrap_and_switch_keys_MB_rss"]; per_value = MEM["tfhe"]["value16_KB"] / 1024
    return round(keys + rows * FEATS * per_value / n, 1)   # every node holds the evaluation keys, data is partitioned

# ---------------------------------------------------------------- S3 calibration (latency)
CALIB_N = (1, 2, 3)
def fit(points):
    xs = [1 / n for n, _ in points]; ys = [t for _, t in points]
    m = len(xs); mx = sum(xs) / m; my = sum(ys) / m
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b

LMODEL, VALID = {}, {}
for w, impls in EDGE.items():
    for impl, d in impls.items():
        cal = [(n, d[n]) for n in CALIB_N if n in d]
        if len(cal) < 3:
            continue
        a, b = fit(cal)
        held = [n for n in d if n not in CALIB_N]
        LMODEL[(w, impl)] = (a, b)
        VALID[f"{w}/{impl}"] = {
            "a_serial_min": round(a, 3), "b_parallel_min": round(b, 3),
            "calibration_points": {str(n): d[n] for n in CALIB_N},
            "calibration_cost_min": round(sum(d[n] for n in CALIB_N), 1),
            "held_out": {str(n): {"measured": d[n], "predicted": round(a + b / n, 2),
                                  "APE_pct": round(100 * abs(a + b / n - d[n]) / d[n], 1)} for n in held}}

# Accuracy (S3): TFHE = 16-bit quantized model, f=3 fractional bits (exp5); CKKS on WDBC never measured.
A_TFHE = {"SVM": ACC["SVM_f3"]["acc_q16"][0], "LR": ACC["LR_f3"]["acc_q16"][0], "KNN": None}

# ---------------------------------------------------------------- S4 + S5
EDGE_IMPLS = {"SVM": ["NuFHE", "OpenFHE-Py", "OpenFHE-C++"], "LR": ["NuFHE", "OpenFHE-Py", "OpenFHE-C++"],
              "KNN": ["NuFHE", "OpenFHE-Py", "OpenFHE-C++", "OpenFHE-C++-KMax"]}
CLOUD = {"SVM": [("CKKS", "OpenFHE", T5["SVM"]["ckks"]), ("TFHE", "OpenFHE-C++", T5["SVM"]["tfhe"])],
         "LR":  [("CKKS", "OpenFHE", T5["LR"]["ckks"]),  ("TFHE", "OpenFHE-C++", T5["LR"]["tfhe"])],
         "KNN": [("CKKS", "OpenFHE", T5["KNN15"]["ckks"]), ("TFHE", "OpenFHE-C++", T5["KNN15"]["tfhe_bubble"]),
                 ("TFHE", "OpenFHE-C++-KMax", T5["KNN15"]["tfhe_kmax"])]}
NMAX = {"Edge": 11, "Cloud": 1}

def solve(w, platform, mem_budget_mb=8192, a_min=0.90, l_max=None, exact_decisions=False, objective="latency", rows=1):
    ops, opbad = extract(w, exact_decisions)
    trace = []
    def rec(c, status, reason=None, **kw):
        c = {**c, "status": status, **kw}
        if reason: c["reason"] = reason
        trace.append(c); return c
    # S2: candidate generation
    cands = []
    if platform == "Edge":
        for th in theta_ckks(w):
            for n in range(1, NMAX[platform] + 1):
                cands.append({"scheme": "CKKS", "impl": "OpenFHE", "theta": th, "nodes": n})
        for impl, th, n in itertools.product(EDGE_IMPLS[w], THETA_TFHE, range(1, NMAX[platform] + 1)):
            cands.append({"scheme": "TFHE", "impl": impl, "theta": th, "nodes": n})
    else:
        for s, impl, t in CLOUD[w]:
            # Table 5 was measured with the submitted CKKS code (depth 50), so that is the only CKKS theta with a cost
            th = theta_ckks(w)[-1] if s == "CKKS" else THETA_TFHE[0]
            cands.append({"scheme": s, "impl": impl, "theta": th, "nodes": 1, "_cloud_s": t})
    for c in cands:
        base = {"scheme": c["scheme"], "impl": c["impl"], "theta": c["theta"]["name"], "nodes": c["nodes"], "platform": platform}
        # operator policy
        if opbad[c["scheme"]]:
            rec(base, "rejected", "operator: " + "; ".join(opbad[c["scheme"]])); continue
        if c["theta"].get("dominated"):
            rec(base, "pruned", "dominated parameter set (larger depth than needed)"); continue
        # memory
        m = ckks_mem(c["theta"], rows) if c["scheme"] == "CKKS" else tfhe_mem_per_node(c["nodes"], rows)
        if c["scheme"] == "CKKS" and m is None:
            rec(base, "rejected", "memory: CKKS circuit depth not determined from code"); continue
        if platform == "Edge" and m > mem_budget_mb:   # cloud: no memory budget (64 GB+ server)
            rec(base, "rejected", f"memory: {m:.0f} MB > {mem_budget_mb} MB per node", mem_MB=m); continue
        # accuracy
        acc = A_TFHE[w] if c["scheme"] == "TFHE" else None
        acc_flag = None
        if acc is not None and acc < a_min:
            rec(base, "rejected", f"accuracy: {acc:.3f} < {a_min}", mem_MB=m); continue
        if acc is None:
            acc_flag = "accuracy unverified (not measured on WDBC for this scheme)"
        # latency
        if platform == "Edge":
            if (w, c["impl"]) not in LMODEL or c["scheme"] == "CKKS":
                rec(base, "rejected", "latency: no calibrated cost model (never measured on the Pi)", mem_MB=m); continue
            a, b = LMODEL[(w, c["impl"])]; lat = a + b / c["nodes"]
            meas = EDGE[w][c["impl"]].get(c["nodes"])
            role = "calibration" if c["nodes"] in CALIB_N else ("validation" if meas is not None else None)
        else:
            lat = c["_cloud_s"] / 60; meas = round(lat, 2); role = "lookup (cloud: measured value used directly, not a prediction)"
        if l_max is not None and lat > l_max:
            rec(base, "rejected", f"latency: predicted {lat:.1f} > {l_max} min", mem_MB=m, pred_min=round(lat, 2)); continue
        rec(base, "feasible", None, mem_MB=m, acc=acc, acc_flag=acc_flag, pred_min=round(lat, 2),
            measured_min=meas, measured_role=role)
    feas = [c for c in trace if c["status"] == "feasible"]
    key = (lambda c: c["pred_min"]) if objective == "latency" else (lambda c: (c["nodes"], c["pred_min"]))
    best = min(feas, key=key) if feas else None
    return {"operators": ops, "operator_rejections": opbad, "trace": trace, "chosen": best}

# ---------------------------------------------------------------- baselines (all measured)
MANUAL = {("SVM", "Edge"): ("OpenFHE-C++", 11), ("LR", "Edge"): ("OpenFHE-C++", 11), ("KNN", "Edge"): ("OpenFHE-C++-KMax", 8)}
def baselines(w, platform):
    if platform == "Edge":
        d = EDGE[w]
        meas = [(impl, n, t) for impl in EDGE_IMPLS[w] for n, t in d.get(impl, {}).items()]
        best = min(meas, key=lambda x: x[2])
        mi, mn = MANUAL[(w, platform)]
        return {"fixed_library_1node_NuFHE_min": d["NuFHE"][1],
                "best_library_1node_min": min(d[i][1] for i in EDGE_IMPLS[w]),
                "manual_submitted": {"impl": mi, "nodes": mn, "measured_min": d[mi][mn]},
                "rule_based_fig1": "TFHE, distributed (implementation and n not determined)",
                "oracle_over_measured": {"impl": best[0], "nodes": best[1], "measured_min": best[2]}}
    rows = {f"{s}/{i}": round(t / 60, 2) for s, i, t in CLOUD[w]}
    return {"all_CKKS_min": rows.get("CKKS/OpenFHE"),
            "all_TFHE_min": min(v for k, v in rows.items() if k.startswith("TFHE")),
            "rule_based_fig1": "CKKS if all operators CKKS-feasible, else TFHE", "measured": rows}

def summarise(res):
    tr = res["trace"]; rej = {}
    for c in tr:
        if c["status"] in ("rejected", "pruned"):
            k = c["reason"].split(":")[0]; rej[k] = rej.get(k, 0) + 1
    return {"candidates": len(tr), "feasible": sum(c["status"] == "feasible" for c in tr), "rejected_by": rej}

def timed(fn, *a, **k):
    fn(*a, **k); t0 = time.perf_counter(); R = 200
    for _ in range(R): r = fn(*a, **k)
    return r, round((time.perf_counter() - t0) / R * 1000, 3)

CASES = [  # (id, workload, platform, kwargs)
 ("SVM_Edge", "SVM", "Edge", {}),
 ("KNN_Edge", "KNN", "Edge", {}),
 ("LR_Edge", "LR", "Edge", {}),
 ("SVM_Cloud", "SVM", "Cloud", {}),
 ("KNN_Cloud", "KNN", "Cloud", {}),
 # constraint-driven variants: fewest nodes that meet a latency target (objective changes the answer)
 ("SVM_Edge_Lmax10_minNodes", "SVM", "Edge", {"l_max": 10, "objective": "min_nodes"}),
 ("KNN_Edge_Lmax60_minNodes", "KNN", "Edge", {"l_max": 60, "objective": "min_nodes"}),
 # policy variant: decisions must be exact (no polynomial sign/compare)
 ("SVM_Cloud_exact", "SVM", "Cloud", {"exact_decisions": True}),
 # memory variant: batch inference over the whole WDBC matrix on 8 GB nodes (memory constraint becomes active)
 ("SVM_Edge_batch568", "SVM", "Edge", {"rows": 568}),
]

if __name__ == "__main__":
    out = {"latency_model_validation": VALID, "cases": {}}
    for cid, w, p, kw in CASES:
        res, ms = timed(solve, w, p, **kw)
        ch = res["chosen"]
        out["cases"][cid] = {"inputs": {"workload": w, "platform": p, "mem_budget_MB": 8192, "A_min": 0.90, "rows": 1, **kw},
                             "operators": res["operators"], **summarise(res), "chosen": ch,
                             "baselines": baselines(w, p), "solver_runtime_ms": ms}
        json.dump(res["trace"], open(os.path.join(HERE, f"exp3b_trace_{cid}.json"), "w"), indent=1)
    json.dump(out, open(os.path.join(HERE, "exp3b_results.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))

# ---------------------------------------------------------------- LaTeX for Appendix C (generated, not hand-typed)
def tex_trace(cid):
    tr = json.load(open(os.path.join(HERE, f"exp3b_trace_{cid}.json")))
    groups = {}
    for c in tr:
        groups.setdefault((c["scheme"], c["impl"], c["theta"]), []).append(c)
    esc = lambda s: str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
    L = [r"\begin{tabular}{@{}lll" + "r" * 11 + r"@{}}", r"\toprule",
         r"Scheme & Impl. & $\theta$ & \multicolumn{11}{c}{$\hat L(n)$ in min for $n=1..11$; measured in brackets; c = calibration, v = validation} \\",
         r" & & & " + " & ".join(str(n) for n in range(1, 12)) + r" \\", r"\midrule"]
    for (s, i, th), cs in groups.items():
        st = {c["status"] for c in cs}
        if st == {"feasible"} or "feasible" in st:
            cells = []
            for c in sorted(cs, key=lambda c: c["nodes"]):
                if c["status"] != "feasible": cells.append("--"); continue
                x = f'{c["pred_min"]:.1f}'
                if c.get("measured_min") is not None:
                    x += r"\,[%s]%s" % (c["measured_min"], {"calibration": "c", "validation": "v"}.get(c.get("measured_role"), ""))
                cells.append(x)
            L.append(f"{esc(s)} & {esc(i)} & {esc(th)} & " + " & ".join(cells) + r" \\")
        else:
            reasons = sorted({c["reason"] for c in cs})
            L.append(f"{esc(s)} & {esc(i)} & {esc(th)} & " + r"\multicolumn{11}{l}{" + esc("; ".join(reasons)) + r"} \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)

if __name__ == "__main__":
    with open(os.path.join(HERE, "exp3b_tables.tex"), "w") as f:
        for cid, *_ in CASES:
            f.write(f"% ---- {cid}\n" + tex_trace(cid) + "\n\n")
