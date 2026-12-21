"""Exp 6: the ADT program (Eqs. 22-29) solved as an exact binary ILP with a MILP solver (HiGHS),
checked against exhaustive enumeration, extended to a latency/energy Pareto front, compared with
heuristic and compiler-style baselines, and stress-tested on larger SYNTHETIC design spaces.

Part A  REAL instances (calibrated on the measured data of exp3b, nothing new is invented)
        A1  MILP vs enumeration on all nine exp3b cases: same optimum? solver time, B&B nodes, LP bound.
        A2  Pareto front latency vs energy (node-minutes x 6.4 W) and vs node count, epsilon-constraint,
            for SVM-edge and KNN-edge. Energy is a PREDICTION from the calibrated latency model.
        A3  Baseline policies on the real cases (fixed library, max nodes + fastest library, compiler-style
            two-stage "pick the scheme first, tune within it", random search with a budget).
Part B  SYNTHETIC instances (seeded generator, labelled synthetic in every output): operator-level
        implementation choice y_{k,r} with an approximation-error budget (Eq. 27) and a communication term,
        i.e. the general form of Eqs. 22-29. Per deployment this is a multiple-choice knapsack problem
        (NP-hard), and the joint space grows as |J| * prod_k R_k. Compares MILP, enumeration (where it
        finishes) and heuristics on solution quality and runtime.

Requires numpy + scipy >= 1.9 (scipy.optimize.milp = HiGHS). Colab has both.
Run:  python exp6_adt_milp.py          -> exp6_results.json   (then: python exp6_tables.py -> exp6_tables.tex)
      Part A takes seconds; Part B (synthetic) takes ~12 min and ~11.5 GB RAM. Set the environment variable
      EXP6_PART_B=skip to run Part A only. EXP6_MILP_TIME_LIMIT (s, default 300) caps each Part B MILP;
      use 900 on slower machines (see README_ADT.md). Part B resumes from exp6_partB_partial.json if that file exists;
      delete it for a fresh Part B run.
"""
import json, os, sys, time, itertools, math, random
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
sys.path.insert(0, HERE)
sys.argv = sys.argv[:1]                       # Colab passes -f kernel.json
import exp3b_adt_pipeline as X3                # S1-S4 data: candidates, calibrated models, measurements

P_NODE_W = 6.4                                 # Raspberry Pi 4 under full 4-core load (W); see R1.8
REPS = 50

def tms(fn, reps=REPS):
    fn(); t0 = time.perf_counter()
    for _ in range(reps): r = fn()
    return r, (time.perf_counter() - t0) / reps * 1000

# ====================================================================== Part A: real instances
def candidate_table(w, platform, **kw):
    """All candidates of exp3b with the data the ILP needs. Rejections that are not constraints of the
    program (operator policy, dominance, no cost model) fix x_j = 0, exactly as in Eq. 25 (F = 0)."""
    res = X3.solve(w, platform, **{k: v for k, v in kw.items() if k in ("mem_budget_mb", "a_min", "exact_decisions", "rows")})
    rows = []
    for c in res["trace"]:
        lat = c.get("pred_min")
        fixed0 = c["status"] in ("pruned",) or (c["status"] == "rejected" and not c["reason"].startswith(("memory", "accuracy")))
        rows.append({"c": c, "lat": lat, "nodes": c["nodes"], "mem": c.get("mem_MB") or 0.0,
                     "acc": c.get("acc"), "fixed0": fixed0 or lat is None})
    return rows, res

def solve_milp(rows, mem_budget, a_min, l_max=None, objective="latency", e_max=None):
    """min sum_j x_j f_j  s.t. sum x_j = 1 (23), x_j <= F_j (25), sum x_j m_j <= M (26),
       sum x_j a_j >= A_min (27), [sum x_j L_j <= L_max], [sum x_j E_j <= E_max], x binary (28).
       The aggregated (paper) form of (26)-(27) is used on purpose: its LP relaxation is NOT integral
       once two side constraints are active, so HiGHS has to branch; we report the B&B nodes."""
    J = len(rows)
    L = np.array([r["lat"] if r["lat"] is not None else 1e6 for r in rows])
    n = np.array([r["nodes"] for r in rows], float)
    E = L * n * P_NODE_W * 60 / 1000          # kJ per inference (predicted)
    if objective == "latency": f = L.copy()
    elif objective == "min_nodes": f = n * 1e4 + L        # lexicographic: nodes, then latency
    elif objective == "energy": f = E.copy()
    ub = np.array([0.0 if r["fixed0"] else 1.0 for r in rows])
    A, lo, hi = [np.ones(J)], [1], [1]
    A.append(np.array([r["mem"] for r in rows])); lo.append(-np.inf); hi.append(mem_budget)
    acc = np.array([r["acc"] if r["acc"] is not None else 1.0 for r in rows])   # unverified -> flagged, not rejected (as exp3b)
    A.append(acc); lo.append(a_min); hi.append(np.inf)
    if l_max is not None: A.append(L); lo.append(-np.inf); hi.append(l_max)
    if e_max is not None: A.append(E); lo.append(-np.inf); hi.append(e_max)
    res = milp(f, constraints=LinearConstraint(np.vstack(A), lo, hi), integrality=np.ones(J),
               bounds=Bounds(np.zeros(J), ub), options={"presolve": True})
    if res.x is None: return None, res
    j = int(np.argmax(res.x)); return j, res

def enum_select(rows, mem_budget, a_min, l_max=None, objective="latency", e_max=None):
    best, bk = None, None
    for j, r in enumerate(rows):
        if r["fixed0"] or r["mem"] > mem_budget or (r["acc"] is not None and r["acc"] < a_min): continue
        E = r["lat"] * r["nodes"] * P_NODE_W * 60 / 1000
        if l_max is not None and r["lat"] > l_max: continue
        if e_max is not None and E > e_max: continue
        k = {"latency": r["lat"], "min_nodes": (r["nodes"], r["lat"]), "energy": E}[objective]
        if bk is None or k < bk: best, bk = j, k
    return best

def lp_bound(rows, mem_budget, a_min, l_max=None, objective="latency"):
    """LP relaxation value (integrality dropped) -> shows whether branching was needed."""
    J = len(rows)
    L = np.array([r["lat"] if r["lat"] is not None else 1e6 for r in rows]); n = np.array([r["nodes"] for r in rows], float)
    f = L if objective == "latency" else n * 1e4 + L
    ub = np.array([0.0 if r["fixed0"] else 1.0 for r in rows])
    A, lo, hi = [np.ones(J), np.array([r["mem"] for r in rows])], [1, -np.inf], [1, mem_budget]
    if l_max is not None: A.append(L); lo.append(-np.inf); hi.append(l_max)
    res = milp(f, constraints=LinearConstraint(np.vstack(A), lo, hi), integrality=np.zeros(J), bounds=Bounds(np.zeros(J), ub))
    return float(res.fun) if res.x is not None else None

def part_a1():
    out = {}
    for cid, w, p, kw in X3.CASES:
        rows, _ = candidate_table(w, p, **kw)
        args = dict(mem_budget=8192 if p == "Edge" else 1e12, a_min=0.90, l_max=kw.get("l_max"),
                    objective="min_nodes" if kw.get("objective") == "min_nodes" else "latency")
        (j, res), t_milp = tms(lambda: solve_milp(rows, **args))
        je, t_enum = tms(lambda: enum_select(rows, **args))
        lpb = lp_bound(rows, args["mem_budget"], args["a_min"], args["l_max"], args["objective"])
        c = rows[j]["c"] if j is not None else None
        out[cid] = {"candidates": len(rows), "free_binaries": int(sum(not r["fixed0"] for r in rows)),
                    "milp_choice": None if c is None else f'{c["scheme"]}/{c["impl"]}/{c["theta"]}/n={c["nodes"]}',
                    "milp_objective_min": None if c is None else rows[j]["lat"],
                    "same_as_enumeration": j == je,
                    "milp_status": res.message, "bb_nodes": int(getattr(res, "mip_node_count", -1) or 0),
                    "mip_gap": float(getattr(res, "mip_gap", 0.0) or 0.0),
                    "lp_relaxation_value": None if lpb is None else round(lpb, 3),
                    "milp_ms": round(t_milp, 3), "enumeration_ms": round(t_enum, 4)}
    return out

def part_a2():
    """Pareto front latency vs energy and latency vs node count (epsilon-constraint on the MILP)."""
    out = {}
    for cid, w in (("SVM_Edge", "SVM"), ("KNN_Edge", "KNN"), ("LR_Edge", "LR")):
        rows, _ = candidate_table(w, "Edge")
        front, eps = [], None
        for _it in range(500):   # minimise latency s.t. energy < previous energy (strictly): walks the whole front
            j, _ = solve_milp(rows, 8192, 0.90, objective="latency", e_max=eps)
            if j is None: break
            r = rows[j]; E = r["lat"] * r["nodes"] * P_NODE_W * 60 / 1000
            meas = r["c"].get("measured_min")
            front.append({"impl": r["c"]["impl"], "nodes": r["nodes"], "pred_latency_min": round(r["lat"], 2),
                          "pred_energy_kJ": round(E, 2), "measured_min": meas, "role": r["c"].get("measured_role")})
            eps = E * (1 - 1e-4)
        # verify by brute force: non-dominated set of the feasible candidates
        feas = [r for r in rows if not r["fixed0"]]
        pts = [(r["lat"], r["lat"] * r["nodes"] * P_NODE_W * 60 / 1000) for r in feas]
        nd = [p for p in pts if not any((q[0] <= p[0] and q[1] <= p[1]) and q != p for q in pts)]
        out[cid] = {"front": front, "front_size": len(front), "bruteforce_front_size": len(set(nd)),
                    "energy_model": f"pred_latency x nodes x {P_NODE_W} W (predicted, not measured)"}
    return out

def part_a3():
    """Baseline policies on the real cases. Quality = measured latency where measured, else predicted
    (marked). Reference = ADT/MILP optimum."""
    pol = {}
    for cid, w in (("SVM_Edge", "SVM"), ("LR_Edge", "LR"), ("KNN_Edge", "KNN")):
        rows, _ = candidate_table(w, "Edge")
        feas = [r for r in rows if not r["fixed0"]]
        val = lambda r: (r["c"]["measured_min"], "measured") if r["c"].get("measured_min") is not None else (round(r["lat"], 2), "predicted")
        opt = min(feas, key=lambda r: r["lat"])
        by = lambda impl, n: next(r for r in feas if r["c"]["impl"] == impl and r["nodes"] == n)
        fastest1 = min((r for r in feas if r["nodes"] == 1), key=lambda r: r["lat"])
        P = {"ADT (MILP = enumeration)": opt,
             "fixed library, 1 node (NuFHE)": by("NuFHE", 1),
             "fixed library, max nodes (NuFHE)": by("NuFHE", 11),
             "best library at 1 node": fastest1,
             "max nodes + library fastest at n=1 (greedy)": by(fastest1["c"]["impl"], 11),
             "manual (first submission)": by(*X3.MANUAL[(w, "Edge")])}
        # random search: expected regret over 10,000 draws with budget k evaluations (predicted latency)
        rnd = {}
        rng = random.Random(0)
        for k in (5, 10, 20):
            reg = [min(rng.sample(feas, k), key=lambda r: r["lat"])["lat"] / opt["lat"] for _ in range(10000)]
            rnd[f"random search, k={k}"] = round(sum(reg) / len(reg), 3)
        pol[cid] = {name: {"choice": f'{r["c"]["impl"]}, n={r["nodes"]}', "latency_min": val(r)[0], "source": val(r)[1],
                           "pred_ratio_to_ADT": round(r["lat"] / opt["lat"], 2)} for name, r in P.items()}
        pol[cid]["random_search_expected_pred_ratio"] = rnd
    # single-scheme tool baselines on the cloud: a within-CKKS compiler (CHET/EVA-style scope) can only
    # return the best CKKS configuration, a within-TFHE optimizer (Concrete-style scope) only the best TFHE one.
    cloud = {}
    for cid, w, kw in (("SVM_Cloud", "SVM", {}), ("KNN_Cloud", "KNN", {}), ("SVM_Cloud_exact", "SVM", {"exact_decisions": True})):
        rows, _ = candidate_table(w, "Cloud", **kw)
        feas = [r for r in rows if not r["fixed0"]]
        opt = min(feas, key=lambda r: r["lat"])
        d = {"ADT": f'{opt["c"]["scheme"]}/{opt["c"]["impl"]} {opt["lat"]:.2f} min', "source": "lookup of Table 5 measurements"}
        for sch in ("CKKS", "TFHE"):
            b = min((r for r in feas if r["c"]["scheme"] == sch), key=lambda r: r["lat"], default=None)
            d[f"{sch}-only tool"] = "infeasible (rejected by policy)" if b is None else \
                f'{b["c"]["impl"]} {b["lat"]:.2f} min, ratio {b["lat"]/opt["lat"]:.2f}'
        cloud[cid] = d
    return {"edge": pol, "cloud": cloud}

# ====================================================================== Part B: synthetic scaling
def gen_instance(seed, K, R, nmax, n_theta, n_impl=3):
    """SYNTHETIC. Deployments j = (scheme, impl, theta, n); operator k has R implementations, each with a
    per-node cost alpha + beta/n + gamma*n (communication), an approximation error eps (exact options
    eps = 0 and are costlier) and memory. Magnitudes are anchored on the calibrated OpenFHE-C++ SVM fit
    (a = 1.8 min, b = 33.4 min split over operators) but the instance is synthetic."""
    rng = np.random.default_rng(seed)
    deps = [(s, i, t, n) for s in range(2) for i in range(n_impl) for t in range(n_theta) for n in range(1, nmax + 1)]
    J = len(deps)
    a0 = rng.uniform(0.5, 3.0, (2, n_impl, n_theta)); b0 = rng.uniform(15, 60, (2, n_impl, n_theta)) * (1 + 0.15 * np.arange(n_theta))
    g0 = rng.uniform(0.002, 0.05, (2, n_impl))
    share = rng.dirichlet(np.ones(K))
    mult = rng.uniform(0.4, 2.5, (K, R)); mult[:, 0] = rng.uniform(1.5, 3.0, K)     # option 0 exact and slow
    eps = rng.uniform(0.002, 0.03, (K, R)); eps[:, 0] = 0.0
    memk = rng.uniform(20, 400, (K, R))
    C = np.zeros((J, K, R)); M = np.zeros((J, K, R))
    for j, (s, i, t, n) in enumerate(deps):
        base = a0[s, i, t] + b0[s, i, t] / n + g0[s, i] * n
        C[j] = base * share[:, None] * mult
        M[j] = memk * (1 + 0.5 * t) * (1 if s == 1 else 2.5) / (1 if s == 1 else 1)
    eps_max = float(rng.uniform(0.25, 0.6) * eps[:, 1:].min(axis=1).sum() + 0.01)
    mem_max = float(np.quantile(M.sum(axis=(1, 2)) / R, 0.6))
    return {"deps": deps, "C": C, "M": M, "eps": eps, "eps_max": eps_max, "mem_max": mem_max, "K": K, "R": R}

def milp_joint(I, time_limit=60):
    """Exact linearization of Eqs. 22-29: z_{j,k,r} = x_j * y_{k,r} (Eq. 15 is bilinear).
    Here y is folded into z with sum_r z_{j,k,r} = x_j, which is the standard tight form; error and memory
    are summed over operators (Eqs. 16, 19)."""
    J, K, R = I["C"].shape
    nz = J * K * R; nv = J + nz
    zi = lambda j, k, r: J + (j * K + k) * R + r
    c = np.zeros(nv); c[J:] = I["C"].reshape(-1)
    rows, lo, hi = [], [], []
    from scipy.sparse import lil_matrix
    A = lil_matrix((1 + J * K + 2, nv))
    A[0, :J] = 1; lo.append(1); hi.append(1); ri = 1
    for j in range(J):
        for k in range(K):
            for r in range(R): A[ri, zi(j, k, r)] = 1
            A[ri, j] = -1; lo.append(0); hi.append(0); ri += 1
    # error budget (27) and memory (26)
    for j in range(J):
        for k in range(K):
            for r in range(R):
                A[ri, zi(j, k, r)] = I["eps"][k, r]; A[ri + 1, zi(j, k, r)] = I["M"][j, k, r]
    lo += [-np.inf, -np.inf]; hi += [I["eps_max"], I["mem_max"]]
    t0 = time.perf_counter()
    res = milp(c, constraints=LinearConstraint(A.tocsr(), lo, hi), integrality=np.ones(nv),
               bounds=Bounds(0, 1), options={"time_limit": time_limit})
    t = time.perf_counter() - t0
    return (None if res.x is None else float(res.fun)), t, res

def enum_joint(I, limit_s=60):
    """Exhaustive enumeration over (j, y). Stops after limit_s and reports the fraction done."""
    J, K, R = I["C"].shape
    best = math.inf; t0 = time.perf_counter(); done = 0; total = J * R ** K
    for j in range(J):
        C, M = I["C"][j], I["M"][j]
        for y in itertools.product(range(R), repeat=K):
            done += 1
            e = sum(I["eps"][k, y[k]] for k in range(K))
            if e > I["eps_max"]: continue
            if sum(M[k, y[k]] for k in range(K)) > I["mem_max"]: continue
            v = sum(C[k, y[k]] for k in range(K))
            if v < best: best = v
        if time.perf_counter() - t0 > limit_s:
            el = time.perf_counter() - t0
            return None, el, done / total, el / done * total
    el = time.perf_counter() - t0
    return best, el, 1.0, el

def greedy_joint(I):
    """Heuristic 1 (rule-like): for every deployment, take the cheapest implementation per operator, then
    repair the error budget by switching the operator with the best error-reduction-per-cost to exact."""
    J, K, R = I["C"].shape; best = math.inf
    for j in range(J):
        y = [int(np.argmin(I["C"][j, k])) for k in range(K)]
        while sum(I["eps"][k, y[k]] for k in range(K)) > I["eps_max"]:
            cand = [(I["C"][j, k, 0] - I["C"][j, k, y[k]]) / max(I["eps"][k, y[k]], 1e-12) for k in range(K)]
            k = int(np.argmin([c if I["eps"][kk, y[kk]] > 0 else math.inf for kk, c in enumerate(cand)])); y[k] = 0
        if sum(I["M"][j, k, y[k]] for k in range(K)) > I["mem_max"]: continue
        best = min(best, sum(I["C"][j, k, y[k]] for k in range(K)))
    return best

def exact_only(I):
    """Heuristic 2 (conservative, as a TFHE-only or 'no approximation' policy): exact option everywhere."""
    J, K, R = I["C"].shape; best = math.inf
    for j in range(J):
        if I["M"][j, :, 0].sum() <= I["mem_max"]: best = min(best, I["C"][j, :, 0].sum())
    return best

def two_stage(I):
    """Heuristic 3 (compiler-style): fix the deployment first by the cheapest all-exact cost (scheme,
    implementation, theta, n chosen before operator tuning), then tune operators within it by MILP."""
    J, K, R = I["C"].shape
    feasible = [j for j in range(J) if I["M"][j, :, 0].sum() <= I["mem_max"]]
    j0 = min(feasible, key=lambda j: I["C"][j, :, 0].sum())
    sub = {**I, "C": I["C"][j0:j0 + 1], "M": I["M"][j0:j0 + 1]}
    v, _, _ = milp_joint(sub); return v

def part_b():
    grid = [(2, 3, 11, 2), (4, 3, 11, 2), (6, 3, 11, 3), (8, 3, 11, 3), (8, 4, 32, 4), (10, 4, 64, 4), (12, 4, 64, 4)]   # (12, 4, 128, 6) exceeded 15 GB RAM in the container
    pf = os.path.join(HERE, "exp6_partB_partial.json")
    out = json.load(open(pf)) if os.path.exists(pf) else []
    done = {(o["K_operators"], o["N_max"], o["seed"]) for o in out}
    for g, (K, R, nmax, nth) in enumerate(grid):
        for seed in range(3):
            if (K, nmax, seed) in done: continue
            I = gen_instance(1000 * g + seed, K, R, nmax, nth)
            J = len(I["deps"])
            v_m, t_m, res = milp_joint(I, time_limit=float(os.environ.get("EXP6_MILP_TIME_LIMIT", 300)))
            v_e, t_e, frac, t_e_full = enum_joint(I, limit_s=20)
            v_g, v_x, v_2 = greedy_joint(I), exact_only(I), two_stage(I)
            ref = v_e if v_e is not None else v_m
            if ref is None:          # neither finished: report the instance, no ratios
                ref = float("nan")
            out.append({"synthetic": True, "K_operators": K, "R_impl_per_op": R, "N_max": nmax, "n_theta": nth,
                        "deployments_J": J, "joint_space": J * R ** K, "binaries": J + J * K * R, "seed": seed,
                        "milp_s": round(t_m, 3), "milp_status": res.message, "milp_gap": float(getattr(res, "mip_gap", 0) or 0),
                        "milp_bb_nodes": int(getattr(res, "mip_node_count", 0) or 0),
                        "enum_s": round(t_e, 2), "enum_fraction_done": round(frac, 4),
                        "enum_s_full_extrapolated": None if frac == 1 else round(t_e_full, 1),
                        "milp_equals_enum": None if (v_e is None or v_m is None) else bool(abs(v_m - v_e) < 1e-6 * max(1, v_e)),
                        "ratio_greedy": round(v_g / ref, 4), "ratio_exact_only": round(v_x / ref, 4),
                        "ratio_two_stage": None if v_2 is None else round(v_2 / ref, 4)})
            print(out[-1], flush=True)
            json.dump(out, open(os.path.join(HERE, "exp6_partB_partial.json"), "w"), indent=1, default=float)
    return out

if __name__ == "__main__":
    R = {"note": "Part A uses only calibrated models of measured data (exp3b). Part B is SYNTHETIC.",
         "A1_milp_vs_enumeration": part_a1(), "A2_pareto": part_a2(), "A3_baselines": part_a3()}
    print(json.dumps(R, indent=1))
    if os.environ.get("EXP6_PART_B", "run").lower() == "skip":
        print("EXP6_PART_B=skip: Part B (synthetic scaling) not run", flush=True)
    else:
        R["B_synthetic_scaling"] = part_b()
    json.dump(R, open(os.path.join(HERE, "exp6_results.json"), "w"), indent=1, default=float)
