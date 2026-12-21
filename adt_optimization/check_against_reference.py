"""Compares a fresh run (exp3b_results.json, exp6_results.json in this folder) with reference_results/.
Timing fields (*_ms, *_s) and solver status text are ignored; everything else must match.
Run after exp3b_adt_pipeline.py and exp6_adt_milp.py.  Exit code 0 = all match."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
REF = os.path.join(HERE, "reference_results")
SKIP = ("_ms", "_s", "milp_status", "enum_fraction_done", "enum_s_full_extrapolated", "milp_bb_nodes", "milp_gap")

def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if not k.endswith(SKIP)}
    if isinstance(x, list):
        return [strip(v) for v in x]
    if isinstance(x, float):
        return round(x, 3)
    return x

def diff(a, b, path=""):
    if type(a) != type(b):
        return [f"{path}: {a!r} != {b!r}"]
    if isinstance(a, dict):
        out = [f"{path}.{k}: missing in one run" for k in set(a) ^ set(b)]
        for k in set(a) & set(b): out += diff(a[k], b[k], f"{path}.{k}")
        return out
    if isinstance(a, list):
        if len(a) != len(b): return [f"{path}: length {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff(x, y, f"{path}[{i}]")]
    return [] if a == b else [f"{path}: reference {a!r}, new {b!r}"]

bad = 0
for name in ("exp3b_results.json", "exp6_results.json"):
    new_p, ref_p = os.path.join(HERE, name), os.path.join(REF, name)
    if not os.path.exists(new_p):
        print(f"{name}: not found, run the script first"); bad += 1; continue
    ref, new = json.load(open(ref_p)), json.load(open(new_p))
    if name == "exp6_results.json" and "B_synthetic_scaling" not in new:
        ref.pop("B_synthetic_scaling", None)
        print("exp6: Part B was skipped, comparing Part A only")
    d = diff(strip(ref), strip(new), name)
    print(f"{name}: {'MATCH' if not d else str(len(d)) + ' differences'}")
    for line in d[:30]: print("   ", line)
    bad += bool(d)
sys.exit(1 if bad else 0)
