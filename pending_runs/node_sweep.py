"""node_sweep.py -- full node sweep on the Raspberry Pi cluster (R1.6) and re-validation of the ADT
latency model (R1.1). Fills the red rows "4--7", "9--11" and "4--10" of the edge tables, the red
"n=11" / "n=5" cells of the ADT decision table, and the KNN 8-vs-11-node paragraph.

1) RUN  (on Node 1, once per node count; rebuild the node programs for that n first, see the main
   package README section 3: `int nodes = ...` and the number of messages Node 1 waits for):

   python3 node_sweep.py run --workload knn_kmax --n 9 --reps 3 -- ./knn_node1_kmax
   python3 node_sweep.py run --workload svm_cpp  --n 5 --reps 3 -- ./svm_node1

   Workers must already be running (./knn_node2_kmax ... on Nodes 2..n). The command after `--` is
   Node 1's program; its "Elapsed time:" line is parsed (seconds), otherwise wall-clock is used.
   Protocol of the paper: runs < 1 h -> --warmup 2 --reps 10; longer -> --warmup 0 --reps 3.
   Every run is appended to sweep_results.csv (workload, n, rep, seconds, timestamp).

2) REPORT (anywhere, standard library only):

   python3 node_sweep.py report

   prints, per workload: median and IQR per n (minutes), the LaTeX rows for the edge tables, and the
   latency model refitted on the calibration sizes only -- L(n)=a+b/n on n = 1,2,3 and L(n)=a+b/n+c*n on n = 1..4 --
   with the absolute percentage error at every other measured n (validation). If a+b/n+cn is clearly
   better for KNN, the merge on Node 1 is a real communication term: report it in Sec. "ADT Decision
   Traces" as the red note asks.

Existing measurements (minutes, from the paper) are pre-loaded so the report works before new runs.
"""
import csv, datetime, os, re, statistics, subprocess, sys, time

CSV = os.environ.get("SWEEP_CSV", "sweep_results.csv")
PAPER = {  # workload -> {n: minutes} measured in the first submission (Tables KNN edge / SVM-LR edge)
    "knn_kmax": {1: 139.8, 2: 79.8, 3: 47.0, 8: 24.06},
    "knn_cpp": {1: 208.2, 2: 118.8, 3: 70.2, 8: 37.06},
    "svm_cpp": {1: 35.1, 2: 19.01, 3: 12.55, 11: 4.15},
    "lr_cpp": {1: 47.41, 2: 26.8, 3: 19.55, 11: 7.82},
}


def run(argv):
    a = {"--warmup": "0", "--reps": "3"}
    i = 0
    while i < len(argv) and argv[i] != "--":
        a[argv[i]] = argv[i + 1]; i += 2
    cmd = argv[i + 1:]
    if not cmd or "--workload" not in a or "--n" not in a:
        sys.exit("usage: node_sweep.py run --workload NAME --n N [--warmup W] [--reps R] -- <node1 command>")
    for r in range(-int(a["--warmup"]), int(a["--reps"])):
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        wall = time.time() - t0
        m = re.findall(r"Elapsed time:\s*([0-9.]+)\s*(ms|s|sec|seconds|min)?", p.stdout + p.stderr)
        sec = wall
        if m:
            v, u = float(m[-1][0]), (m[-1][1] or "s")
            sec = v / 1000 if u == "ms" else v * 60 if u == "min" else v
        tag = "warmup" if r < 0 else str(r)
        print(f"{a['--workload']} n={a['--n']} rep={tag}: {sec:.1f} s (wall {wall:.1f} s, exit {p.returncode})")
        if p.returncode != 0:
            print(p.stdout[-2000:], p.stderr[-2000:]); sys.exit("program failed; nothing recorded for this run")
        if r >= 0:
            new = not os.path.exists(CSV)
            with open(CSV, "a", newline="") as f:
                w = csv.writer(f)
                if new: w.writerow(["workload", "n", "rep", "seconds", "timestamp"])
                w.writerow([a["--workload"], a["--n"], r, f"{sec:.3f}", datetime.datetime.now().isoformat()])


def fit(points, comm):
    # least squares for L = a + b/n (+ c n), solved with normal equations (no numpy needed)
    rows = [[1.0, 1.0 / n] + ([float(n)] if comm else []) for n, _ in points]
    ys = [y for _, y in points]
    k = len(rows[0])
    A = [[sum(r[i] * r[j] for r in rows) for j in range(k)] for i in range(k)]
    B = [sum(r[i] * y for r, y in zip(rows, ys)) for i in range(k)]
    for i in range(k):  # Gauss-Jordan
        piv = A[i][i]
        A[i] = [v / piv for v in A[i]]; B[i] /= piv
        for j in range(k):
            if j != i:
                f = A[j][i]; A[j] = [vj - f * vi for vj, vi in zip(A[j], A[i])]; B[j] -= f * B[i]
    return B


def report():
    data = {w: {n: [v] for n, v in d.items()} for w, d in PAPER.items()}
    new = {}
    if os.path.exists(CSV):
        for row in csv.DictReader(open(CSV)):
            new.setdefault(row["workload"], {}).setdefault(int(row["n"]), []).append(float(row["seconds"]) / 60)
    for w, d in new.items():
        data.setdefault(w, {}).update(d)  # new runs replace the paper value at that n
    for w, d in sorted(data.items()):
        print(f"\n== {w}")
        med = {}
        for n in sorted(d):
            v = sorted(d[n]); med[n] = statistics.median(v)
            iqr = (v[(3 * len(v)) // 4] - v[len(v) // 4]) if len(v) >= 4 else 0.0
            src = "new" if w in new and n in new[w] else "paper"
            print(f"  n={n:2d}: median {med[n]:8.2f} min  IQR {iqr:6.2f}  runs {len(v)}  ({src})")
        cal = [(n, med[n]) for n in (1, 2, 3) if n in med]
        if len(cal) < 3:
            print("  need n = 1, 2, 3 to calibrate"); continue
        for comm in (False, True):
            pts = cal if not comm else [(n, med[n]) for n in (1, 2, 3, 4) if n in med]
            if comm and len(pts) < 4:
                print("  model a+b/n+cn: needs n = 4 as a fourth calibration size (3 points fit it exactly)"); continue
            c = fit(pts, comm)
            calset = {n for n, _ in pts}
            name = "a+b/n+cn" if comm else "a+b/n"
            print(f"  model {name}: " + ", ".join(f"{p}={x:.3f}" for p, x in zip("abc", c)))
            for n in sorted(med):
                if n in calset: continue
                pred = c[0] + c[1] / n + (c[2] * n if comm else 0)
                print(f"     n={n:2d}: predicted {pred:7.2f}  measured {med[n]:7.2f}  APE {100*abs(pred-med[n])/med[n]:5.1f}%")
        best = min(med, key=med.get)
        print(f"  fastest measured: n={best} ({med[best]:.2f} min)")
        print("  LaTeX (n & minutes):", " ".join(f"{n} & {med[n]:.2f} \\\\" for n in sorted(med)))


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.endswith(".json") and x != "-f"]
    if args[:1] == ["run"]: run(args[1:])
    elif args[:1] == ["report"]: report()
    else: print(__doc__)
