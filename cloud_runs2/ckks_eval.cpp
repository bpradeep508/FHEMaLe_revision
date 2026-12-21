// ckks_eval.cpp -- one program for the open CKKS items of the revised FHEMaLe manuscript (cloud part).
//
//   * per-operator levels and live temporaries (n_tmp) of the SVM / LR circuits   --trace
//   * CKKS accuracy on the WDBC test folds (run by run_ckks_folds.py)            --test / --out
//   * single-prediction latency at depth 8 (SVM) / 7 (LR), and depth 50 for the ratio
//
// The circuits are the ones of ckks-main/svm.cpp and lr.cpp (same parameters, same sign polynomial,
// same EvalLogistic call), but the program reads a whole test fold instead of one hand-picked row.
//
// usage:
//   ckks_eval --model svm|lr --weights w.txt --test test.csv
//             [--depth D]      default 8 (svm) / 7 (lr)
//             [--unpacked]     one value per ciphertext (layout of the first submission); default packed, B = 16
//             [--legacy]       lr only: the submitted degree-7 polynomial instead of EvalLogistic(-8, 8, 13)
//             [--max-rows R]   classify only the first R rows (latency runs)
//             [--warmup W]     first W rows are not timed (default 2)
//             [--trace]        print level / noise-scale degree / live temporaries / RSS after every operator (row 0)
//             [--out pred.csv] write row,label,decrypted_value,predicted_label
// w.txt   : whitespace-separated w_1 .. w_k b (k = number of features)
// test.csv: no header; k feature columns, last column = label (0/1)
#include "openfhe.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace lbcrypto;
using std::cerr;
using std::cout;
using std::endl;
using std::string;
using std::vector;

using CT = Ciphertext<DCRTPoly>;
using Clock = std::chrono::steady_clock;

static double now_ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// ---- memory helpers (Linux) --------------------------------------------------------------------
static double proc_status_mb(const char* key) {
    std::ifstream f("/proc/self/status");
    string line;
    while (std::getline(f, line))
        if (line.compare(0, std::char_traits<char>::length(key), key) == 0) {
            std::istringstream ss(line.substr(std::char_traits<char>::length(key)));
            double kb = 0;
            ss >> kb;
            return kb / 1024.0;
        }
    return -1;
}
static bool reset_peak_rss() {  // kernel >= 4.0: writing 5 resets VmHWM to the current RSS
    std::ofstream f("/proc/self/clear_refs");
    if (!f) return false;
    f << "5";
    return static_cast<bool>(f);
}

// ---- operator tracer ---------------------------------------------------------------------------
struct Tracer {
    bool on = false;
    vector<std::weak_ptr<CiphertextImpl<DCRTPoly>>> temps;
    size_t max_live = 0;
    size_t live() const {
        size_t n = 0;
        for (const auto& w : temps)
            if (!w.expired()) n++;
        return n;
    }
    void step(const string& op, const CT& c) {
        if (!on) return;
        temps.push_back(c);
        size_t l = live();
        max_live = std::max(max_live, l);
        cout << "[trace] " << op << "  level=" << c->GetLevel() << "  noiseScaleDeg=" << c->GetNoiseScaleDeg()
             << "  levels_consumed=" << c->GetLevel() + c->GetNoiseScaleDeg() - 1 << "  live_temporaries=" << l
             << "  VmRSS_MB=" << proc_status_mb("VmRSS:") << endl;
    }
};

// ---- circuits (as in ckks-main/svm.cpp and lr.cpp) ---------------------------------------------
static CT dot_plus_bias(const CryptoContext<DCRTPoly>& cc, const vector<CT>& x, const vector<CT>& w, const CT& b,
                        bool packed, uint32_t batch, Tracer& tr) {
    vector<CT> prod(x.size());
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (size_t i = 0; i < x.size(); i++) prod[i] = cc->EvalMult(x[i], w[i]);
    for (size_t i = 0; i < prod.size(); i++) tr.step(packed ? "EvalMult(x,w) packed" : "EvalMult(x_i,w_i)", prod[i]);
    CT acc = prod[0];
    for (size_t i = 1; i < prod.size(); i++) {
        acc = cc->EvalAdd(acc, prod[i]);
        tr.step("EvalAdd(sum)", acc);
    }
    prod.clear();
    if (packed) {
        acc = cc->EvalSum(acc, batch);
        tr.step("EvalSum(B)", acc);
    }
    acc = cc->EvalAdd(acc, b);
    tr.step("EvalAdd(bias)", acc);
    return acc;
}

static CT mulc(const CryptoContext<DCRTPoly>& cc, const CT& c, double v) {
    Plaintext p = cc->MakeCKKSPackedPlaintext(vector<double>{v});
    return cc->EvalMult(c, p);
}
static CT addc(const CryptoContext<DCRTPoly>& cc, const CT& c, double v) {
    Plaintext p = cc->MakeCKKSPackedPlaintext(vector<double>{v});
    return cc->EvalAdd(c, p);
}

static CT sign_poly(const CryptoContext<DCRTPoly>& cc, const CT& c, Tracer& tr) {  // svm.cpp
    auto c2 = cc->EvalMult(c, c);    tr.step("x^2", c2);
    auto c3 = cc->EvalMult(c2, c);   tr.step("x^3", c3);
    auto c5 = cc->EvalMult(c2, c3);  tr.step("x^5", c5);
    auto c7 = cc->EvalMult(c2, c5);  tr.step("x^7", c7);
    auto t1 = mulc(cc, c7, -5.0 / 16.0); tr.step("-5/16 x^7", t1);
    auto t2 = mulc(cc, c5, 21.0 / 16.0); tr.step("21/16 x^5", t2);
    auto t3 = mulc(cc, c3, -35.0 / 16.0); tr.step("-35/16 x^3", t3);
    auto t4 = mulc(cc, c, 35.0 / 16.0);  tr.step("35/16 x", t4);
    auto r = cc->EvalAdd(t1, t2); tr.step("add", r);
    r = cc->EvalAdd(r, t3);       tr.step("add", r);
    r = cc->EvalAdd(r, t4);       tr.step("add", r);
    r = addc(cc, r, 1.0);   tr.step("+1", r);
    r = mulc(cc, r, 0.5);  tr.step("*0.5", r);
    return r;
}

static CT sigmoid(const CryptoContext<DCRTPoly>& cc, const CT& c, bool legacy, Tracer& tr) {  // lr.cpp
    if (!legacy) {
        auto r = cc->EvalLogistic(c, -8.0, 8.0, 13);
        tr.step("EvalLogistic(-8,8,deg 13)", r);
        return r;
    }
    auto c2 = cc->EvalMult(c, c);    tr.step("x^2", c2);
    auto c3 = cc->EvalMult(c2, c);   tr.step("x^3", c3);
    auto c5 = cc->EvalMult(c2, c3);  tr.step("x^5", c5);
    auto c7 = cc->EvalMult(c2, c5);  tr.step("x^7", c7);
    auto t1 = mulc(cc, c7, 0.0016); tr.step("0.0016 x^7", t1);
    auto t2 = mulc(cc, c5, -0.025); tr.step("-0.025 x^5", t2);
    auto t3 = mulc(cc, c3, 0.15);   tr.step("0.15 x^3", t3);
    auto t4 = mulc(cc, c, 0.25);    tr.step("0.25 x", t4);
    auto r = cc->EvalAdd(t1, t2); tr.step("add", r);
    r = cc->EvalAdd(r, t3);       tr.step("add", r);
    r = cc->EvalAdd(r, t4);       tr.step("add", r);
    r = addc(cc, r, 0.5);   tr.step("+0.5", r);
    return r;
}

static double median(vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static double quart(vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    double pos = q * (v.size() - 1);
    size_t i = static_cast<size_t>(pos);
    double f = pos - i;
    return i + 1 < v.size() ? v[i] * (1 - f) + v[i + 1] * f : v[i];
}

int main(int argc, char* argv[]) {
    string model, wpath, tpath, opath;
    int depth = -1, max_rows = -1, warmup = 2;
    bool packed = true, legacy = false, trace = false;
    for (int a = 1; a < argc; a++) {
        string s = argv[a];
        auto next = [&]() -> string {
            if (a + 1 >= argc) { cerr << "missing value for " << s << endl; std::exit(1); }
            return argv[++a];
        };
        if (s == "--model") model = next();
        else if (s == "--weights") wpath = next();
        else if (s == "--test") tpath = next();
        else if (s == "--out") opath = next();
        else if (s == "--depth") depth = std::atoi(next().c_str());
        else if (s == "--max-rows") max_rows = std::atoi(next().c_str());
        else if (s == "--warmup") warmup = std::atoi(next().c_str());
        else if (s == "--unpacked") packed = false;
        else if (s == "--legacy") legacy = true;
        else if (s == "--trace") trace = true;
        else { cerr << "unknown argument " << s << " (see the header of ckks_eval.cpp)" << endl; return 1; }
    }
    if ((model != "svm" && model != "lr") || wpath.empty() || tpath.empty()) {
        cerr << "usage: ckks_eval --model svm|lr --weights w.txt --test test.csv [--depth D] [--unpacked] [--legacy]"
                " [--max-rows R] [--warmup W] [--trace] [--out pred.csv]" << endl;
        return 1;
    }
    if (depth < 0) depth = (model == "svm") ? 8 : 7;

    // model
    vector<double> w;
    {
        std::ifstream f(wpath);
        double x;
        while (f >> x) w.push_back(x);
    }
    if (w.size() < 2) { cerr << "need w_1 .. w_k b in " << wpath << endl; return 1; }
    double bias = w.back();
    w.pop_back();
    const size_t k = w.size();

    // data
    vector<vector<double>> X;
    vector<int> y;
    {
        std::ifstream f(tpath);
        string line;
        while (std::getline(f, line)) {
            if (line.empty()) continue;
            vector<double> row;
            std::stringstream ss(line);
            string cell;
            while (std::getline(ss, cell, ',')) row.push_back(std::stod(cell));
            if (row.size() != k + 1) { cerr << "row with " << row.size() << " columns, expected " << k + 1 << endl; return 1; }
            y.push_back(static_cast<int>(row.back()));
            row.pop_back();
            X.push_back(row);
        }
    }
    if (max_rows > 0 && static_cast<size_t>(max_rows) < X.size()) { X.resize(max_rows); y.resize(max_rows); }
    if (X.empty()) { cerr << "no rows in " << tpath << endl; return 1; }

    // context: same settings as ckks-main (scaling modulus 50 bit, FLEXIBLEAUTO, library defaults otherwise)
    uint32_t batch = 1;
    if (packed) while (batch < k) batch <<= 1;
    auto t0 = Clock::now();
    CCParams<CryptoContextCKKSRNS> p;
    p.SetMultiplicativeDepth(depth);
    p.SetScalingModSize(50);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    p.SetBatchSize(batch);
    CryptoContext<DCRTPoly> cc = GenCryptoContext(p);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);  // EvalSum (packed) and EvalLogistic need it
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    if (packed) cc->EvalSumKeyGen(keys.secretKey);
    double keygen_ms = now_ms_since(t0);

    // encrypted model (encrypted, as in ckks-main)
    vector<CT> encW;
    if (packed) encW.push_back(cc->Encrypt(keys.publicKey, cc->MakeCKKSPackedPlaintext(w)));
    else
        for (double v : w) encW.push_back(cc->Encrypt(keys.publicKey, cc->MakeCKKSPackedPlaintext(vector<double>{v})));
    CT encB = cc->Encrypt(keys.publicKey, cc->MakeCKKSPackedPlaintext(vector<double>{bias}));

    size_t N = cc->GetRingDimension();
    size_t towers = encB->GetElements()[0].GetNumOfElements();
    double ct_mb = 2.0 * N * towers * 8 / 1048576.0;
    cout << "[params] model=" << model << (model == "lr" ? (legacy ? " (legacy polynomial)" : " (EvalLogistic)") : "")
         << " layout=" << (packed ? "packed" : "unpacked") << " multDepth=" << depth << " ringDim=" << N
         << " towers=" << towers << " log2Q=" << cc->GetModulus().GetMSB() << " batchSize=" << batch << " features=" << k
         << " rows=" << X.size() << endl;
    cout << "[memory] fresh ciphertext = " << ct_mb << " MiB; VmRSS after keygen = " << proc_status_mb("VmRSS:")
         << " MiB; peak so far = " << proc_status_mb("VmHWM:") << " MiB" << endl;

    std::ofstream out;
    if (!opath.empty()) { out.open(opath); out << "row,label,value,pred\n"; }
    vector<double> t_enc, t_eval, t_dec, t_tot;
    int correct = 0;
    for (size_t r = 0; r < X.size(); r++) {
        Tracer tr;
        tr.on = trace && r == 0;
        auto ta = Clock::now();
        vector<CT> encX;
        if (packed) encX.push_back(cc->Encrypt(keys.publicKey, cc->MakeCKKSPackedPlaintext(X[r])));
        else
            for (double v : X[r]) encX.push_back(cc->Encrypt(keys.publicKey, cc->MakeCKKSPackedPlaintext(vector<double>{v})));
        double e1 = now_ms_since(ta);

        double rss0 = 0;
        bool hwm_ok = false;
        if (tr.on) {
            hwm_ok = reset_peak_rss();
            rss0 = proc_status_mb("VmRSS:");
            cout << "[trace] input  level=" << encX[0]->GetLevel() << "  VmRSS_MB=" << rss0
                 << (hwm_ok ? "" : "  (could not reset VmHWM: n_tmp from RSS not available)") << endl;
        }
        auto tb = Clock::now();
        CT res;
        {
            CT z = dot_plus_bias(cc, encX, encW, encB, packed, batch, tr);
            res = (model == "svm") ? sign_poly(cc, z, tr) : sigmoid(cc, z, legacy, tr);
        }
        double e2 = now_ms_since(tb);
        if (tr.on) {
            double peak = proc_status_mb("VmHWM:");
            cout << "[trace] levels consumed by the circuit = " << res->GetLevel() + res->GetNoiseScaleDeg() - 1
                 << " of multDepth " << depth << endl;
            cout << "[trace] n_tmp (max simultaneously live intermediate ciphertexts of the circuit code) = " << tr.max_live
                 << (model == "lr" && !legacy ? "  (EvalLogistic internals not visible: use the RSS estimate)" : "") << endl;
            if (hwm_ok)
                cout << "[trace] n_tmp from RSS = (peak RSS during evaluation - RSS before) / fresh ciphertext = (" << peak
                     << " - " << rss0 << ") / " << ct_mb << " = " << (peak - rss0) / ct_mb << endl;
        }
        auto tc = Clock::now();
        Plaintext pt;
        cc->Decrypt(keys.secretKey, res, &pt);
        double v = pt->GetRealPackedValue()[0];
        double e3 = now_ms_since(tc);
        int pred = v > 0.5 ? 1 : 0;
        correct += (pred == y[r]);
        if (out) out << r << "," << y[r] << "," << v << "," << pred << "\n";
        if (static_cast<int>(r) >= warmup) {
            t_enc.push_back(e1); t_eval.push_back(e2); t_dec.push_back(e3); t_tot.push_back(e1 + e2 + e3);
        }
    }
    cout << "[accuracy] " << correct << " / " << X.size() << " = " << static_cast<double>(correct) / X.size() << endl;
    cout << "[timing] keygen (context + keys) = " << keygen_ms / 1000 << " s; per prediction over " << t_tot.size()
         << " timed rows: encrypt median " << median(t_enc) << " ms, evaluate median " << median(t_eval)
         << " ms (IQR " << quart(t_eval, 0.25) << "-" << quart(t_eval, 0.75) << "), decrypt median " << median(t_dec)
         << " ms, total median " << median(t_tot) << " ms (IQR " << quart(t_tot, 0.25) << "-" << quart(t_tot, 0.75)
         << ")" << endl;
    cout << "[memory] peak RSS of the run = " << proc_status_mb("VmHWM:") << " MiB" << endl;
    cout << "Elapsed time: " << median(t_tot) / 1000 << " seconds" << endl;  // for tools/repeat_runs.py
    return 0;
}
