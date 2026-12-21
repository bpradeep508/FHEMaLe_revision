// ckks_resource_probe.cpp  --  fills the red cells of Table "Measured OpenFHE CKKS object sizes"
// (depth-50 row) and Table "Per-workload CKKS resource terms" (rotation / EvalSum time).
//
// For each multiplicative depth given on the command line it builds the same CKKS context as the
// paper (HEStd_128_classic, first modulus 60 b, scaling modulus 50 b, FLEXIBLEAUTO, HYBRID key
// switching), generates the keys, serializes every object to measure its size, times one
// EvalRotate and one EvalSum, and prints the peak RSS of the process.
//
// Usage:  ./ckks_resource_probe <batch> <depth> [<depth> ...]
//   batch = slots used by EvalSum (16 = 11 WDBC features padded, as in the revised programs;
//           0 = N/2, as in the first submission)
//   e.g.  ./ckks_resource_probe 0 50          -> depth-50 row of the sizes table
//         ./ckks_resource_probe 16 8 10       -> SVM (depth 8) and depth 10 with B = 16
// Run once on the cloud machine (row H1) and once on one Raspberry Pi (row H3).
// Keep each depth in a separate process if you want a clean peak RSS per depth:
//   for d in 5 10 20 30 50; do ./ckks_resource_probe 0 $d; done
#include "openfhe.h"
#include "ciphertext-ser.h"
#include "cryptocontext-ser.h"
#include "key/key-ser.h"
#include "scheme/ckksrns/ckksrns-ser.h"
#include <chrono>
#include <fstream>
#include <sstream>
#include <sys/resource.h>

using namespace lbcrypto;

template <typename T>
static double serialized_mb(const T& obj) {
    std::stringstream ss;
    Serial::Serialize(obj, ss, SerType::BINARY);
    return static_cast<double>(ss.str().size()) / (1024.0 * 1024.0);
}

static double peak_rss_mb() {
    struct rusage u;
    getrusage(RUSAGE_SELF, &u);
    return static_cast<double>(u.ru_maxrss) / 1024.0;  // Linux: kB
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <batch (0 = N/2)> <depth> [<depth> ...]\n";
        return 1;
    }
    const uint32_t batchArg = static_cast<uint32_t>(std::stoul(argv[1]));
    std::cout << "OpenFHE " << GetOPENFHEVersion() << "\n";
    std::cout << "depth,N,towers,log2Q,batch,ct_MB,pk_MB,relin_MB,n_rot,rot_keys_MB,total_MB,"
                 "evalrotate_ms,evalsum_ms,peak_rss_MB\n";
    for (int a = 2; a < argc; ++a) {
        const uint32_t depth = static_cast<uint32_t>(std::stoul(argv[a]));
        CCParams<CryptoContextCKKSRNS> p;
        p.SetSecurityLevel(HEStd_128_classic);
        p.SetMultiplicativeDepth(depth);
        p.SetScalingModSize(50);
        p.SetFirstModSize(60);
        p.SetScalingTechnique(FLEXIBLEAUTO);
        p.SetKeySwitchTechnique(HYBRID);
        if (batchArg > 0) p.SetBatchSize(batchArg);
        CryptoContext<DCRTPoly> cc = GenCryptoContext(p);
        cc->Enable(PKE);
        cc->Enable(KEYSWITCH);
        cc->Enable(LEVELEDSHE);
        cc->Enable(ADVANCEDSHE);

        const uint32_t N = cc->GetRingDimension();
        const uint32_t B = batchArg > 0 ? batchArg : N / 2;
        auto kp = cc->KeyGen();
        cc->EvalMultKeyGen(kp.secretKey);
        cc->EvalSumKeyGen(kp.secretKey);  // log2(B) power-of-two rotation keys

        std::vector<double> x(B, 0.5);
        Plaintext pt = cc->MakeCKKSPackedPlaintext(x);
        auto ct = cc->Encrypt(kp.publicKey, pt);

        const double ctMB = serialized_mb(ct);
        const double pkMB = serialized_mb(kp.publicKey);
        std::stringstream sr, ss;
        cc->SerializeEvalMultKey(sr, SerType::BINARY);
        cc->SerializeEvalSumKey(ss, SerType::BINARY);
        const double relinMB = static_cast<double>(sr.str().size()) / (1024.0 * 1024.0);
        const double rotMB = static_cast<double>(ss.str().size()) / (1024.0 * 1024.0);
        uint32_t nrot = 0;
        for (uint32_t b = B; b > 1; b >>= 1) ++nrot;

        // timing: median of 11 runs each
        auto time_ms = [](auto&& f) {
            std::vector<double> t;
            for (int r = 0; r < 11; ++r) {
                auto t0 = std::chrono::steady_clock::now();
                f();
                auto t1 = std::chrono::steady_clock::now();
                t.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(t.begin(), t.end());
            return t[t.size() / 2];
        };
        cc->EvalRotateKeyGen(kp.secretKey, {1});
        const double rotMs = time_ms([&] { auto r = cc->EvalRotate(ct, 1); });
        const double sumMs = time_ms([&] { auto r = cc->EvalSum(ct, B); });

        const auto& towers = cc->GetCryptoParameters()->GetElementParams()->GetParams();
        double log2Q = 0;
        for (auto& t : towers) log2Q += std::log2(t->GetModulus().ConvertToDouble());

        std::cout << depth << "," << N << "," << towers.size() << "," << log2Q << "," << B << "," << ctMB << ","
                  << pkMB << "," << relinMB << "," << nrot << "," << rotMB << ","
                  << (ctMB + pkMB + relinMB + rotMB) << "," << rotMs << "," << sumMs << "," << peak_rss_mb()
                  << std::endl;
        cc->ClearEvalMultKeys();
        cc->ClearEvalSumKeys();
        cc->ClearEvalAutomorphismKeys();
    }
    return 0;
}
