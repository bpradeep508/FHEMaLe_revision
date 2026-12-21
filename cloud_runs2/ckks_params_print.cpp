// ckks_params_print.cpp -- prints the full CKKS parameter sets of Appendix A ("Parameter sets used in the
// experiments"): ring dimension, towers, log2 Q and log2 P, first/scaling modulus bits, key-switching technique and
// dnum, secret-key distribution, error standard deviation, security level. No key generation (runs in seconds).
//   usage: ckks_params_print                (first-submission depth 50, batch 1; revised depth 8 and 7, batch 16)
#include "openfhe.h"
#include <iostream>
#include <memory>
using namespace lbcrypto;

static void show(const char* name, uint32_t depth, uint32_t batch) {
    CCParams<CryptoContextCKKSRNS> p;
    p.SetMultiplicativeDepth(depth);
    p.SetScalingModSize(50);
    p.SetScalingTechnique(FLEXIBLEAUTO);
    p.SetBatchSize(batch);
    CryptoContext<DCRTPoly> cc = GenCryptoContext(p);
    auto cp = std::dynamic_pointer_cast<CryptoParametersRNS>(cc->GetCryptoParameters());
    auto q  = cp->GetElementParams();
    uint32_t qbits0 = q->GetParams()[0]->GetModulus().GetMSB();
    uint32_t qbits1 = q->GetParams().size() > 1 ? q->GetParams()[1]->GetModulus().GetMSB() : 0;
    std::cout << "== " << name << "\n"
              << "  multDepth " << depth << ", batchSize " << batch << ", ring dimension N = " << cc->GetRingDimension()
              << ", towers " << q->GetParams().size() << ", log2 Q = " << cc->GetModulus().GetMSB() << "\n"
              << "  first modulus " << qbits0 << " bit, scaling modulus " << qbits1 << " bit, scaling technique FLEXIBLEAUTO\n"
              << "  key switching " << cp->GetKeySwitchTechnique() << ", dnum (number of digits) " << cp->GetNumPartQ()
              << ", towers per digit " << cp->GetNumPerPartQ();
    if (cp->GetParamsP()) std::cout << ", P towers " << cp->GetParamsP()->GetParams().size()
                                    << ", log2 P = " << cp->GetParamsP()->GetModulus().GetMSB();
    std::cout << "\n  secret key distribution " << cp->GetSecretKeyDist() << ", error std. deviation "
              << cp->GetDistributionParameter() << ", security level " << cp->GetStdLevel()
              << ", bootstrapping: not enabled\n";
}

int main() {
    std::cout << "OpenFHE " << GetOPENFHEVersion() << "\n";
    show("first submission (svm/lr/knn ckks-main, depth 50, one value per ciphertext)", 50, 1);
    show("revised SVM (depth 8, packed)", 8, 16);
    show("revised LR (depth 7, packed)", 7, 16);
    return 0;
}
