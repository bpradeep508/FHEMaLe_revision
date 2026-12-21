// tfhe_params_print.cpp -- the TFHE/FHEW parameters of Appendix A that tfhe_key_sizes does not print:
// error standard deviations (LWE and key switching, RGSW), gadget digits, bootstrapping method. No key generation.
// The secret keys of OpenFHE BinFHE are uniform ternary in every version used here (LWEEncryptionScheme::KeyGen).
#include "binfhecontext.h"
#include <iostream>
using namespace lbcrypto;
int main() {
    BinFHEContext cc;
    cc.GenerateBinFHEContext(STD128, GINX);
    auto lwe = cc.GetParams()->GetLWEParams();
    auto rgsw = cc.GetParams()->GetRingGSWParams();
    std::cout << "OpenFHE " << GetOPENFHEVersion() << ", STD128, GINX\n"
              << "LWE: n = " << lwe->Getn() << ", q = " << lwe->Getq() << ", N = " << lwe->GetN()
              << ", Q = " << lwe->GetQ() << ", q_KS = " << lwe->GetqKS() << ", B_ks = " << lwe->GetBaseKS()
              << ", error std (LWE) = " << lwe->GetDgg().GetStd() << ", error std (key switching) = "
              << lwe->GetDggKS().GetStd() << "\n"
              << "RGSW: N = " << rgsw->GetN() << ", Q = " << rgsw->GetQ() << ", B_g = " << rgsw->GetBaseG()
              << ", digits = " << rgsw->GetDigitsG() << ", B_r = " << rgsw->GetBaseR()
              << ", error std = " << rgsw->GetDgg().GetStd() << "\n"
              << "secret keys: uniform ternary\n";
    return 0;
}
