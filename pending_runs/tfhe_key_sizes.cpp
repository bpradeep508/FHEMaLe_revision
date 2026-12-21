// tfhe_key_sizes.cpp  --  fills the red "serialized size" of the TFHE keys (Sec. "Choice of Library",
// key-size bullet) and the TFHE row of Appendix A (parameter set).
// Same parameters as the paper: OpenFHE BinFHE, STD128, GINX bootstrapping.
// Usage: ./tfhe_key_sizes            (run on the cloud machine and on one Raspberry Pi)
#include "binfhecontext.h"
#include "binfhecontext-ser.h"
#include <sstream>
#include <sys/resource.h>

using namespace lbcrypto;

static double mb(const std::string& s) { return static_cast<double>(s.size()) / (1024.0 * 1024.0); }

int main() {
    auto cc = BinFHEContext();
    cc.GenerateBinFHEContext(STD128, GINX);
    auto sk = cc.KeyGen();
    cc.BTKeyGen(sk);

    std::stringstream sbk, sks, sct, sctx;
    Serial::Serialize(cc.GetRefreshKey(), sbk, SerType::BINARY);
    Serial::Serialize(cc.GetSwitchKey(), sks, SerType::BINARY);
    Serial::Serialize(cc, sctx, SerType::BINARY);
    auto ct = cc.Encrypt(sk, 1);
    Serial::Serialize(ct, sct, SerType::BINARY);

    struct rusage u;
    getrusage(RUSAGE_SELF, &u);

    auto params = cc.GetParams();
    auto lwe = params->GetLWEParams();
    auto rgsw = params->GetRingGSWParams();
    std::cout << "OpenFHE " << GetOPENFHEVersion() << "\n"
              << "LWE n = " << lwe->Getn() << ", q = " << lwe->Getq() << ", N = " << lwe->GetN()
              << ", Q (key switching) = " << lwe->GetqKS() << ", B_ks = " << lwe->GetBaseKS() << "\n"
              << "RGSW Q = " << rgsw->GetQ() << ", B_g = " << rgsw->GetBaseG() << "\n"
              << "bootstrapping (refresh) key: " << mb(sbk.str()) << " MB\n"
              << "key-switching key:           " << mb(sks.str()) << " MB\n"
              << "crypto context:              " << mb(sctx.str()) << " MB\n"
              << "one LWE ciphertext (1 bit):  " << sct.str().size() << " B\n"
              << "peak RSS: " << static_cast<double>(u.ru_maxrss) / 1024.0 << " MB\n";
    return 0;
}
