import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof0_Common
set_option maxHeartbeats 0
set_option maxRecDepth 100000
namespace CertVerifier.Benchmarks.AcasXuCert.Proof0
open CertVerifier
theorem hNeur_2_c2 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHi
      [lay_0, lay_1, lay_2] [lB_0, lB_1] [uB_0, uB_1] (heurKaps (pow2Int 16) [lB_0, lB_1] [uB_0, uB_1])
      10 50 ibpL_2_c2 ibpU_2_c2 lB_2_c2 uB_2_c2 = true := by decide
end CertVerifier.Benchmarks.AcasXuCert.Proof0