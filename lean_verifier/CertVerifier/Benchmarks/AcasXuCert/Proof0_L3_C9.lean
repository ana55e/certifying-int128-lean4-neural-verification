import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof0_Common
set_option maxHeartbeats 0
set_option maxRecDepth 100000
namespace CertVerifier.Benchmarks.AcasXuCert.Proof0
open CertVerifier
theorem hNeur_3_c9 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHi
      [lay_0, lay_1, lay_2, lay_3] [lB_0, lB_1, lB_2] [uB_0, uB_1, uB_2] (heurKaps (pow2Int 16) [lB_0, lB_1, lB_2] [uB_0, uB_1, uB_2])
      45 50 ibpL_3_c9 ibpU_3_c9 lB_3_c9 uB_3_c9 = true := by decide
end CertVerifier.Benchmarks.AcasXuCert.Proof0