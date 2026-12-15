import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof0_Common
set_option maxHeartbeats 0
set_option maxRecDepth 100000
namespace CertVerifier.Benchmarks.AcasXuCert.Proof0
open CertVerifier
theorem hNeur_5_c7 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHi
      [lay_0, lay_1, lay_2, lay_3, lay_4, lay_5] [lB_0, lB_1, lB_2, lB_3, lB_4] [uB_0, uB_1, uB_2, uB_3, uB_4] (heurKaps (pow2Int 16) [lB_0, lB_1, lB_2, lB_3, lB_4] [uB_0, uB_1, uB_2, uB_3, uB_4])
      35 50 ibpL_5_c7 ibpU_5_c7 lB_5_c7 uB_5_c7 = true := by decide
end CertVerifier.Benchmarks.AcasXuCert.Proof0