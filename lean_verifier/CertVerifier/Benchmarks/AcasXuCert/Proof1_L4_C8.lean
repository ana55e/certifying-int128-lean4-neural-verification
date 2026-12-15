import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof1_Common
set_option maxHeartbeats 0
set_option maxRecDepth 100000
namespace CertVerifier.Benchmarks.AcasXuCert.Proof1
open CertVerifier
theorem hNeur_4_c8 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHi
      [lay_0, lay_1, lay_2, lay_3, lay_4] [lB_0, lB_1, lB_2, lB_3] [uB_0, uB_1, uB_2, uB_3] (heurKaps (pow2Int 16) [lB_0, lB_1, lB_2, lB_3] [uB_0, uB_1, uB_2, uB_3])
      40 50 ibpL_4_c8 ibpU_4_c8 lB_4_c8 uB_4_c8 = true := by decide
end CertVerifier.Benchmarks.AcasXuCert.Proof1