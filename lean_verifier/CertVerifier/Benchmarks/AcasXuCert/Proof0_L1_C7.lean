import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof0_Common
set_option maxHeartbeats 0
set_option maxRecDepth 100000
namespace CertVerifier.Benchmarks.AcasXuCert.Proof0
open CertVerifier
theorem hNeur_1_c7 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHi
      [lay_0, lay_1] [lB_0] [uB_0] (heurKaps (pow2Int 16) [lB_0] [uB_0])
      35 50 ibpL_1_c7 ibpU_1_c7 lB_1_c7 uB_1_c7 = true := by decide
end CertVerifier.Benchmarks.AcasXuCert.Proof0