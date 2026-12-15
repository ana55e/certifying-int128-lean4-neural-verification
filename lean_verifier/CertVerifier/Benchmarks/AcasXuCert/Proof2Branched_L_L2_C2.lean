import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_Model
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_Common
set_option maxHeartbeats 0
set_option maxRecDepth 100000
namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched
open CertVerifier
theorem hNeur_L_2_c2 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHiL
      [lay_0, lay_1, lay_2] [lB_L_0, lB_L_1] [uB_L_0, uB_L_1] (heurKaps (pow2Int 16) [lB_L_0, lB_L_1] [uB_L_0, uB_L_1])
      10 50 ibpL_L_2_c2 ibpU_L_2_c2 lB_L_2_c2 uB_L_2_c2 = true := by decide
end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched