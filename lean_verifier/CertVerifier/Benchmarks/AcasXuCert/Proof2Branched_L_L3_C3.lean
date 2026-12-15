import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_Model
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_Common
set_option maxHeartbeats 0
set_option maxRecDepth 100000
namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched
open CertVerifier
theorem hNeur_L_3_c3 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHiL
      [lay_0, lay_1, lay_2, lay_3] [lB_L_0, lB_L_1, lB_L_2] [uB_L_0, uB_L_1, uB_L_2] (heurKaps (pow2Int 16) [lB_L_0, lB_L_1, lB_L_2] [uB_L_0, uB_L_1, uB_L_2])
      15 50 ibpL_L_3_c3 ibpU_L_3_c3 lB_L_3_c3 uB_L_3_c3 = true := by decide
end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched