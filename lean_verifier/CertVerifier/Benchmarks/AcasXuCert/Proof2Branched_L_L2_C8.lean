import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_Model
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_Common
set_option maxHeartbeats 0
set_option maxRecDepth 100000
namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched
open CertVerifier
theorem hNeur_L_2_c8 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHiL
      [lay_0, lay_1, lay_2] [lB_L_0, lB_L_1] [uB_L_0, uB_L_1] (heurKaps (pow2Int 16) [lB_L_0, lB_L_1] [uB_L_0, uB_L_1])
      40 50 ibpL_L_2_c8 ibpU_L_2_c8 lB_L_2_c8 uB_L_2_c8 = true := by decide
end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched