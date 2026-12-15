import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_Model
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_Common
set_option maxHeartbeats 0
set_option maxRecDepth 100000
namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched
open CertVerifier
theorem hNeur_R_5_c9 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLoR xHi
      [lay_0, lay_1, lay_2, lay_3, lay_4, lay_5] [lB_R_0, lB_R_1, lB_R_2, lB_R_3, lB_R_4] [uB_R_0, uB_R_1, uB_R_2, uB_R_3, uB_R_4] (heurKaps (pow2Int 16) [lB_R_0, lB_R_1, lB_R_2, lB_R_3, lB_R_4] [uB_R_0, uB_R_1, uB_R_2, uB_R_3, uB_R_4])
      45 50 ibpL_R_5_c9 ibpU_R_5_c9 lB_R_5_c9 uB_R_5_c9 = true := by decide
end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched