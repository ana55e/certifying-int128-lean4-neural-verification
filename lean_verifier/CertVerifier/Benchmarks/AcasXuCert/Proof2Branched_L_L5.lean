import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_Model
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_Common
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L5_C0
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L5_C1
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L5_C2
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L5_C3
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L5_C4
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L5_C5
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L5_C6
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L5_C7
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L5_C8
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L5_C9
set_option maxHeartbeats 0
namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched
open CertVerifier
theorem hIbp_L_5 :
    ibpLayerCheck lay_5.weights lay_5.biases (pow2Int 24) (30 - 24)
      (reluIntList lB_L_4) (reluIntList uB_L_4) = (ibpL_L_5, ibpU_L_5, true) := by decide
theorem hLen_L_5 :
    ((ibpL_L_5.length == lB_L_5.length) && (ibpU_L_5.length == lB_L_5.length) && (uB_L_5.length == lB_L_5.length)) = true := by decide
theorem hNeur_L_5 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHiL
      [lay_0, lay_1, lay_2, lay_3, lay_4, lay_5] [lB_L_0, lB_L_1, lB_L_2, lB_L_3, lB_L_4] [uB_L_0, uB_L_1, uB_L_2, uB_L_3, uB_L_4] (heurKaps (pow2Int 16) [lB_L_0, lB_L_1, lB_L_2, lB_L_3, lB_L_4] [uB_L_0, uB_L_1, uB_L_2, uB_L_3, uB_L_4])
      0 lB_L_5.length ibpL_L_5 ibpU_L_5 lB_L_5 uB_L_5 = true := by
  have s1 := checkNeuronList_append hNeur_L_5_c0 hNeur_L_5_c1
  have s2 := checkNeuronList_append s1 hNeur_L_5_c2
  have s3 := checkNeuronList_append s2 hNeur_L_5_c3
  have s4 := checkNeuronList_append s3 hNeur_L_5_c4
  have s5 := checkNeuronList_append s4 hNeur_L_5_c5
  have s6 := checkNeuronList_append s5 hNeur_L_5_c6
  have s7 := checkNeuronList_append s6 hNeur_L_5_c7
  have s8 := checkNeuronList_append s7 hNeur_L_5_c8
  have s9 := checkNeuronList_append s8 hNeur_L_5_c9
  exact s9
end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched