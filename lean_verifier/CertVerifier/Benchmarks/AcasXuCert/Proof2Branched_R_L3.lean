import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_Model
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_Common
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L3_C0
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L3_C1
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L3_C2
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L3_C3
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L3_C4
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L3_C5
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L3_C6
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L3_C7
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L3_C8
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L3_C9
set_option maxHeartbeats 0
namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched
open CertVerifier
theorem hIbp_R_3 :
    ibpLayerCheck lay_3.weights lay_3.biases (pow2Int 24) (30 - 24)
      (reluIntList lB_R_2) (reluIntList uB_R_2) = (ibpL_R_3, ibpU_R_3, true) := by decide
theorem hLen_R_3 :
    ((ibpL_R_3.length == lB_R_3.length) && (ibpU_R_3.length == lB_R_3.length) && (uB_R_3.length == lB_R_3.length)) = true := by decide
theorem hNeur_R_3 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLoR xHi
      [lay_0, lay_1, lay_2, lay_3] [lB_R_0, lB_R_1, lB_R_2] [uB_R_0, uB_R_1, uB_R_2] (heurKaps (pow2Int 16) [lB_R_0, lB_R_1, lB_R_2] [uB_R_0, uB_R_1, uB_R_2])
      0 lB_R_3.length ibpL_R_3 ibpU_R_3 lB_R_3 uB_R_3 = true := by
  have s1 := checkNeuronList_append hNeur_R_3_c0 hNeur_R_3_c1
  have s2 := checkNeuronList_append s1 hNeur_R_3_c2
  have s3 := checkNeuronList_append s2 hNeur_R_3_c3
  have s4 := checkNeuronList_append s3 hNeur_R_3_c4
  have s5 := checkNeuronList_append s4 hNeur_R_3_c5
  have s6 := checkNeuronList_append s5 hNeur_R_3_c6
  have s7 := checkNeuronList_append s6 hNeur_R_3_c7
  have s8 := checkNeuronList_append s7 hNeur_R_3_c8
  have s9 := checkNeuronList_append s8 hNeur_R_3_c9
  exact s9
end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched