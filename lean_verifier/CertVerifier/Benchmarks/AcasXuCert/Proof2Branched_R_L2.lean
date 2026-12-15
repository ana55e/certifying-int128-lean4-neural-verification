import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_Model
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_Common
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L2_C0
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L2_C1
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L2_C2
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L2_C3
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L2_C4
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L2_C5
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L2_C6
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L2_C7
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L2_C8
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L2_C9
set_option maxHeartbeats 0
namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched
open CertVerifier
theorem hIbp_R_2 :
    ibpLayerCheck lay_2.weights lay_2.biases (pow2Int 24) (30 - 24)
      (reluIntList lB_R_1) (reluIntList uB_R_1) = (ibpL_R_2, ibpU_R_2, true) := by decide
theorem hLen_R_2 :
    ((ibpL_R_2.length == lB_R_2.length) && (ibpU_R_2.length == lB_R_2.length) && (uB_R_2.length == lB_R_2.length)) = true := by decide
theorem hNeur_R_2 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLoR xHi
      [lay_0, lay_1, lay_2] [lB_R_0, lB_R_1] [uB_R_0, uB_R_1] (heurKaps (pow2Int 16) [lB_R_0, lB_R_1] [uB_R_0, uB_R_1])
      0 lB_R_2.length ibpL_R_2 ibpU_R_2 lB_R_2 uB_R_2 = true := by
  have s1 := checkNeuronList_append hNeur_R_2_c0 hNeur_R_2_c1
  have s2 := checkNeuronList_append s1 hNeur_R_2_c2
  have s3 := checkNeuronList_append s2 hNeur_R_2_c3
  have s4 := checkNeuronList_append s3 hNeur_R_2_c4
  have s5 := checkNeuronList_append s4 hNeur_R_2_c5
  have s6 := checkNeuronList_append s5 hNeur_R_2_c6
  have s7 := checkNeuronList_append s6 hNeur_R_2_c7
  have s8 := checkNeuronList_append s7 hNeur_R_2_c8
  have s9 := checkNeuronList_append s8 hNeur_R_2_c9
  exact s9
end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched