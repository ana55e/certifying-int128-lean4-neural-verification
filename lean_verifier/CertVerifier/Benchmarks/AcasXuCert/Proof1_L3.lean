import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof1_Common
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L3_C0
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L3_C1
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L3_C2
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L3_C3
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L3_C4
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L3_C5
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L3_C6
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L3_C7
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L3_C8
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L3_C9
set_option maxHeartbeats 0
namespace CertVerifier.Benchmarks.AcasXuCert.Proof1
open CertVerifier
theorem hIbp_3 :
    ibpLayerCheck lay_3.weights lay_3.biases (pow2Int 24) (30 - 24)
      (reluIntList lB_2) (reluIntList uB_2) = (ibpL_3, ibpU_3, true) := by decide
theorem hLen_3 :
    ((ibpL_3.length == lB_3.length) && (ibpU_3.length == lB_3.length) && (uB_3.length == lB_3.length)) = true := by decide
theorem hNeur_3 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHi
      [lay_0, lay_1, lay_2, lay_3] [lB_0, lB_1, lB_2] [uB_0, uB_1, uB_2] (heurKaps (pow2Int 16) [lB_0, lB_1, lB_2] [uB_0, uB_1, uB_2])
      0 lB_3.length ibpL_3 ibpU_3 lB_3 uB_3 = true := by
  have s1 := checkNeuronList_append hNeur_3_c0 hNeur_3_c1
  have s2 := checkNeuronList_append s1 hNeur_3_c2
  have s3 := checkNeuronList_append s2 hNeur_3_c3
  have s4 := checkNeuronList_append s3 hNeur_3_c4
  have s5 := checkNeuronList_append s4 hNeur_3_c5
  have s6 := checkNeuronList_append s5 hNeur_3_c6
  have s7 := checkNeuronList_append s6 hNeur_3_c7
  have s8 := checkNeuronList_append s7 hNeur_3_c8
  have s9 := checkNeuronList_append s8 hNeur_3_c9
  exact s9
end CertVerifier.Benchmarks.AcasXuCert.Proof1