import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof1_Common
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L1_C0
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L1_C1
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L1_C2
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L1_C3
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L1_C4
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L1_C5
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L1_C6
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L1_C7
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L1_C8
import CertVerifier.Benchmarks.AcasXuCert.Proof1_L1_C9
set_option maxHeartbeats 0
namespace CertVerifier.Benchmarks.AcasXuCert.Proof1
open CertVerifier
theorem hIbp_1 :
    ibpLayerCheck lay_1.weights lay_1.biases (pow2Int 24) (30 - 24)
      (reluIntList lB_0) (reluIntList uB_0) = (ibpL_1, ibpU_1, true) := by decide
theorem hLen_1 :
    ((ibpL_1.length == lB_1.length) && (ibpU_1.length == lB_1.length) && (uB_1.length == lB_1.length)) = true := by decide
theorem hNeur_1 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHi
      [lay_0, lay_1] [lB_0] [uB_0] (heurKaps (pow2Int 16) [lB_0] [uB_0])
      0 lB_1.length ibpL_1 ibpU_1 lB_1 uB_1 = true := by
  have s1 := checkNeuronList_append hNeur_1_c0 hNeur_1_c1
  have s2 := checkNeuronList_append s1 hNeur_1_c2
  have s3 := checkNeuronList_append s2 hNeur_1_c3
  have s4 := checkNeuronList_append s3 hNeur_1_c4
  have s5 := checkNeuronList_append s4 hNeur_1_c5
  have s6 := checkNeuronList_append s5 hNeur_1_c6
  have s7 := checkNeuronList_append s6 hNeur_1_c7
  have s8 := checkNeuronList_append s7 hNeur_1_c8
  have s9 := checkNeuronList_append s8 hNeur_1_c9
  exact s9
end CertVerifier.Benchmarks.AcasXuCert.Proof1