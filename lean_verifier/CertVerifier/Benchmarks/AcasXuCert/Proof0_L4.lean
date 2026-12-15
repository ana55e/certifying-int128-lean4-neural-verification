import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof0_Common
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L4_C0
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L4_C1
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L4_C2
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L4_C3
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L4_C4
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L4_C5
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L4_C6
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L4_C7
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L4_C8
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L4_C9
set_option maxHeartbeats 0
namespace CertVerifier.Benchmarks.AcasXuCert.Proof0
open CertVerifier
theorem hIbp_4 :
    ibpLayerCheck lay_4.weights lay_4.biases (pow2Int 24) (30 - 24)
      (reluIntList lB_3) (reluIntList uB_3) = (ibpL_4, ibpU_4, true) := by decide
theorem hLen_4 :
    ((ibpL_4.length == lB_4.length) && (ibpU_4.length == lB_4.length) && (uB_4.length == lB_4.length)) = true := by decide
theorem hNeur_4 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHi
      [lay_0, lay_1, lay_2, lay_3, lay_4] [lB_0, lB_1, lB_2, lB_3] [uB_0, uB_1, uB_2, uB_3] (heurKaps (pow2Int 16) [lB_0, lB_1, lB_2, lB_3] [uB_0, uB_1, uB_2, uB_3])
      0 lB_4.length ibpL_4 ibpU_4 lB_4 uB_4 = true := by
  have s1 := checkNeuronList_append hNeur_4_c0 hNeur_4_c1
  have s2 := checkNeuronList_append s1 hNeur_4_c2
  have s3 := checkNeuronList_append s2 hNeur_4_c3
  have s4 := checkNeuronList_append s3 hNeur_4_c4
  have s5 := checkNeuronList_append s4 hNeur_4_c5
  have s6 := checkNeuronList_append s5 hNeur_4_c6
  have s7 := checkNeuronList_append s6 hNeur_4_c7
  have s8 := checkNeuronList_append s7 hNeur_4_c8
  have s9 := checkNeuronList_append s8 hNeur_4_c9
  exact s9
end CertVerifier.Benchmarks.AcasXuCert.Proof0