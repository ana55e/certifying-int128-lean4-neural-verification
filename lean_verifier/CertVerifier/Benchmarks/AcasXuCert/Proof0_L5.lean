import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof0_Common
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L5_C0
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L5_C1
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L5_C2
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L5_C3
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L5_C4
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L5_C5
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L5_C6
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L5_C7
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L5_C8
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L5_C9
set_option maxHeartbeats 0
namespace CertVerifier.Benchmarks.AcasXuCert.Proof0
open CertVerifier
theorem hIbp_5 :
    ibpLayerCheck lay_5.weights lay_5.biases (pow2Int 24) (30 - 24)
      (reluIntList lB_4) (reluIntList uB_4) = (ibpL_5, ibpU_5, true) := by decide
theorem hLen_5 :
    ((ibpL_5.length == lB_5.length) && (ibpU_5.length == lB_5.length) && (uB_5.length == lB_5.length)) = true := by decide
theorem hNeur_5 :
    checkNeuronList (pow2Int 24) (pow2Int 24) (pow2Int 16) (30 - 24) xLo xHi
      [lay_0, lay_1, lay_2, lay_3, lay_4, lay_5] [lB_0, lB_1, lB_2, lB_3, lB_4] [uB_0, uB_1, uB_2, uB_3, uB_4] (heurKaps (pow2Int 16) [lB_0, lB_1, lB_2, lB_3, lB_4] [uB_0, uB_1, uB_2, uB_3, uB_4])
      0 lB_5.length ibpL_5 ibpU_5 lB_5 uB_5 = true := by
  have s1 := checkNeuronList_append hNeur_5_c0 hNeur_5_c1
  have s2 := checkNeuronList_append s1 hNeur_5_c2
  have s3 := checkNeuronList_append s2 hNeur_5_c3
  have s4 := checkNeuronList_append s3 hNeur_5_c4
  have s5 := checkNeuronList_append s4 hNeur_5_c5
  have s6 := checkNeuronList_append s5 hNeur_5_c6
  have s7 := checkNeuronList_append s6 hNeur_5_c7
  have s8 := checkNeuronList_append s7 hNeur_5_c8
  have s9 := checkNeuronList_append s8 hNeur_5_c9
  exact s9
end CertVerifier.Benchmarks.AcasXuCert.Proof0