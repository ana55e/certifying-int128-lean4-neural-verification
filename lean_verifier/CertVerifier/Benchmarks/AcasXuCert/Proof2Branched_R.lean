/- Child R Top-Level Certificate Check for Proof2Branched -/
import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_Model
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_Common
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L1
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L2
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L3
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L4
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R_L5

set_option maxHeartbeats 0
set_option maxRecDepth 100000

namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched
open CertVerifier

theorem hIbp_R_0 :
    ibpLayerCheck lay_0.weights lay_0.biases (pow2Int 24) (30 - 24) xLoR xHi = (ibpL_R_0, ibpU_R_0, true) := by decide
theorem hLo_R_0 : listsLeBool lB_R_0 ibpL_R_0 = true := by decide
theorem hHi_R_0 : listsLeBool ibpU_R_0 uB_R_0 = true := by decide

theorem hPre_R : checkAllPreactAux acasModel.wBits acasCert_R.B_work acasCert_R.B_a acasCert_R.B_lam xLoR xHi
    acasModel.layers acasCert_R.lBounds acasCert_R.uBounds [] [] [] xLoR xHi = true := by
  have step6 : checkAllPreactAux 24 30 24 16 xLoR xHi [lay_6] [] []
      [lay_0, lay_1, lay_2, lay_3, lay_4, lay_5] [lB_R_0, lB_R_1, lB_R_2, lB_R_3, lB_R_4, lB_R_5] [uB_R_0, uB_R_1, uB_R_2, uB_R_3, uB_R_4, uB_R_5]
      (reluIntList lB_R_5) (reluIntList uB_R_5) = true := rfl
  have step5 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2, lay_3, lay_4]) hIbp_R_5 hLen_R_5 hNeur_R_5 step6
  have step4 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2, lay_3]) hIbp_R_4 hLen_R_4 hNeur_R_4 step5
  have step3 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2]) hIbp_R_3 hLen_R_3 hNeur_R_3 step4
  have step2 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1]) hIbp_R_2 hLen_R_2 hNeur_R_2 step3
  have step1 := checkAllPreactAux_step_mid (p := lay_0) (ps := []) hIbp_R_1 hLen_R_1 hNeur_R_1 step2
  exact checkAllPreactAux_step_first hIbp_R_0 hLo_R_0 hHi_R_0 step1

theorem hTail_R :
    let D_w := pow2Int acasModel.wBits
    let D_a := pow2Int acasCert_R.B_a
    let D_lam := pow2Int acasCert_R.B_lam
    let targetA := targetC.map (· * D_a)
    let (A0, d0, okBw) := backwardOnFwd D_w D_lam (acasCert_R.B_work - acasModel.wBits) xLoR
                            acasModel.layers acasCert_R.lBounds acasCert_R.uBounds acasCert_R.kappas targetA
    let lbCheck := evalLinearMinOnBox A0 d0 xLoR xHi
    (!(acasModel.layers.isEmpty) && (acasModel.wBits ≤ acasCert_R.B_work) && okBw && (A0 == acasCert_R.A_lo) && (d0 == acasCert_R.d_lo) &&
      (acasCert_R.A_lo.length == xLoR.length) && (acasCert_R.lb_int ≤ lbCheck)) = true := by decide

theorem hPos_R : decide (0 < acasCert_R.lb_int + (rhsFloor - epsOnnx)) = true := by decide

theorem acasxu_R_ok : checkBoxCert acasModel xLoR xHi targetC (rhsFloor - epsOnnx) acasCert_R = true := by
  have hLin := checkLinearLBCert_of_parts (m := acasModel) (xLo := xLoR) (xHi := xHi) (targetC := targetC) (cert := acasCert_R) hPre_R hTail_R
  unfold checkBoxCert
  rw [hLin, hPos_R]
  rfl

end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched