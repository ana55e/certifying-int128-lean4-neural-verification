/- Child L Top-Level Certificate Check for Proof2Branched -/
import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_Model
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_Common
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L1
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L2
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L3
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L4
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L_L5

set_option maxHeartbeats 0
set_option maxRecDepth 100000

namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched
open CertVerifier

theorem hIbp_L_0 :
    ibpLayerCheck lay_0.weights lay_0.biases (pow2Int 24) (30 - 24) xLo xHiL = (ibpL_L_0, ibpU_L_0, true) := by decide
theorem hLo_L_0 : listsLeBool lB_L_0 ibpL_L_0 = true := by decide
theorem hHi_L_0 : listsLeBool ibpU_L_0 uB_L_0 = true := by decide

theorem hPre_L : checkAllPreactAux acasModel.wBits acasCert_L.B_work acasCert_L.B_a acasCert_L.B_lam xLo xHiL
    acasModel.layers acasCert_L.lBounds acasCert_L.uBounds [] [] [] xLo xHiL = true := by
  have step6 : checkAllPreactAux 24 30 24 16 xLo xHiL [lay_6] [] []
      [lay_0, lay_1, lay_2, lay_3, lay_4, lay_5] [lB_L_0, lB_L_1, lB_L_2, lB_L_3, lB_L_4, lB_L_5] [uB_L_0, uB_L_1, uB_L_2, uB_L_3, uB_L_4, uB_L_5]
      (reluIntList lB_L_5) (reluIntList uB_L_5) = true := rfl
  have step5 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2, lay_3, lay_4]) hIbp_L_5 hLen_L_5 hNeur_L_5 step6
  have step4 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2, lay_3]) hIbp_L_4 hLen_L_4 hNeur_L_4 step5
  have step3 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2]) hIbp_L_3 hLen_L_3 hNeur_L_3 step4
  have step2 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1]) hIbp_L_2 hLen_L_2 hNeur_L_2 step3
  have step1 := checkAllPreactAux_step_mid (p := lay_0) (ps := []) hIbp_L_1 hLen_L_1 hNeur_L_1 step2
  exact checkAllPreactAux_step_first hIbp_L_0 hLo_L_0 hHi_L_0 step1

theorem hTail_L :
    let D_w := pow2Int acasModel.wBits
    let D_a := pow2Int acasCert_L.B_a
    let D_lam := pow2Int acasCert_L.B_lam
    let targetA := targetC.map (· * D_a)
    let (A0, d0, okBw) := backwardOnFwd D_w D_lam (acasCert_L.B_work - acasModel.wBits) xLo
                            acasModel.layers acasCert_L.lBounds acasCert_L.uBounds acasCert_L.kappas targetA
    let lbCheck := evalLinearMinOnBox A0 d0 xLo xHiL
    (!(acasModel.layers.isEmpty) && (acasModel.wBits ≤ acasCert_L.B_work) && okBw && (A0 == acasCert_L.A_lo) && (d0 == acasCert_L.d_lo) &&
      (acasCert_L.A_lo.length == xLo.length) && (acasCert_L.lb_int ≤ lbCheck)) = true := by decide

theorem hPos_L : decide (0 < acasCert_L.lb_int + (rhsFloor - epsOnnx)) = true := by decide

theorem acasxu_L_ok : checkBoxCert acasModel xLo xHiL targetC (rhsFloor - epsOnnx) acasCert_L = true := by
  have hLin := checkLinearLBCert_of_parts (m := acasModel) (xLo := xLo) (xHi := xHiL) (targetC := targetC) (cert := acasCert_L) hPre_L hTail_L
  unfold checkBoxCert
  rw [hLin, hPos_L]
  rfl

end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched