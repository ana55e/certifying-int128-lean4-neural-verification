/- Top-Level Full-Domain ONNX-Perturbed Proof #0 (ACASXU_run2a_1_6_batch_2000.onnx | prop_3.vnnlib) -/
import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof0_Common
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L1
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L2
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L3
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L4
import CertVerifier.Benchmarks.AcasXuCert.Proof0_L5

set_option maxHeartbeats 0
set_option maxRecDepth 100000

namespace CertVerifier.Benchmarks.AcasXuCert.Proof0
open CertVerifier

theorem hIbp_0 :
    ibpLayerCheck lay_0.weights lay_0.biases (pow2Int 24) (30 - 24) xLo xHi = (ibpL_0, ibpU_0, true) := by decide
theorem hLo_0 : listsLeBool lB_0 ibpL_0 = true := by decide
theorem hHi_0 : listsLeBool ibpU_0 uB_0 = true := by decide

theorem hPre : checkAllPreactAux acasModel.wBits acasCert.B_work acasCert.B_a acasCert.B_lam xLo xHi
    acasModel.layers acasCert.lBounds acasCert.uBounds [] [] [] xLo xHi = true := by
  have step6 : checkAllPreactAux 24 30 24 16 xLo xHi [lay_6] [] []
      [lay_0, lay_1, lay_2, lay_3, lay_4, lay_5] [lB_0, lB_1, lB_2, lB_3, lB_4, lB_5] [uB_0, uB_1, uB_2, uB_3, uB_4, uB_5]
      (reluIntList lB_5) (reluIntList uB_5) = true := rfl
  have step5 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2, lay_3, lay_4]) hIbp_5 hLen_5 hNeur_5 step6
  have step4 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2, lay_3]) hIbp_4 hLen_4 hNeur_4 step5
  have step3 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1, lay_2]) hIbp_3 hLen_3 hNeur_3 step4
  have step2 := checkAllPreactAux_step_mid (p := lay_0) (ps := [lay_1]) hIbp_2 hLen_2 hNeur_2 step3
  have step1 := checkAllPreactAux_step_mid (p := lay_0) (ps := []) hIbp_1 hLen_1 hNeur_1 step2
  exact checkAllPreactAux_step_first hIbp_0 hLo_0 hHi_0 step1

theorem hTail :
    let D_w := pow2Int acasModel.wBits
    let D_a := pow2Int acasCert.B_a
    let D_lam := pow2Int acasCert.B_lam
    let targetA := targetC.map (· * D_a)
    let (A0, d0, okBw) := backwardOnFwd D_w D_lam (acasCert.B_work - acasModel.wBits) xLo
                            acasModel.layers acasCert.lBounds acasCert.uBounds acasCert.kappas targetA
    let lbCheck := evalLinearMinOnBox A0 d0 xLo xHi
    (!(acasModel.layers.isEmpty) && (acasModel.wBits ≤ acasCert.B_work) && okBw && (A0 == acasCert.A_lo) && (d0 == acasCert.d_lo) &&
      (acasCert.A_lo.length == xLo.length) && (acasCert.lb_int ≤ lbCheck)) = true := by decide

theorem hPos : decide (0 < acasCert.lb_int + (rhsFloor - epsOnnx)) = true := by decide

theorem acasxu_ok : checkBoxCert acasModel xLo xHi targetC (rhsFloor - epsOnnx) acasCert = true := by
  have hLin := checkLinearLBCert_of_parts (m := acasModel) (xLo := xLo) (xHi := xHi) (targetC := targetC) (cert := acasCert) hPre hTail
  unfold checkBoxCert
  rw [hLin, hPos]
  rfl

theorem acasxu_perturbed_sound (fOrig : List Frac → List Frac)
    (x : List Frac) (hx : inBoxList x xLo xHi (pow2Int 30) (pow2Int_pos 30))
    (hPert : -Frac.ofDyadic epsOnnx (pow2Int (24 + 30)) (pow2Int_pos _) ≤
             dotIntFrac targetC (fOrig x) - dotIntFrac targetC (evalMLPQ acasModel x)) :
    Frac.zero < dotIntFrac targetC (fOrig x) +
      Frac.ofDyadic rhsFloor (pow2Int (24 + 30)) (pow2Int_pos _) :=
  theorem_perturbed_mlp_sound acasModel xLo xHi targetC rhsFloor epsOnnx acasCert acasxu_ok fOrig x hx hPert

#print axioms acasxu_perturbed_sound
end CertVerifier.Benchmarks.AcasXuCert.Proof0