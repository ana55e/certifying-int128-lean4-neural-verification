/- Top-Level Branched 2-Box ONNX-Perturbed Proof (ACASXU_run2a_5_5_batch_2000.onnx | prop_4.vnnlib) -/
import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_Model
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_L
import CertVerifier.Benchmarks.AcasXuCert.Proof2Branched_R

namespace CertVerifier.Benchmarks.AcasXuCert.Proof2Branched
open CertVerifier

theorem hBw : acasCert_R.B_work = acasCert_L.B_work := rfl
theorem hBa : acasCert_R.B_a = acasCert_L.B_a := rfl

theorem acasxu_branched_perturbed_sound (fOrig : List Frac → List Frac)
    (x : List Frac) (hx : inBoxList x xLo xHi (pow2Int 30) (pow2Int_pos 30))
    (hPert : -Frac.ofDyadic epsOnnx (pow2Int (24 + 30)) (pow2Int_pos _) ≤
             dotIntFrac targetC (fOrig x) - dotIntFrac targetC (evalMLPQ acasModel x)) :
    Frac.zero < dotIntFrac targetC (fOrig x) +
      Frac.ofDyadic rhsFloor (pow2Int (24 + 30)) (pow2Int_pos _) :=
  theorem_input_split_perturbed_sound acasModel xLo xHi targetC rhsFloor epsOnnx
    splitDim splitMid acasCert_L acasCert_R hBw hBa acasxu_L_ok acasxu_R_ok
    fOrig x hx hPert

#print axioms acasxu_branched_perturbed_sound
end CertVerifier.Benchmarks.AcasXuCert.Proof2Branched