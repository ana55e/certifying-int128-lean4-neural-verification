/-
  CertVerifier/SmokeTest.lean

  End-to-end kernel verification smoke test:
  1. Verifies a sample 2D ReLU MLP box certificate using pure `by decide`.
  2. Verifies a 1-cell coupled Lyapunov certificate `checkCoupledCellCert` using pure `by decide`.
  3. Verifies a 2-leaf dyadic kd-tree cover `checkDyadicTreeCover` using pure `by decide`.
  4. Prints axioms on `theorem_box_cert_sound`, `theorem_coupled_cell_sound`,
     `theorem_dyadic_cover_sound`, and `theorem_cbf_cell_sound` to confirm zero `sorryAx`
     and zero non-standard axioms.
-/

import CertVerifier.Basic
import CertVerifier.Core
import CertVerifier.Lyapunov

namespace CertVerifier.SmokeTest

-- Simple 2 -> 2 -> 1 ReLU network computing `V(x)` with wBits = 2 (D_w = 4)
def smokeMLP : DyadicMLP :=
  { wBits := 2
    layers := [
      { weights := [[4, 0], [0, 4]], biases := [0, 0] },
      { weights := [[4, 4]], biases := [4] }
    ] }

-- Box: x0 in [1, 2] (in scale 2^-4 -> [16, 32]), x1 in [1, 2] -> [16, 32]
--Layer 1 weights [4,0]/4 = [1,0], b=0 -> z0 in [16,32], z1 in [16,32] (always active)
--Layer 2 (4*relu(z0) + 4*relu(z1) + 4)/4 = x0 + x1 + 1 in [3, 5] -> [48, 80] in scale 2^-4.
def smokeCert : LinearLBCert :=
  { B_work := 4
    B_a := 2
    B_lam := 2
    lBounds := [[16, 16]]
    uBounds := [[32, 32]]
    kappas := [[4, 4]]
    A_lo := [4, 4]
    d_lo := 4 * 16  -- 1 * 2^B_a * 2^B_work
    lb_int := 3 * 4 * 16 } -- 3 * 2^(B_a + B_work) = 192

theorem smoke_box_check :
    checkBoxCert smokeMLP [16, 16] [32, 32] [1] 0 smokeCert = true := by decide

theorem smoke_box_sound :
    ∀ (x : List Frac),
      inBoxList x [16, 16] [32, 32] (pow2Int 4) (pow2Int_pos 4) →
      Frac.zero < dotIntFrac [1] (evalMLPQ smokeMLP x) +
        Frac.ofDyadic 0 (pow2Int (2 + 4)) (pow2Int_pos _) :=
  fun x hx => theorem_box_cert_sound smokeMLP [16, 16] [32, 32] [1] 0 smokeCert smoke_box_check x hx

-- Coupled 1-cell Lyapunov certificate: contraction dynamics y = 0.5 * x (B_dyn = 4, A_f = [[8,0],[0,8]], b_f = [0,0], e_f = [0,0])
-- yLo = [8, 8], yHi = [16, 16] in scale 2^-4.
def smokeNegYCert : LinearLBCert :=
  { B_work := 4
    B_a := 2
    B_lam := 2
    lBounds := [[8, 8]]
    uBounds := [[16, 16]]
    kappas := [[4, 4]]
    A_lo := [-4, -4]
    d_lo := -64
    lb_int := -5 * 4 * 16 }

def smokeCoupledCell : CoupledCellCert :=
  { xLo := [16, 16]
    xHi := [32, 32]
    yLo := [8, 8]
    yHi := [16, 16]
    B_dyn := 4
    A_f := [[8, 0], [0, 8]]
    b_f := [0, 0]
    e_f := [0, 0]
    certX := smokeCert
    certNegY := smokeNegYCert
    ctrlCerts := []
    marginInt := 1 }

theorem smoke_coupled_check :
    checkCoupledCellCert smokeMLP [1] none smokeCoupledCell = true := by decide

theorem smoke_coupled_sound :
    ∀ (x y : List Frac),
      inBoxList x [16, 16] [32, 32] (pow2Int 4) (pow2Int_pos 4) →
      DynEnclosed smokeCoupledCell.A_f smokeCoupledCell.b_f smokeCoupledCell.e_f (pow2Int 4) x y →
      dotIntFrac [1] (evalMLPQ smokeMLP y) +
        Frac.ofDyadic 1 (pow2Int (4 + 2 + 4)) (pow2Int_pos _) <
        dotIntFrac [1] (evalMLPQ smokeMLP x) :=
  fun x y hx hd => (theorem_coupled_cell_sound smokeMLP [1] none smokeCoupledCell smoke_coupled_check x y hx hd).2.1

-- 2-leaf dyadic kd-tree cover: left half [0, 16] in eqBall, right half [16, 32] verified cell
def smokeTree : DyadicTree :=
  DyadicTree.split 0 16
    DyadicTree.eqBall
    (DyadicTree.leaf smokeCoupledCell)

theorem smoke_tree_check :
    checkDyadicTreeCover smokeMLP [1] none 4 2 [0, 16] [16, 32] 999 [0, 16] [32, 32] smokeTree = true := by
  decide

-- =========================================================================
-- 1. SplitBaBTree smoke test (`splitNeuron` + `infeasible` leaf)
-- =========================================================================

def smokeSplitMLP : DyadicMLP :=
  { wBits := 2
    layers := [
      { weights := [[4, 0], [0, 4]], biases := [-4, 4] },
      { weights := [[4, 4]], biases := [0] }
    ] }

def smokeSplitNegLeaf : SplitBoxCert :=
  { infeasible := false
    infLayer := 0
    infNeuron := 0
    B_work := 2
    B_a := 2
    B_lam := 2
    splits := [[0, -1]]
    lBounds := [[-12, 2]]
    uBounds := [[-8, 8]]
    kappas := [[0, 4]]
    betas := [[0, 0]]
    A_lo := [0, 4]
    d_lo := 16
    lb_int := 8 }

def smokeSplitPosInfLeaf : SplitBoxCert :=
  { infeasible := true
    infLayer := 0
    infNeuron := 0
    B_work := 2
    B_a := 2
    B_lam := 2
    splits := [[1, -1]]
    lBounds := []
    uBounds := []
    kappas := []
    betas := []
    A_lo := []
    d_lo := 0
    lb_int := 0 }

def smokeSplitTree : SplitBaBTree :=
  SplitBaBTree.splitNeuron 0 0
    (SplitBaBTree.leaf smokeSplitNegLeaf)
    (SplitBaBTree.leaf smokeSplitPosInfLeaf)

theorem smoke_split_bab_check :
    checkSplitBaBTree smokeSplitMLP [-8, -2] [-4, 4] [1] 0 2 2 2 (initSplits smokeSplitMLP.layers) smokeSplitTree = true := by
  decide

theorem smoke_split_bab_sound :
    ∀ (x : List Frac),
      inBoxList x [-8, -2] [-4, 4] (pow2Int 2) (pow2Int_pos 2) →
      Frac.zero < dotIntFrac [1] (evalMLPQ smokeSplitMLP x) +
        Frac.ofDyadic 0 (pow2Int (2 + 2)) (pow2Int_pos _) :=
  fun x hx => theorem_split_bab_tree_sound smokeSplitMLP [-8, -2] [-4, 4] [1] 0 2 2 2 smokeSplitTree (by decide) smoke_split_bab_check x hx

-- =========================================================================
-- 2. checkDynTrace smoke test (all 7 PlantOp constructors + auxBits = 8 check)
-- =========================================================================

def smokeCtrlMLP : DyadicMLP :=
  { wBits := 2
    layers := [
      { weights := [[4, 0], [0, 4]], biases := [0, 0] },
      { weights := [[4, 4]], biases := [0] }
    ] }

def smokeDynCtrlCerts : List (List Int × LinearLBCert × LinearLBCert) :=
  [ ( [1],
      { B_work := 2, B_a := 2, B_lam := 2, lBounds := [[0, 4]], uBounds := [[1, 5]], kappas := [[4, 4]], A_lo := [4, 4], d_lo := 0, lb_int := 16 },
      { B_work := 2, B_a := 2, B_lam := 2, lBounds := [[0, 4]], uBounds := [[1, 5]], kappas := [[4, 4]], A_lo := [-4, -4], d_lo := 0, lb_int := -24 } ) ]

def smokeAllOpsProg : PlantProgram :=
  { ops := [
      PlantOp.state 0,
      PlantOp.state 1,
      PlantOp.ctrl 0,
      PlantOp.linComb 2 [(1, 0), (1, 1)] 1,
      PlantOp.sinStep 0,
      PlantOp.cosStep 0,
      PlantOp.mulStep 0 1,
      PlantOp.invStep 1
    ]
    outRegs := [0, 1, 2, 3, 4, 5, 6, 7] }

def smokeAllOpsTrace : List TraceStep :=
  [ { form := { coeffs := [4, 0], const := 0, err := 0 } }
  , { form := { coeffs := [0, 4], const := 0, err := 0 } }
  , { form := { coeffs := [4, 4], const := 0, err := 0 }, auxA := 0 }
  , { form := { coeffs := [2, 2], const := 2, err := 0 } }
  , { form := { coeffs := [4, 0], const := 0, err := 1 }, auxA := 0, auxB := 1, auxBits := 2 }
  , { form := { coeffs := [0, 0], const := 4, err := 1 }, auxA := 0, auxB := 1, auxBits := 2 }
  , { form := { coeffs := [4, 0], const := 0, err := 1 }, auxA := 0, auxB := 4 }
  , { form := { coeffs := [0, -3], const := 7, err := 1 } } ]

def smokeAllOpsA : List (List Int) :=
  [[4, 0], [0, 4], [4, 4], [2, 2], [4, 0], [0, 0], [4, 0], [0, -3]]
def smokeAllOpsB : List Int := [0, 0, 0, 2, 0, 4, 0, 7]
def smokeAllOpsE : List Int := [0, 0, 0, 0, 1, 1, 1, 1]

theorem smoke_dyn_all_ops_check :
    checkDynTrace smokeAllOpsProg 2 2 [0, 4] [1, 5] smokeDynCtrlCerts smokeAllOpsTrace smokeAllOpsA smokeAllOpsB smokeAllOpsE = true := by
  decide

-- Test auxBits = 8 Taylor trig numerator/denominator speed in `by decide`
def smokeTrig8Prog : PlantProgram :=
  { ops := [PlantOp.state 0, PlantOp.sinStep 0, PlantOp.cosStep 0]
    outRegs := [1, 2] }

def smokeTrig8Trace : List TraceStep :=
  [ { form := { coeffs := [4, 0], const := 0, err := 0 } }
  , { form := { coeffs := [4, 0], const := 0, err := 1 }, auxA := 0, auxB := 64, auxBits := 8 }
  , { form := { coeffs := [0, 0], const := 4, err := 1 }, auxA := 0, auxB := 64, auxBits := 8 } ]

theorem smoke_dyn_trig8_check :
    checkDynTrace smokeTrig8Prog 2 2 [0, 4] [1, 5] [] smokeTrig8Trace [[4, 0], [0, 0]] [0, 4] [1, 1] = true := by
  decide

theorem smoke_dyn_trace_sound :
    ∀ (oracle : TrigOracle) (x : List Frac),
      inBoxList x [0, 4] [1, 5] (pow2Int 2) (pow2Int_pos 2) →
      CtrlCertsSound (some smokeCtrlMLP) x smokeDynCtrlCerts →
      DynEnclosed smokeAllOpsA smokeAllOpsB smokeAllOpsE (pow2Int 2) x
        (evalPlantProgram smokeAllOpsProg oracle (some smokeCtrlMLP) x) :=
  fun oracle x hx hCtrl =>
    theorem_dyn_trace_sound smokeAllOpsProg 2 2 [0, 4] [1, 5] smokeDynCtrlCerts smokeAllOpsTrace
      smokeAllOpsA smokeAllOpsB smokeAllOpsE smoke_dyn_all_ops_check oracle (some smokeCtrlMLP) x hx hCtrl

-- =========================================================================
-- 3. checkROACover smoke test (VerifiedDyadicTree + EqBallTree + DynTrace)
-- =========================================================================

def smokeROAV : DyadicMLP :=
  { wBits := 2
    layers := [
      { weights := [[4, 0], [0, 4]], biases := [0, 0] },
      { weights := [[4, 4]], biases := [0] }
    ] }

def smokeROAProg : PlantProgram :=
  { ops := [
      PlantOp.state 0,
      PlantOp.state 1,
      PlantOp.linComb 2 [(1, 0)] 0,
      PlantOp.linComb 2 [(1, 1)] 0
    ]
    outRegs := [2, 3] }

def smokeROATrace : List TraceStep :=
  [ { form := { coeffs := [4, 0], const := 0, err := 0 } }
  , { form := { coeffs := [0, 4], const := 0, err := 0 } }
  , { form := { coeffs := [2, 0], const := 0, err := 0 } }
  , { form := { coeffs := [0, 2], const := 0, err := 0 } } ]

def smokeROACellRight : VerifiedCoupledCellCert :=
  { base := {
      xLo := [4, 0], xHi := [8, 8], yLo := [2, 0], yHi := [4, 4], B_dyn := 2,
      A_f := [[2, 0], [0, 2]], b_f := [0, 0], e_f := [0, 0],
      certX := { B_work := 2, B_a := 2, B_lam := 2, lBounds := [[4, 0]], uBounds := [[8, 8]], kappas := [[4, 4]], A_lo := [4, 4], d_lo := 0, lb_int := 16 },
      certNegY := { B_work := 2, B_a := 2, B_lam := 2, lBounds := [[2, 0]], uBounds := [[4, 4]], kappas := [[4, 4]], A_lo := [-4, -4], d_lo := 0, lb_int := -32 },
      ctrlCerts := [], marginInt := 1 }
    dynTrace := smokeROATrace }

def smokeROACellTop : VerifiedCoupledCellCert :=
  { base := {
      xLo := [0, 4], xHi := [4, 8], yLo := [0, 2], yHi := [2, 4], B_dyn := 2,
      A_f := [[2, 0], [0, 2]], b_f := [0, 0], e_f := [0, 0],
      certX := { B_work := 2, B_a := 2, B_lam := 2, lBounds := [[0, 4]], uBounds := [[4, 8]], kappas := [[4, 4]], A_lo := [4, 4], d_lo := 0, lb_int := 16 },
      certNegY := { B_work := 2, B_a := 2, B_lam := 2, lBounds := [[0, 2]], uBounds := [[2, 4]], kappas := [[4, 4]], A_lo := [-4, -4], d_lo := 0, lb_int := -24 },
      ctrlCerts := [], marginInt := 1 }
    dynTrace := smokeROATrace }

def smokeROATree : VerifiedDyadicTree :=
  VerifiedDyadicTree.split 0 4
    (VerifiedDyadicTree.split 1 4
      VerifiedDyadicTree.eqBall
      (VerifiedDyadicTree.leaf smokeROACellTop))
    (VerifiedDyadicTree.leaf smokeROACellRight)

def smokeEqBallTree : EqBallTree :=
  EqBallTree.leaf
    { xLo := [0, 0], xHi := [4, 4], yLo := [0, 0], yHi := [2, 2],
      B_work := 2, B_a := 2, B_dyn := 2,
      A_f := [[2, 0], [0, 2]], b_f := [0, 0], e_f := [0, 0],
      ctrlCerts := [], dynTrace := smokeROATrace,
      certNegY := { B_work := 2, B_a := 2, B_lam := 2, lBounds := [[0, 0]], uBounds := [[2, 2]], kappas := [[4, 4]], A_lo := [-4, -4], d_lo := 0, lb_int := -16 } }

theorem smoke_roa_cover_check :
    checkROACover smokeROAV [1] none smokeROAProg 2 2 [0, 0] [4, 4] [0, 0] [8, 8] 17 smokeROATree smokeEqBallTree = true := by
  decide

theorem smoke_roa_cover_sound :
    ∀ (oracle : TrigOracle) (x : List Frac),
      inBoxList x [0, 0] [8, 8] (pow2Int 2) (pow2Int_pos 2) →
      dotIntFrac [1] (evalMLPQ smokeROAV x) ≤ Frac.ofDyadic 17 (pow2Int (2 + 2)) (pow2Int_pos _) →
      let y := evalPlantProgram smokeROAProg oracle none x
      inBoxList y [0, 0] [8, 8] (pow2Int 2) (pow2Int_pos 2) ∧
      dotIntFrac [1] (evalMLPQ smokeROAV y) < Frac.ofDyadic 17 (pow2Int (2 + 2)) (pow2Int_pos _) :=
  fun oracle x hxDom hxROA =>
    let h := theorem_roa_forward_invariant smokeROAV [1] none smokeROAProg 2 2 [0, 0] [4, 4] [0, 0] [8, 8] 17
      smokeROATree smokeEqBallTree smoke_roa_cover_check oracle x hxDom hxROA
    ⟨h.1, h.2.1⟩

-- =========================================================================
-- 4. checkCBFFullSafety smoke test (insideObs + outsideBall + DynTrace)
-- =========================================================================

def smokeCBFMLP : DyadicMLP :=
  { wBits := 2
    layers := [
      { weights := [[4, 0], [0, 4]], biases := [0, 0] },
      { weights := [[4, 0]], biases := [-6] }
    ] }

def smokeCBFProg : PlantProgram :=
  { ops := [
      PlantOp.state 0,
      PlantOp.state 1,
      PlantOp.linComb 2 [(1, 0)] 4,
      PlantOp.linComb 2 [(1, 1)] 4
    ]
    outRegs := [2, 3] }

def smokeCBFTrace : List TraceStep :=
  [ { form := { coeffs := [4, 0], const := 0, err := 0 } }
  , { form := { coeffs := [0, 4], const := 0, err := 0 } }
  , { form := { coeffs := [2, 0], const := 8, err := 0 } }
  , { form := { coeffs := [0, 2], const := 8, err := 0 } } ]

def smokeCBFCertNeg : LinearLBCert :=
  { B_work := 2, B_a := 2, B_lam := 2, lBounds := [[0, 0]], uBounds := [[4, 16]], kappas := [[4, 4]], A_lo := [-4, 0], d_lo := 24, lb_int := 8 }

def smokeCBFSafeLeaf : VerifiedCBFCellCert :=
  { base := {
      xLo := [4, 0], xHi := [16, 16], yLo := [10, 8], yHi := [16, 16], B_dyn := 2,
      A_f := [[2, 0], [0, 2]], b_f := [8, 8], e_f := [0, 0],
      certNegHiX := { B_work := 2, B_a := 2, B_lam := 2, lBounds := [[4, 0]], uBounds := [[16, 16]], kappas := [[4, 4]], A_lo := [-4, 0], d_lo := 24, lb_int := -40 },
      certLoY := { B_work := 2, B_a := 2, B_lam := 2, lBounds := [[10, 8]], uBounds := [[16, 16]], kappas := [[4, 4]], A_lo := [4, 0], d_lo := -24, lb_int := 16 },
      oneMinusAlphaNum := 1, B_alpha := 1 },
    ctrlCerts := [], dynTrace := smokeCBFTrace }

def smokeCBFTree : DyadicCBFTree :=
  DyadicCBFTree.split 0 4
    (DyadicCBFTree.outsideSafe smokeCBFCertNeg)
    (DyadicCBFTree.leaf smokeCBFSafeLeaf)

def smokeObsTree : DyadicObsTree :=
  DyadicObsTree.split 0 4
    (DyadicObsTree.insideObs smokeCBFCertNeg)
    DyadicObsTree.outsideBall

theorem smoke_cbf_full_check :
    checkCBFFullSafety smokeCBFMLP [1] none smokeCBFProg 2 [0, 0] [16, 16] [(0, 0), (1, 0)] 1 2 smokeCBFTree smokeObsTree = true := by
  decide

theorem smoke_cbf_full_sound :
    ∀ (oracle : TrigOracle) (x : List Frac),
      inBoxList x [0, 0] [16, 16] (pow2Int 2) (pow2Int_pos 2) →
      Frac.zero ≤ dotIntFrac [1] (evalMLPQ smokeCBFMLP x) →
      ¬ inBallObs x [(0, 0), (1, 0)] 1 2 ∧
      (let y := evalPlantProgram smokeCBFProg oracle none x
       inBoxList y [0, 0] [16, 16] (pow2Int 2) (pow2Int_pos 2) ∧
       Frac.zero ≤ dotIntFrac [1] (evalMLPQ smokeCBFMLP y)) :=
  fun oracle x hxDom hxSafe =>
    theorem_cbf_cover_sound smokeCBFMLP [1] none smokeCBFProg 2 [0, 0] [16, 16] [(0, 0), (1, 0)] 1 2
      smokeCBFTree smokeObsTree smoke_cbf_full_check oracle x hxDom hxSafe

#print axioms theorem_linear_lb_sound
#print axioms theorem_box_cert_sound
#print axioms theorem_perturbed_mlp_sound
#print axioms theorem_input_split_perturbed_sound
#print axioms theorem_split_bab_tree_sound
#print axioms theorem_dyn_trace_sound
#print axioms theorem_verified_coupled_cell_sound
#print axioms theorem_roa_forward_invariant
#print axioms theorem_cbf_cover_sound
#print axioms CertVerifier.trigOracle_nonempty
#print axioms CertVerifier.theorem_cell_subtree_sound
#print axioms CertVerifier.checkROAPoint_sound
#print axioms CertVerifier.checkCBFSafePoint_sound

end CertVerifier.SmokeTest
