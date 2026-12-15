# Certifying Neural Network Verification and Discrete-Time Control (`__int128` + Lean 4.36.0)

This repository implements a three-stage certifying verification pipeline that decouples **untrusted Stage-1 floating-point optimization** (CPU/GPU $\alpha,\beta$-CROWN slopes, PGD primal search, HiGHS LP duals) from a **guarded Stage-2 exact C `__int128` verifier kernel** (`fast_int_kernel.c` with Python `BigInt` fallback `fast_verifier._exact_int_verify_py_beta` and `FE_UPWARD` `outward_fp64_kernel.c` parity baseline) and a **standalone zero-Mathlib Stage-3 Lean `v4.36.0` proof checker** (`lean_verifier/CertVerifier/`).

## Repository Layout

- `fast_int_kernel.c` — Overflow-checked signed 128-bit integer verifier kernel (`RC_OVERFLOW = -2`, `RC_OOM = -3`, `RC_INFEASIBLE = 1`).
- `outward_fp64_kernel.c` — Single-mode IEEE-754 `FE_UPWARD` outward-rounded FP64 parity baseline with FTZ/DAZ subnormal and `RC_OOM` guards.
- `fast_verifier.py` — PyTorch CROWN/BaB search, ctypes wrappers, exact `Fraction` VNNLIB parser, analytic ONNX weight-perturbation (`eps_onnx`) bound, and `eval_onnx_exact_rational`.
- `verifier_core.py`, `control_train_utils.py` — Arbitrary-precision Python reference verifier, modal polyhedral partitioning, BFS `CellSubtree` refinement, and Lean certificate exporter.
- `build_kernels.ps1`, `requirements.txt`, `test_fast_verifier.py` — Reproducible C kernel build script, Python dependencies, and 8-part regression suite (`8/8`).
- `exp_v1_acasxu_benchmark.py`, `exp_v1_supplemental_audit.py`, `exp_v1_nnenum_and_groundtruth.py`, `export_acasxu_branched_lean.py` — 186-instance VNN-COMP ACAS Xu parity benchmark, official VNN-COMP 2023 ground-truth scoring (`139` UNSAT + `47` SAT, `0` errors), single-process external `nnenum 1.0.1` (`148/186`) comparison, stage profiling, CPU$\to\texttt{\_\_int128}$ (`128/186`), exact-rational SAT validation, and `2` root-level plus `1` root-unprovable branched 2-box `6x50` Lean proof exports (`AcasXuCert`).
- `exp_v2_soundness_and_bitwidth_ablation.py`, `exp_determinism_audit.py`, `exp_tcb_fuzz_and_eps_audit.py` — Constructive shared-$\alpha_{64}$ floating-point exploit stress test (`0/35`), bit-width scaling, GCC flag/FMA determinism audit, `10,000`-case C-vs-Python differential fuzzer + `200`-case forced `RC_OVERFLOW` fallback tests (`0` mismatches), independent `Fraction` `eps_onnx` cross-check (`185` boxes, `0` underestimates), TCB LOC/cert-size inventory, and `403.3 MB` peak RSS measurement.
- `exp_v3_fair_bab_ablation.py`, `exp_v3_multiseed_wilcoxon.py`, `exp_v4_z3_smt_comparison.py` — Single-seed 40-MLP + 5-seed 200-MLP Wilcoxon ReLU BaB ablations (`SplitBaBCert` export); exact `z3.Q` SMT sanity-check & checking-overhead comparison against `Z3 5.4.1`.
- `exp_c1_pendulum_neural_ctrl.py` .. `exp_c4_quadrotor_6d.py` — Closed-loop 2D Pendulum, 2D Dubins + 2D Autonomous Hopf Neural Barrier (`optCtrl := none`), and high-dimensional 4D CartPole / 6D PVTOL C-verifier scalability stress tests with local `EqBallTree` + `CellSubtree` Lean boundary refinement.
- `lean_verifier/` — Zero-Mathlib Lean `v4.36.0` package (`606` build jobs, `57` distinct audited theorems via `60` `#print axioms` checks on standard axioms only, zero `sorryAx`, zero `native_decide`).
- `generate_paper_figures.py` — Generates vector PDF and 300-DPI PNG figures in `figures/`.
- `jss_submission/` — Primary **Journal of Systems and Software (`JSS`, Elsevier)** LaTeX submission bundle (`main.tex`, `references.bib`, `highlights.txt`, `cover_letter.txt`, `figures/`). (`jsa_submission/` retained as prior backup.)

## Build & Reproduction Steps (Windows 10, Python 3.10, MinGW GCC 12+, Lean v4.36.0)

```powershell
# 1. Install Python packages
py -3.10 -m pip install -r requirements.txt

# 2. Build Stage-2 C DLLs cleanly
powershell -ExecutionPolicy Bypass -File .\build_kernels.ps1

# 3. Run core regression tests (8/8)
py -3.10 test_fast_verifier.py

# 4. Run compiler/FMA determinism and verification experiments
py -3.10 -u exp_determinism_audit.py
py -3.10 -u exp_tcb_fuzz_and_eps_audit.py
py -3.10 -u exp_v2_soundness_and_bitwidth_ablation.py
py -3.10 -u exp_v3_fair_bab_ablation.py
py -3.10 -u exp_v3_multiseed_wilcoxon.py
py -3.10 -u exp_v1_acasxu_benchmark.py
py -3.10 -u exp_v1_supplemental_audit.py
py -3.10 -u exp_v1_nnenum_and_groundtruth.py
py -3.10 -u export_acasxu_branched_lean.py
py -3.10 -u exp_v4_z3_smt_comparison.py
py -3.10 -u exp_c1_pendulum_neural_ctrl.py
py -3.10 -u exp_c2_pathtracking_and_cbf.py
py -3.10 -u exp_c3_cartpole_4d.py
py -3.10 -u exp_c4_quadrotor_6d.py

# 5. Generate vector PDF & 300-DPI PNG figures
py -3.10 generate_paper_figures.py

# 6. Build and verify all 57 Lean 4.36.0 theorems (606 jobs)
Set-Location lean_verifier
& "$env:USERPROFILE\.elan\bin\lake.exe" build
```

Note on C `__int128` portability: `__int128` compiles natively under 64-bit GCC/Clang (`x86_64` / `aarch64`), whereas MSVC and 32-bit ILP32 targets require 64-bit limb emulation or Python `BigInt` fallback.
