# Separating Search from Trust

Replication materials for **Separating Search from Trust: A Certifying Architecture for Sound Neural Network Verification with Exact Integer Checking and Lean 4 Certificates** by Anas Hajbi, Mohammed VI Polytechnic University.

The search stage proposes slopes, branching decisions and candidate counterexamples. A guarded integer checker recomputes bounds. Selected certificates can also be checked in Lean 4. The reported experiments concern compact ReLU networks and bounded discrete-time control problems.

## Start with the saved results

From the repository root, run the following with Python 3.10 or later. The first command needs only the standard library. It reads the saved outputs without rebuilding or changing them. The second adds paired Wilcoxon tests using SciPy.

```sh
python tools/check_results.py
python tools/check_results.py --stats
```

The script joins records by instance, checks completed verdicts against the supplied reference labels, and recomputes selected counts, timing summaries and overlaps. It checks recorded validation flags for SAT witnesses. It does not rerun the solver, reevaluate witnesses or check proof terms.

### ACAS Xu

One sweep of 186 queries used a nominal five-second budget. The integer and FP64 rows below use CPU search. FP64 precomputes the ONNX perturbation allowance outside the timer. The integer run computes it within the timed region. This comparison measures the recorded pipelines and cannot establish equivalent runtime or isolate kernel speed.

| Pipeline | UNSAT | SAT | Unresolved | Solved | Mean recorded seconds | Mean with 5 s per timeout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Guarded integer | 87 | 41 | 58 | 128 | 2.0900 | 2.0739 |
| Outward-rounded FP64 | 84 | 41 | 61 | 125 | 2.4002 | 2.3661 |
| nnenum 1.0.1 | 106 | 42 | 38 | 148 | 1.8002 | 1.4923 |

Every completed verdict agreed with the supplied reference. CPU integer and FP64 solved 122 queries in common. The integer run solved six others and FP64 solved three others. All solved queries in the table finished within five seconds. The recorded means include timeout overruns, including a 62.203 s nnenum timeout on network 5_8, property 1.

### Which results have Lean certificates?

| Result | What is checked |
| --- | --- |
| ACAS Xu | Two root certificates and one two-box certificate in [AcasXuCert](lean_verifier/CertVerifier/Benchmarks/AcasXuCert.lean). The proof build is separate from the timed search. |
| Two-dimensional control | Full partitions for the pendulum, path-tracking and autonomous barrier examples under the encoded model assumptions. |
| Four- and six-dimensional control | C checks the outer partitions. Lean checks local equilibrium regions and selected boundary subtrees. There is no single Lean theorem for either full outer partition. |

See [the branched proof](lean_verifier/CertVerifier/Benchmarks/AcasXuCert/Proof2Branched.lean) for the one-sided perturbation assumption `hPert`. ONNX and VNNLIB translation, the perturbation calculation, the rational-to-real argument and the fidelity of the encoded plant remain external obligations. The proofs concern the encoded mathematical models. Runtime-only checks also rely on the C and Python implementations.

## Recheck the Lean sources

The [toolchain file](lean_verifier/lean-toolchain) selects Lean 4.36.0. Install Lean and Lake via elan. From the repository root, build the committed proof sources before regenerating experiments.

```sh
cd lean_verifier
lake build CertVerifier.Benchmarks.AcasXuCert
lake build
cd ..
```

The first target covers the ACAS examples. The full package includes control, branching and smoke-test modules. The sources contain 60 `#print axioms` directives, including three repeated queries in the ACAS umbrella module. Build logs, theorem statements and assumptions matter more than the number of Lake jobs.

## Rebuild the runtime checks

The experimental setup used Windows 10 x64, Python 3.10.6, MinGW GCC 12.2.0, PyTorch 2.4.1 with CUDA 12.4, SciPy 1.15.3 and Z3 5.4.1. The workstation had an i7-10750H CPU and an RTX 3060 Laptop GPU. The requirements file specifies ranges for several packages. Install a compatible CUDA build of PyTorch for the GPU runs. Python loads local DLLs, and the exporter expects Lake at the default Windows elan location. The logging-only check above is platform independent.

Use a fresh working copy. The experiment and plotting scripts write to tracked paths in `results/`, `lean_verifier/` and `figures/`. In PowerShell with GCC on PATH, Python 3.10 selected and the appropriate environment active, run

```powershell
python -m pip install -r requirements.txt
.\build_kernels.ps1
python test_fast_verifier.py
```

The [integer kernel](fast_int_kernel.c) uses checked signed 128-bit arithmetic and a Python arbitrary-precision fallback for overflow. The [FP64 kernel](outward_fp64_kernel.c) is the directed-rounding baseline. Keep its rounding flags and subnormal checks enabled.

## Locate or rerun each experiment

The ACAS model files, properties and instance list are in [benchmarks/acasxu](benchmarks/acasxu/). Run experiment scripts with `python -u SCRIPT.py` at the repository root. For the ACAS sequence, run the main benchmark, supplemental CPU audit, comparison and branched exporter in the order shown. The main benchmark can regenerate the root proof modules.

| Evidence | Scripts in run order | Records under [results](results/) |
| --- | --- | --- |
| GCC settings and precision | `exp_determinism_audit.py`, `exp_v2_soundness_and_bitwidth_ablation.py` | `exp_determinism_audit.json`, `exp_v2_soundness_40.csv`, `exp_v2_bitwidth_sweep.csv` |
| Differential and perturbation checks | `exp_tcb_fuzz_and_eps_audit.py` | `exp_tcb_fuzz_and_eps_audit.json` |
| ACAS Xu | `exp_v1_acasxu_benchmark.py`, `exp_v1_supplemental_audit.py`, `exp_v1_nnenum_and_groundtruth.py`, `export_acasxu_branched_lean.py` | `exp_v1_acasxu_186.csv`, `exp_v1_supplemental_audit.json`, `exp_v1_external_and_gt.json`, `exp_v1_branched_lean_proof.json` |
| Branching | `exp_v3_fair_bab_ablation.py`, `exp_v3_multiseed_wilcoxon.py` | `exp_v3_multiseed_200.csv`, `exp_v3_multiseed_wilcoxon.json` |
| Control | `exp_c1_pendulum_neural_ctrl.py`, `exp_c2_pathtracking_and_cbf.py`, `exp_c3_cartpole_4d.py`, `exp_c4_quadrotor_6d.py` | `exp_c1_*.json` through `exp_c4_*.json` |
| Z3 comparison | `exp_v4_z3_smt_comparison.py` | `exp_v4_z3_comparison.csv` and `exp_v4_summary.json` |

The comparison script reads the existing [nnenum results](results/exp_v1_nnenum_186.csv). It does not launch nnenum. It requests VNN-COMP 2023 reference labels and can fall back to the [cached labels](results/acasxu_vnncomp_ground_truth_186.csv). The five-second runs are separate from official competition runs.

Run `python generate_paper_figures.py` to redraw the figures. The manuscript's Figures 1 through 6 correspond to figure stems `fig0`, `fig1`, `fig2`, `fig5`, `fig3` and `fig4`, respectively.

## Citation and provenance

- [Zenodo record for all versions](https://doi.org/10.5281/zenodo.25257028)
- [Original version 1.0.0](https://doi.org/10.5281/zenodo.25257029) — archived source snapshot, Lean certificates, and recorded benchmark logs.
- Release `v1.0.1` — adds inverted-root input guards across single-box and batched wrappers, regression tests, venue-neutral documentation, and `tools/check_results.py`. Saved benchmark logs and Lean proof sources are unchanged between releases.

When citing a run, record its exact release or commit and distinguish saved results from new measurements. The repository code is released under the [MIT license](LICENSE). See the original VNN-COMP sources for benchmark and reference data provenance.
