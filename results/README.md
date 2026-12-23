# Reading the saved results

Run `python tools/check_results.py` from the repository root to check the saved records without running the solvers. The [checker](../tools/check_results.py) reads existing files. To preserve these records when rerunning experiments, use a separate working copy.

| Question | Records |
| --- | --- |
| Which ACAS Xu cases did each pipeline solve? | [CPU integer](exp_v1_supplemental_audit.json), [FP64](exp_v1_acasxu_186.csv), [nnenum](exp_v1_nnenum_186.csv) |
| What were the reference verdicts? | [Reference labels](acasxu_vnncomp_ground_truth_186.csv) |
| Where is the branched proof log? | [Lean export and build](exp_v1_branched_lean_proof.json) |
| How did the branching rules compare? | [Paired observations](exp_v3_multiseed_200.csv), [statistical summary](exp_v3_multiseed_wilcoxon.json) |
