# Checking the saved certificates

Use the Lean version in [lean-toolchain](lean-toolchain). From this directory, run `lake build CertVerifier.Benchmarks.AcasXuCert` to check the [three ACAS Xu examples](CertVerifier/Benchmarks/AcasXuCert.lean). Run `lake build` for the full package.

The [branched proof](CertVerifier/Benchmarks/AcasXuCert/Proof2Branched.lean) combines two input boxes. Its statement includes the perturbation assumption `hPert`. The [other benchmark modules](CertVerifier/Benchmarks/) cover activation splits and control examples.
