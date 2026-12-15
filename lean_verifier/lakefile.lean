import Lake
open Lake DSL

package «cert_verifier» where
  version := v!"0.1.0"

@[default_target]
lean_lib «CertVerifier» where
  roots := #[`CertVerifier]
  globs := #[.submodules `CertVerifier]
