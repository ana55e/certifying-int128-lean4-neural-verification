# Build script for Stage-2 C verifier kernels (MinGW GCC 12+)
# After building with .\build_kernels.ps1, run python test_fast_verifier.py
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

Write-Host "Building fast_int_kernel.dll (-O3)..."
gcc -O3 -shared -static-libgcc fast_int_kernel.c -o fast_int_kernel.dll
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Building outward_fp64_kernel.dll (-O2 -frounding-math -fno-fast-math)..."
gcc -O2 -frounding-math -fno-fast-math -shared -static-libgcc outward_fp64_kernel.c -o outward_fp64_kernel.dll -lm
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "BOTH KERNEL DLLS BUILT CLEANLY."
