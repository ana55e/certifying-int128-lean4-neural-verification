# ACAS Xu inputs

Each row of [the instance list](acasxu_instances.csv) names an ONNX network and a VNNLIB property, followed by the benchmark time limit. Several rows can use the same network. Use both filenames when joining the 186 queries to [the saved results](../../results/).

The [download script](../../download_acasxu.py) retrieves missing inputs from the [VNN-COMP 2021 benchmark](https://github.com/VNN-COMP/vnncomp2021/tree/main/benchmarks/acasxu). The reported five-second experiment uses its own budget.
