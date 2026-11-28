# include/ -- headers shared by the programs of this repository

| file | used by | what |
|---|---|---|
| `gf2_trin_sqr.cuh` | irred (irred_gpu), tsfactor (tsfactor_gpu) | GPU squaring modulo x^r + x^s + 1: tsfactor's original fused kernel and the wide kernels k2/k4/k8 (round 12 / irred 0.23) |
| `cuda_emul.h` | coarse_sieve, tsfactor, irred | the CUDA emulation: kernels run as loops on the CPU, for testing without a GPU |

Each subproject's Makefile points at this directory (`../include` or
`../../include`), so build from a full clone of the repository.
