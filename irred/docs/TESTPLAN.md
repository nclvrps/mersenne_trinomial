# irred 0.24 — what to run on the real machine (round 5)

A small round. The changes:
* **The CPU build is renamed** `irred_cpu`, and its variants
  `irred_cpu_generic` and `irred_cpu_asan`. The GPU build stays `irred_gpu`.
* **The squaring kernels moved** to the repository's top-level
  `include/gf2_trin_sqr.cuh`, which tsfactor_gpu now shares. Their two
  rare terms are masked, so the words after a polynomial no longer have to
  be zero. irred still zeroes them.
* **Check failures provoked on purpose say so.** The selftest's six "ERROR
  CHECK FAILED" lines now read "a fault injected on purpose (--selftest or
  --ec-fault): expected".
* **`make gputest` samples the fault sweeps**: every 29th fault, about
  10 minutes instead of hours. `SWEEP_STEP=1` runs all of them. The stray
  `cd` is fixed properly: the script returns to its directory before
  deleting the scratch one.
* **The unused `g_dev` is removed**, which removes the warning.

Everything below runs in `irred/` of the repository. Build from a full
clone: the Makefile uses `../include`.

## 1. Build and selftests (a few minutes)

    cd irred
    rm -f build/irred build/irred_generic build/irred_asan   # the old names
    make
    make selftest        # eight lines "selftest passed"
    build/irred_gpu --selftest | grep -E 'GPU|kernel|passed|FAILED'

The GPU selftest must print

    selftest GPU squaring kernels vs reference (4 kernels, 5168 cases): ok
    selftest GPU == CPU, 300 squarings, 4 cases x 4 kernels: ok
    selftest passed

nvcc should now be silent.

## 2. The GPU tests (about 10 minutes)

    make gputest

It must end with `gpu tests: 8 passed, 0 failed`. The sweep line says
"every 29-th fault".

## 3. The kernels after the change (about 1 minute)

    build/irred_gpu --no-ckpt --progress 2000 --stop-after 10000 136279841 12338357

* **Kernel timings:** compare the `GPU squaring kernel:` line with round 4's
  `k2 0.133 ms (fused 0.240, k4 0.137, k8 0.168)`. The masks touch only
  threads below 2s, so the times should be the same within noise.
* **Residues:** they must be the ones from rounds 3–4:

      iter 2000  ... residue 524cef6916ae5278
      iter 4000  ... residue d61458d6bb7b0384
      iter 6000  ... residue 48d654b6eef5b870
      iter 8000  ... residue c37bee576d83eac0
      iter 10000 ... residue 13636a0f50a7db2c

No full run is needed this round.

## 4. What to send back

* Step 3's output.
* Anything unexpected from steps 1–2.
