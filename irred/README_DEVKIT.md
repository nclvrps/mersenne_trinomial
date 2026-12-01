# irred — round 6 (irred 1.0, 2026-11-30)

Everything needed to continue work on `irred` — in the same conversation or
a new one — and for Gord to build, test and run it. (This directory of the
repository is what used to be shipped as the irred devkit.)

## State of the work

* **irred 1.0** (round 6): the first release. It is 0.24 plus
  `--version` (`irred_cpu 1.0 (20261130, CPU build)`) and `-?` for help,
  with a version string per build. Gord's round-5 run (`logs/TESTPLAN_R5/`)
  passed everything; the masked kernels time as before. Handoff §4d;
  `docs/TESTPLAN.md` (round 6: a few minutes).
* **irred 0.24** (round 5): small changes after Gord's round-4 run, in
  which irred_gpu confirmed x^136279841 + x^12338357 + 1 irreducible in
  4.2 h (k2 kernel, 0.109 ms per squaring with checking; every 1M residue
  equal to the CPU run). The CPU build is now `irred_cpu` (and
  `irred_cpu_generic`, `irred_cpu_asan`); the squaring kernels moved to the
  top-level `include/gf2_trin_sqr.cuh`, shared with tsfactor_gpu, with the
  two rare terms masked; provoked check failures say so; `make gputest`
  samples the fault sweeps (`SWEEP_STEP`). Handoff §4c; `docs/TESTPLAN.md`
  (round 5).
* **irred 0.23** (round 4): the GPU build `irred_gpu`. `irred/irred.c` is
  now the driver of two backends, the CPU code it always had or
  `irred/irred_gpu.cu`; the squaring kernels were in
  `irred/gf2_trin_sqr.cuh` (since 0.24: `../include/`). The GPU build works modulo
  x^r + x^min(s, r-s) + 1 (the same trinomial as the CPU build for odd
  s < r/2, where checkpoints pass between the builds). Validated under the
  CUDA emulation, including the first 2000 squarings at r = 136279841
  against Gord's Zen 2 residues; then on Gord's RTX 2070 SUPER (round 4).
* **irred 0.22** (round 3, from Gord's round-2 test plan on his Zen 2):
  * checkpoints of 0.20 (format version 1) are no longer read; a 0.20
    checkpoint for the same r and s makes 0.22 stop rather than overwrite it;
  * `--nt` is automatic: streaming stores when the two squaring buffers do
    not fit in the L3 cache (Zen 2 at r = 136279841: 2.40 → 1.76 ms per
    squaring, his measurement); `--no-nt` / `--nt` override;
  * `--stop-after N` stops after N squarings as SIGTERM would — for timing
    runs without `timeout` (whose Rust version on Ubuntu 26.04 killed the
    rest of the test plan's pipeline, not irred's output).
* 0.21 (round 2) added Gerbicz error checking, the start-up map check,
  `--threads` and `--nt`. It confirmed x^136279841 + x^12338357 + 1
  irreducible on Gord's machine.
* Documents: `docs/irred_handoff.md` (the complete record, rounds 1–6:
  algorithm, the 0.14 bug, error-checking mathematics, the GPU build,
  measurements, verification ledger, next steps) and `docs/TESTPLAN.md`
  (round 6: build, selftests, --version).

## Layout

    README_DEVKIT.md
    Makefile                  make / make test / make selftest / cmp / sweep /
                              ckpt / bug014 / bench; make gpu / emul /
                              gputest / emultest  (builds into build/)
    irred/irred.c             irred 1.0: the program (the CPU build irred_cpu
                              is this file alone); with -DIRRED_GPU the GPU
                              build's driver
    irred/irred_gpu.cu        the GPU backend (CUDA; also compiles under the
                              emulation, ../include/cuda_emul.h)
    ../include/gf2_trin_sqr.cuh   GPU squaring mod x^r + x^s + 1, s <= (r-1)/2:
                              tsfactor's original fused kernel and the
                              k2/k4/k8 kernels; shared with tsfactor_gpu
    docs/
      irred_handoff.md        complete record, rounds 1-6
      TESTPLAN.md             steps for the real machine
    tools/
      ref.c                   naive O(r^2) bit-at-a-time reference: prints the
                              64-bit residue in irred's format ("r s x...");
                              "ref r s gpu" for the GPU build's modulus;
                              shares no code with irred
    reference/
      irred315_orig.c         Brent's 3.15 (2003), untouched
      irred315_compile.patch  Gord's minimal patch to compile it today; the
                              Makefile also disables its sieve so it prints a
                              residue for every s ("r s s+1" on stdin)
      irred_0.14.c            Gord's 0.14 (has the deltaq = 0 bug; kept for
                              tests/bug014_test.sh)
      irred_0.20.c            round 1's version (writes version 1 checkpoints;
                              tests/ckpt_test.sh checks that 0.22 refuses them)
      irred_0.20_repo_move.patch   Gord's patch for the repository move
    tests/
      cmp.sh                  all builds/paths vs tools/ref.c (+ 3.15 at larger r)
      ec_sweep.sh             exhaustive one-fault-per-run sweep for one site
      ec_sweep_all.sh         the sweeps quoted in the handoff
      ckpt_test.sh            checkpoint / resume / signal / lock / --stop-after /
                              0.20 files refused / faults in checkpointed runs
                              (22 checks)
      bug014_test.sh          re-inserts 0.14's bug: chain blind, map check not
      e2e_mid.sh              r = 6972593, threads + checking + interruption
      bench.sh                timings, with/without checking, r = 136279841
      gpu_test.sh             the GPU build (or its emulation): selftest,
                              reference, CPU agreement, checkpoints between
                              the builds, fault sweeps (--full: r = 136279841)
    logs/                     outputs of the validation runs quoted in the docs
                              (round6/: this round's; TESTPLAN_R*/: Gord's)

## Rebuilding the validation from scratch

Needs gcc (13 used; clang 18 also builds it), make, bash, python3 (two
tests), bc (bench).

    make                # build/irred_cpu, irred_cpu_generic, irred_cpu_asan, ref, irred315, irred020
                        # (+ build/irred_gpu if nvcc is found)
    make selftest       # 8 x "selftest passed"
    make test           # cmp + sweep + ckpt + bug014, ~15 minutes on 2 cores
    make emultest       # the GPU build under the CUDA emulation, ~4 minutes
    make bench          # ~3 minutes
    tests/e2e_mid.sh build/irred_cpu    # ~12 minutes

Build variants: `make CC=clang`, or `CFLAGS="-O3"` (no `-march`: run-time
dispatch still picks AVX2/AVX-512). Without `-fopenmp`, `--threads` is
ignored with a note.

## Notes for a future round

* **Start here:** `docs/irred_handoff.md` §4b–§4d (the GPU build, its
  results on Gord's card, 1.0) and §6 (open items).
* The tsfactor devkit (`errorcheck_handoff.md` §4) has the h-table version
  of the XOR Gerbicz check; irred's single-chain version is simpler and is
  derived in irred_handoff §3.1.
* The sandbox can only show compute behaviour (260 MB L3 holds everything;
  the automatic `--nt` stays off here). Gord's Zen 2 numbers are in
  irred_handoff §4a.
* `irred_cpu --selftest` and `make test` are the regression gates (and
  `make emultest` for the GPU build). Every change
  to the squaring code must also pass `tests/cmp.sh` and keep
  `tests/bug014_test.sh` reporting "caught by the map check".
