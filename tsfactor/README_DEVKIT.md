# tsfactor_gpu / tsfactor_cpu / factor_ec — tsfactor round 17

Everything needed to continue this work — in the same conversation or a new
one — and everything Gord needs to try it. This is the `tsfactor/`
directory of github.com/nclvrps/mersenne_trinomial (formerly shipped as the
tsfactor devkit). A new conversation needs the repository (clone it) and
these docs; nothing else.

## Round 17 (this round): Ctrl-C under a pipe, 4 workers when they fit, versions 1.4

* **Ctrl-C with `2>&1 | tee log`** (Gord's R12 tee.log): the shell's SIGINT
  reaches tee too, which dies first, and the next line written raised
  SIGPIPE, which ended tsfactor in mid-block: no checkpoints, a .lock left.
  A closed output (SIGPIPE) now stops the run as an interrupt does; so
  does a hangup (the terminal closed), unless nohup ignores it.  A worker
  stopped that way tells its parent (exit status 5), which stops the rest.
  `tee -i` keeps the wind-down in the log (quickstart).
* **`--workers auto` goes to 4** when they leave 1 GB of the GPU free and
  the CPU has 8 threads or more (R12 step 4: 4 workers 10% faster than 3).
  On Gord's 8 GB card it stays 3, and now says that 4 would leave less than
  1 GB.
* **Analysis:** where C ~ 16/9 comes from.  S(k) = C/(k + 1/2) is the
  random-polynomial law e^-gamma/(k + 1/2) (Mertens' theorem for
  polynomials) times R = C e^gamma = 3.167, set by the arithmetic of small
  degrees; local residue classes reproduce the probdist counts exactly to
  degree 20 (see the handoff, "Round 17").
* **Proposed separately:** check-ntl 1.04 (malformed lines are errors; 1.03
  could hang, or skip the next line's s).  Not in this patch.
* **Docs:**
  * what to run: `docs/TESTPLAN_R13.md`;
  * details: `docs/tsfactor_handoff.md`, section "Round 17";
  * Gord's R12 results: `logs/TESTPLAN_R12/`.

## Round 16: half the GPU memory per worker, `--workers auto`, versions 1.3

* **Half the GPU memory per worker:** the h-table is a ring of m+1
  residues instead of two tables of m.  At m = 44 that is 731 MB instead of
  1430, so a worker takes ~1.7 GB with its CUDA context (was ~2.4 GB), and
  three take ~5.2 GB of an 8 GB card.  The same squarings; the selftest
  prints exactly what round 15's did.
* **The workers' memory is budgeted once,** from the free memory the tuner
  measured before any worker existed.  Gord's R11 showed that under WSL2 a
  process's own figure leaves out the other workers, so 4 workers on 8 GB
  passed every check and then crawled.  Now too many workers are refused
  before they start ("--workers 3 fits"), or m is lowered by at most 5%
  of speed.  The parent prints the budget; the workers no longer print a
  misleading "still free".
* **`--workers auto` is tsfactor_gpu's default:** 3 workers if they leave 1
  GB of the GPU free, else 2, else 1, never more than there are
  survivors.  (Gord's R11 step 3: 3 workers 2.15x as fast as one process,
  2 workers 1.67x.)  tsfactor_cpu and the CUDA emulation keep 1.
* **Also:**
  * `-v` with workers tags `Current q 102     (s = 16649250)`;
  * the fine-DDF hold table is freed after use;
  * the emulator's `EMUL_TOTAL_MB` sets the card's size for tests.
* **Analysis only (no code):**
  * the schedule: widths follow sqrt(2Gk) (Young's checkpoint law);
  * the survival law: S(k) = C/(k + 1/2), C = 1.778, from Gord's probdist
    files;
  * see the handoff, "Round 16".
* **Docs:**
  * what to run: `docs/TESTPLAN_R12.md`;
  * details: `docs/tsfactor_handoff.md`, section "Round 16";
  * Gord's R11 results: `logs/TESTPLAN_R11/`.

## Round 15: GPU workers, versions 1.2

* **`tsfactor_gpu --workers N`**: N survivors at once on one GPU (Gord's
  R10 step 6: two separate processes did the work 1.5x faster than one).
  * **One tuning:** in a child process, before the workers start, so they
    do not disturb each other's timing.  The parent never touches CUDA,
    which is not fork-safe.
  * **Turns on the GPU:** one worker scans while the others wait for their
    gcds on the CPU (`--no-gpu-turns` to compare).
  * **Memory check:** a worker whose h-tables do not fit in the free GPU
    memory takes a smaller m, or stops with a message.
  * **`--device 0,1`:** spreads the workers over several GPUs (untested on
    real hardware).
* **Also:**
  * `--gpu-gcd` is off by default (no faster in R10 step 6, 610 MB more);
  * a **watchdog**: no progress for `--watchdog-mins` (60) stops the run
    with status 3, and a warning comes when the scan runs over 4x slower
    than its tuning;
  * Ctrl-C during a table rebuild stops it at once;
  * `TSFACTOR_ARGS` is gone.
* **Versions:** tsfactor_cpu / tsfactor_gpu 1.2.
* **Docs:** what to run, `docs/TESTPLAN_R11.md`; details,
  `docs/tsfactor_handoff.md`, section "Round 15"; Gord's R10 results,
  `logs/TESTPLAN_R10/`.  Tests: `tests/ts_lines.sh` covers the GPU
  workers.  A sandbox kit (the libraries' sources and scripts for a
  fresh sandbox) was sent with round 15 as `sandbox_kit_r15.tar.gz`, not
  in the repository: attach it to a new conversation if the workspace is
  gone.

## Round 14: small checkpoints, versions 1.1

* **Small checkpoints** (`PREFIX_r<r>_s<s>.ckps`, 17 MB at r =
  136279841): written next to every `.ckpt` from degree 100000 on
  (`--ckps-threshold D`), deleted with it.  They hold A but no h-table.
  * **Resume order:** `.ckpt`, else `.ckps` (with any m, on any build),
    else the list's degree.
  * **Hand-over:** a checkpoint file given as a list is copied to this
    `--out` and resumed: `tsfactor_gpu r alice_r..._s12345.ckps --out bob`.
    The same command again (after an interruption) resumes bob's own
    checkpoint instead.
* **Tables rebuilt from x^(2^k):** k squarings under a Gerbicz chain, then
  m(m-1)/2 products by x^(2^k), instead of m*k squarings.
  * **When:** whenever the timings say so, from ~38000 degrees on a GPU or
    ~2500 on a CPU (`--rebuild-from D` pins it).
  * **Used for:** deep "s uD" starts, `.ckps` resumes, and fine DDF.
  * **Cross-check:** the line prints x^(2^k)'s low 64 bits, as irred
    prints its residue.
* **No speculation:** `--pend-max` is gone (ignored with a note), as Gord's
  R9 step 3 asked; one gcd at a time, with up to 4 threads inside it on
  the GPU build.  Ctrl-C during a gcd is acknowledged; Ctrl-C twice exits
  at once.
* **Fixes:**
  * lines of any length (a factor line can be megabytes);
  * the exact-maxd block size whatever the number of intervals (no more
    "u293" next to "u279");
  * notes that name the checkpoint files;
  * a result is written and checked before its checkpoints are deleted
    (a full disk stops the run, status 1);
  * a checkpoint write that fails is reported without -v too;
  * the nvcc warning.
* **Versions:** tsfactor_cpu / tsfactor_gpu 1.1, factor_ec 3.04,
  coarse_sieve 1.0.1.
* **Docs:** what to run, `docs/TESTPLAN_R10.md`; details,
  `docs/tsfactor_handoff.md`, section "Round 14"; Gord's R9 results,
  `logs/TESTPLAN_R9/`.  New test: `tests/ts_ckps.sh`.

## Round 13: the programs are the harness

* **Lists:** `tsfactor_?pu r LIST [LIST...]`. Each list is a file or `-`.
  Lines may be "s", "s u", "s uD" or result lines (skipped).
  * `-u D` gives the degree of lines that have none (it replaces
    `--skip`, which is kept as the old spelling); without it such lines
    are refused.
  * A line's own "uD" wins over `-u`.
  * "s u D" is refused with a hint.
* **New options:** `--range A-B` (repeatable), `--intervals N`, and
  stream mode (`--stdin-timeout N`: standard input as lines arrive; a
  regular file is followed as it grows).
* **`--workers N`** (tsfactor_cpu): N survivors at once, as forked
  processes fed one survivor at a time, with one results file and one lock.
* **Versions:** tsfactor_cpu / tsfactor_gpu 1.0, irred 1.0, factor_ec
  3.03, coarse_sieve 1.0. `--version` everywhere; `-h`, `--help` and `-?`
  print the usage.
* **Defaults and notes:**
  * `--gpu-gcd` is the default of tsfactor_gpu (`--no-gpu-gcd`).
  * A checkpoint of an s already finished is ignored, with a note.
* **mersenne_trinomial.py 1.0:** `--cpu` (default) or `--gpu`; it no
  longer writes results.txt or remnants.txt.
* **Docs:** `../docs/quickstart.md`, the campaign without the wrapper.
  What was run: `docs/TESTPLAN_R9.md`. Details:
  `docs/tsfactor_handoff.md`, section "Round 13".

## Round 12

* **irred's squaring kernels in the GPU build.** `include/gf2_trin_sqr.cuh`
  (top level, shared with irred_gpu): the old fused kernel and k2/k4/k8,
  timed at start (`GPU squaring kernel: ...`), `--sq-kernel` to pin one. On
  Gord's card irred measured k2 0.133 ms against fused 0.240. Expect about
  20% less time per degree (m grows from 34 to ~44; products unchanged).
* **Renamed:** the GPU build is `tsfactor_gpu` (`tsfactor_gpu.cu`);
  `make emul` builds `build_emul/tsfactor_gpu`. `cuda_emul.h` moved to the
  top-level `include/` too.
* **"s uD" lines:** a give-up says how far it got (`588 u279`). Survivor
  lists may carry "s uD" per line and may contain result lines
  (skipped), so a results or remnants file can be the next run's list; a
  results file's "uD" lines are continued by a later run without --maxd.
  check-ntl / verify_gf2_trinomial.py accept the new lines.
* **mersenne_trinomial.py** runs tsfactor_cpu for the CPU stage
  (`--cpu-program factor_ec` for the old one) and tsfactor_gpu for the GPU
  stage.
* **factor_ec 3.02:** `-h`, `--help`, `-?`.
* Gord's results: `logs/TESTPLAN_R8/` (step-5 survivor 175.8 s, round 11
  192.8 s).

## Round 11

* Fixes from Gord's R6 logs (nvcc warnings, the lock file, the "kept for
  later" note, no tuning when nothing is pending); exact `--maxd` in the
  CPU stage; "s irreducible" for non-Mersenne r; the survival law for other
  prime r (`experiments/survlaw/`, `../docs/harness_design.md`).

## State of the work (round 10)

* **x^136279841 + x^12338357 + 1 is primitive**: tsfactor found no factor,
  irred confirmed irreducibility (Gord, round 5 of the test plans).
* **One driver, two backends.** `tsfactor.cu` (now `tsfactor_gpu.cu`) was
  split into `ts_core.h` (the
  whole program apart from the arithmetic on residues: schedule, certified
  gcd, checkpoints, error checking, fine DDF, selftest, main) and backends
  behind an interface (`TsDev`): the GPU one in `tsfactor.cu` and a new CPU
  one in `ts_cpu.h`. **`tsfactor_cpu`** is the same program with the CPU
  backend, built with g++ alone: for the CPU stage (survivors of
  coarse_sieve up to d ≈ 279) on cheap cores, replacing factor_ec there. It
  scans at factor_modified's speed per degree and adds the automatic m, the
  certified gcd (29% faster than NTL's on Gord's machine), checkpoints and
  the schedule. The state is bit-identical between backends: a checkpoint of
  one build resumes in the other.
* **Tuning at start** (FFT configuration on the GPU, block size m on both),
  stamped into checkpoints with a fingerprint; a resume on the same binary
  and device reuses it; `--retune`, `--no-tune`, `--fft`, `--m` override.
  The GF2C_* environment variables are gone.
* **One checkpoint per survivor**: `PREFIX_r<r>_s<s>.ckpt`; a survivor can be
  set aside and resumed later; one process per prefix (`PREFIX.lock`).
  Round-9 checkpoints cannot be resumed (and are reported if found).
* **The interval schedule is now the exact expected-cost optimum** (dynamic
  programming over the survival law); round 9's recurrence was 41% above it
  in Gord's step-5 run (that survivor: ~177 s instead of 342 s). The
  measured gcd/scan costs are saved in checkpoints.
* **factor_ec 3.01**: factor_modified 2.02 merged in (faster squaring, `-Z`;
  `-Z` fixed for q0 > q1).
* Round 14 went through nvcc on Gord's machine in R10; round 15's code is
  validated under the CUDA emulation only (no CUDA in the sandbox), with
  gf2x built from Gord's source tree.
* Documents: `docs/tsfactor_handoff.md` (complete record, Rounds 1–15),
  `docs/errorcheck_handoff.md` (the mathematics and the ledger, §13),
  `docs/TESTPLAN_R11.md` (what to run now).

## Layout

    README_DEVKIT.md
    docs/
      tsfactor_handoff.md     COMPLETE record, Rounds 1-15 (Round 15 at the end)
      errorcheck_handoff.md   mathematics, measurements, status ledger (§13)
      TESTPLAN_R11.md         what to run on the real machine, in order
      TESTPLAN_R10.md ... _R5.md  earlier rounds' (results in logs/TESTPLAN_R*)
    tsfactor/                 the complete source tree
      ts_core.h               driver: everything but the arithmetic
      ts_cpu.h                CPU backend (TsCPU) + its kernel selftests
      tsfactor_cpu.cpp        the CPU program (g++ only)
      gf2_trin_host.h         host bit-level oracles (no CUDA)
      tsfactor_gpu.cu         kernels, TsGPU, GPU gcd hook, FFT sweep, bench,
                              main (tsfactor.cu before round 12); squaring
                              kernels from ../../include/gf2_trin_sqr.cuh
      gf2_trinomial_cuda.h    (oracles moved out)   gf2_cantor_cuda.h (no env vars)
      gf2_gcd.h, gf2_gcd_ntl.cpp, gf2_hgcd_base.h   the gcd engine (unchanged)
      gf2_ec.h                error-checking folds and kernels (unchanged)
      gcdbench.cpp, gcdstress.cpp   CPU-only gcd timing / cross-checks
      Makefile                make | make cpu | make cuda | make emul | make emultest | make regress
      gf2_cantor_core.h, gf2_cantor_engine.h, ntl_check.cpp, gf2x_check.cpp
      (../../include/: gf2_trin_sqr.cuh, cuda_emul.h -- shared with irred, coarse_sieve)
    tsfactor_r10.diff         unified diff round 9 (the repository) -> round 10,
                              whole devkit tree (supersedes tsfactor_r5.diff)
    tsfactor_orig/            the pre-error-checking sources (Sep 16), for
                              building the reference binary of ts_regress.sh
    tests/
      ts_regress.sh           CLI regression (configurations, faults, resume);
                              either build
      ts_ckpt10.sh            per-survivor checkpoints, set-aside, tuning
                              adopt/retune, saved schedule costs, the lock,
                              cross-build resume, a checkpoint of a finished s
      ts_lines.sh             "s uD" lines, lists, -u, --range, --intervals,
                              stream mode, --workers (round 15: GPU workers,
                              turns, --device, the memory check, an
                              interrupted run), long lines (rounds 12-15)
      ts_ckps.sh              small checkpoints, tables rebuilt from
                              x^(2^k), checkpoints as lists (round 14)
      surv3217.txt surv4423.txt surv9689.txt, mksurv.py
    factor_ec/                the CPU reference program (3.04), tools, scripts
      BUILD_ec.md             start here for factor_ec
    experiments/
      fftbatch_bench.cpp      the measurement behind "CPU frequency-domain
                              batching: not adopted"
      survlaw/                round 11: least factor degree of every s for 25
                              prime r (NTL); the survival law k*S(k) per class
    orchestrator/
      mersenne_trinomial.ec.patch   (applied by Gord in round 5)
    logs/
      round13/ ... round10/   sandbox validation runs (quoted in the docs)
      TESTPLAN_R8/ ... R5/    Gord's results of the test plans
      *.log                   round 9's validation runs

## Rebuilding the validation from scratch (no GPU)

**Use a source-built gf2x** (the distribution's has no PCLMUL code and
multiplies ~10x slower; timings taken with it say nothing about production).
The sandbox builds GMP, Gord's gf2x tree (with his thresholds copied into
`already_tuned/tuned/`) and NTL (`NTL_GF2X_LIB=on NTL_THREADS=on`) into
/usr/local.

    cd tsfactor
    make cpu emul                 # "== NTL: OK (...), gf2x called directly =="
    ./build_emul/tsfactor_gpu --selftest   # SELFTEST: all PASS
    ./tsfactor_cpu --selftest              # SELFTEST: all PASS (also --threads 2)
    ./gcdstress                            # ends in PASS

    cd ../tsfactor_orig                    # reference binary, untouched sources
    cp ../../include/cuda_emul.h ../tsfactor/ntl_check.cpp .
    make emul-tsfactor
    cd ../tests
    ./ts_regress.sh ../tsfactor/build_emul/tsfactor_gpu ../tsfactor_orig/build_emul/tsfactor
    ./ts_regress.sh ../tsfactor/tsfactor_cpu    ../tsfactor_orig/build_emul/tsfactor
    ./ts_ckpt10.sh  ../tsfactor/tsfactor_cpu ../tsfactor/build_emul/tsfactor_gpu
    ./ts_ckpt10.sh  ../tsfactor/build_emul/tsfactor_gpu ../tsfactor/tsfactor_cpu
    ./ts_lines.sh   ../tsfactor/tsfactor_cpu
    ./ts_lines.sh   ../tsfactor/build_emul/tsfactor_gpu
    ./ts_ckps.sh    ../tsfactor/tsfactor_cpu ../tsfactor/build_emul/tsfactor_gpu
    ./ts_ckps.sh    ../tsfactor/build_emul/tsfactor_gpu ../tsfactor/tsfactor_cpu

(The round-9 binary works as the reference too; this round used it.)
Sanitizers, as run before shipping:

    g++ -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
        -fno-omit-frame-pointer -fopenmp -I. -DHAVE_NTL -DHAVE_GF2X \
        -o tsfactor_cpu_asan tsfactor_cpu.cpp gf2_gcd_ntl.cpp -lntl -lgf2x -lgmp -pthread
    # then --selftest, --selftest --threads 2, ts_regress.sh and ts_ckpt10.sh on it;
    # the same flags (+ -DTRSQ_EMUL -Ibuild_emul) on build_emul/tsfactor_gpu.cpp
    # for the emulated GPU build

Production size on the CPU (a few minutes each):

    ./tsfactor_cpu --bench 136279841 588
    echo 588 > s588.txt
    ./tsfactor_cpu 136279841 s588.txt -u 55 --maxd 279 --out c588 -v -v

`make emul` rewrites `kernel<<<blocks, threads>>>(...)` launches into
sequential loops (`cuda_emul.h`; the shared `gf2_trin_sqr.cuh` does the same
through its TRSQ_LAUNCH macro under -DTRSQ_EMUL). It exercises the real kernel bodies and all
host logic. It cannot show a data race and it cannot time a GPU.

## Conventions worth keeping

* **`factor`** = the unmodified gf2x `apps/factor.cpp`; **`factor_ec`** = the
  checked version (3.03: plus factor_modified's squaring and `-Z`).
  **`tsfactor_gpu`** = the GPU build (called `tsfactor` before round 12),
  **`tsfactor_cpu`** = the CPU build of the same program; "tsfactor" = the
  program, either build. Likewise irred_cpu / irred_gpu.
* Gord is not a mathematician and does not have the sandbox: he compiles and
  benchmarks locally (6-core Zen 2, RTX 2070 SUPER 8 GB, Ubuntu 26.04 with
  g++ 15.2 and Rust coreutils, tuned source-built gf2x). Deliverables are
  sources + a self-test + a bench tool + build notes, and **every new code
  path gets a test that can be run without reading the code**.
* Keep the two builds in step: anything a backend computes must be bit-for-
  bit what the other computes (the cross-backend selftest enforces it).
  New driver logic goes in `ts_core.h`, not in a backend.
* tsfactor options use `--long` form; factor_ec keeps `-short` form.
* Claims are sorted into "verified on the real machine" / "verified here" /
  "not verified" in `errorcheck_handoff.md` §13. Keep that ledger honest, and
  say on which gf2x build a timing was taken.
* The fold length is 61 words on purpose. Do not round it to 64.
* tsfactor (both builds) works in the regime `2s < r`, any parity of s;
  factor_ec flips to `s > r/2`. The reduction checks differ for that reason.
* Production, without the wrapper (`../docs/quickstart.md`): the CPU
  stage `tsfactor_cpu r out55.survivors.txt -u 55 --maxd 279 --workers N
  --range ...`, then the GPU stage `tsfactor_gpu r cpu.results.txt
  --range ...` (the "s uD" lines carry their degrees).
  `../deprecated/mersenne_trinomial.py` still drives both stages.
  Extra options can come from the environment: `TSFACTOR_ARGS=...`
  (commas or spaces).
* A purported primitive trinomial is verified independently (irred) before
  anything is announced.
* GPL (the repository's licence); NTL is LGPL, gf2x LGPL/GPL.

## Where to pick up

The end of Round 17 in `tsfactor_handoff.md` ("NOT VERIFIED", "NOT DONE /
IDEAS"). First: Gord's TESTPLAN_R13 results (Ctrl-C under `| tee` on his
card, with and without `tee -i`; the auto line on his card; a hangup).
