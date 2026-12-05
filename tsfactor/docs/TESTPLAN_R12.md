# Round 12 (tsfactor round 16): what to run, in order

This round adds:
* **Half the GPU memory per worker.** The h-table is now a ring of m+1
  residues instead of two tables of m each.  At m = 44 the table takes 731
  MB instead of 1430 MB, so a worker needs ~1.7 GB in all instead of ~2.4
  GB.  The squarings are the same; only where they write has changed.
* **The workers' memory is budgeted once, before they start.**  Your R11
  step 3 showed that under WSL2 each worker's "still free" figure left out
  the other workers.  So 4 workers on 8 GB passed every check and then
  crawled.
  * Now the tuner measures the free memory before any worker exists, and
    the parent does the arithmetic.  Too many workers are refused at once,
    naming the number that fits.
  * The parent prints the budget; the workers no longer print "still
    free".
* **`--workers auto` is tsfactor_gpu's default:** 3 workers if they leave
  1 GB of the GPU free, else 2, else 1, and never more than there are
  survivors.  On your card that should be 3 (~5.2 GB).  tsfactor_cpu
  stays at 1.  `--workers N` still chooses.
* **`-v` with workers:** `Current q 102     (s = 16649250)`, as you
  proposed.
* The fine-DDF hold table is freed after use.

Versions: tsfactor_cpu / tsfactor_gpu 1.3.  Round-15 checkpoints resume
(the tuning is redone, as after any new binary).

Before you build, keep the round-15 binary for step 3:

    cd tsfactor/tsfactor
    cp tsfactor_gpu tsfactor_gpu_r15

## 1. Build, selftests, versions (a few minutes)

    make
    ./tsfactor_cpu --selftest | tail -1
    ./tsfactor_gpu --selftest | tail -1
    ./tsfactor_cpu --version; ./tsfactor_gpu --version

* **Expect:** `SELFTEST: all PASS` twice; `tsfactor_cpu 1.3 (round 16, CPU
  build)` and `tsfactor_gpu 1.3 (round 16, GPU build)`.
* **This matters more than usual.**  The GPU selftest checks the ring
  table on your card: "CPU backend == GPU backend, step by step", the table
  folds, the fused Horner, the fault injections.  If anything there fails,
  please stop and send the log.
* **nvcc:** a pip-installed nvcc 13.5 here compiles it for sm_75 without a
  warning (-Wall -Wextra) and without spills; please send any warning
  yours gives.

## 2. Regression (about 15 minutes)

    make regress
    cd ../tests
    ./ts_regress.sh ../tsfactor/tsfactor_gpu
    ./ts_ckpt10.sh ../tsfactor/tsfactor_gpu ../tsfactor/tsfactor_cpu
    ./ts_lines.sh ../tsfactor/tsfactor_gpu
    ./ts_ckps.sh ../tsfactor/tsfactor_gpu ../tsfactor/tsfactor_cpu
    cd ../tsfactor

* **Expect:** every script ends in `all PASS`.
* The scripts now pass `--workers 1` wherever they test one process:
  otherwise tsfactor_gpu would pick workers itself.
* **New in ts_lines:** the `(s = ...)` tags.  The budget and `--workers
  auto` tests use the emulator's pretend memory, so they are skipped on a
  real GPU.  Step 4 covers them on your card.

## 3. The ring table: same speed, half the memory (about 15 minutes)

One survivor, the same pinned settings, the round-15 binary against this
one (`l1.txt` holds 588, as in R11 step 6):

    time ./tsfactor_gpu_r15 136279841 l1.txt -u 55 --maxd 30000 --workers 1 \
        --sq-kernel k2 --fft 3,3 --m 42 --no-ckpt -v --out r15 | grep -E 'per term|took'
    time ./tsfactor_gpu 136279841 l1.txt -u 55 --maxd 30000 --workers 1 \
        --sq-kernel k2 --fft 3,3 --m 42 --no-ckpt -v --out r16 | grep -E 'per term|took'
    cat r15.results.txt r16.results.txt

* **Expect:**
  * the same result line twice;
  * the same `per term` and `took` figures within noise;
  * on stderr, `h-table 699 MB` where round 15 said `h-tables 1365 MB`.
* If round 16 is slower, please send both outputs.

## 4. Workers and the budget on your card (about an hour, mostly 4a)

Please close other programs that hold GPU memory first, as in R11.

a. The default, on your step-3 survivors:

       time ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-6000 --out wa

   * **Expect:**
     * `workers: 3 (automatic; --workers N to choose)`;
     * then a line like `GPU memory: ~7672 of 8192 MB free; 3 workers at
       ~1727 MB each (...) leave ~2491 MB`.
   * **While it runs:** please note nvidia-smi's total memory used.  The
     budget assumes 384 MB per CUDA context, which I can only estimate.
     If 8192 minus nvidia-smi's figure is well above the `leave` figure,
     the estimate is too large; if below, too small.
   * **Time:** compare with R11's 47.3 min for `--workers 3`.  It should be
     the same, since the ring changes no work.

b. Optional: four workers.  They fit now, with ~400 MB to spare:

       time ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-6000 \
           --workers 4 --out w4

   * In R11 each worker waited for the GPU only 0-11% of the time, so a
     fourth may help.
   * If Task Manager shows the GPU "busy" with silent fans and nothing
     moves (as in R11), press Ctrl-C twice and tell me.

c. Too many workers, refused at once:

       ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-6000 \
           --workers 5 --out w5

   * **Expect:** `ERROR: 5 workers do not fit in the GPU's memory: ...`,
     then `--workers 4 fits.` (or 3, if the desktop holds more), with
     exit status 1, within seconds of the tuning.

d. One survivor:

       ./tsfactor_gpu 136279841 l1.txt -u 55 --maxd 1000 --out one

   * **Expect:** `workers: 1 (automatic: 1 survivor to do)`, and no
     `worker 1:` prefixes.

## 5. -v -v -v with workers (2 minutes)

    ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-300 \
        -v -v -v --out vt | grep -E '^== s=|^Current q' | head -20

* **Expect:** every `Current q` line ends in `(s = ...)`.
* Please say whether the output reads better.

## 6. Optional: the schedule's G with workers (about 50 minutes)

As 4a, with the gcd cost fixed at about a third of the measured value:

    time ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-6000 \
        --sched-G 700 --out wg

* **Why:** with several workers, a gcd costs no GPU time while another
  worker scans, which argues for shorter intervals.  Your R11 workers were
  mostly waiting on gcds, though, which argues the other way.
* **Reading it:** faster than 4a means the schedule should lower G when
  there are workers; slower or the same means leave it.

## Production

Round 16 resumes round-15 checkpoints, so you can switch binaries between
two runs.  You can drop `--workers 3` from the GPU command: auto picks 3
when they leave 1 GB free, and 2 otherwise.
