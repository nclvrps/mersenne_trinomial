# Round 11 (tsfactor round 15): what to run, in order

This round adds:
* **`tsfactor_gpu --workers N`**: N survivors at once on one GPU, from
  one run.  They take turns on the GPU: one scans while the others wait
  for their gcds on the CPU.  One tuning, in a child process, before the
  workers start, so they no longer disturb each other's timing (your R10
  step 6 saw m = 26..64 and the k8 kernel picked by mistake).
* **A GPU memory check**: a worker whose h-tables do not fit in the free
  GPU memory takes a smaller m (with a note), or stops with a message.
  The `GPU memory` line now says how much is still free.
* **`--gpu-gcd` off by default** (your step 6: no faster, 610 MB more);
  `--gpu-gcd` turns it on.
* **A watchdog** (your question in step 6): no progress on a survivor for
  60 minutes (`--watchdog-mins`) stops the run with status 3.  Also a
  warning when the scan runs more than 4 times slower than the tuning
  predicts (a crowded or oversubscribed GPU).
* **Ctrl-C during a table rebuild** stops it at once (your step 5).
* **`--device 0,1`**: workers spread over several GPUs (untested on real
  hardware: no multi-GPU machine here).
* `TSFACTOR_ARGS` is gone.

Versions: tsfactor_cpu / tsfactor_gpu 1.2; nothing else changed.

## 1. Build, selftests, versions (a few minutes)

    cd tsfactor/tsfactor
    make
    ./tsfactor_cpu --selftest | tail -1
    ./tsfactor_gpu --selftest | tail -1
    ./tsfactor_cpu --version; ./tsfactor_gpu --version

* **Expect:** `SELFTEST: all PASS` twice; `tsfactor_cpu 1.2 (round 15, CPU
  build)` and `tsfactor_gpu 1.2 (round 15, GPU build)`.
* **nvcc:** warning-free, I hope; please send any warning.

## 2. Regression (about 15 minutes)

    make regress
    cd ../tests
    ./ts_regress.sh ../tsfactor/tsfactor_gpu
    ./ts_ckpt10.sh ../tsfactor/tsfactor_gpu ../tsfactor/tsfactor_cpu
    ./ts_lines.sh ../tsfactor/tsfactor_gpu
    ./ts_ckps.sh ../tsfactor/tsfactor_gpu ../tsfactor/tsfactor_cpu
    cd ../tsfactor

* **Expect:** every script ends in `all PASS`.
* **New in ts_lines** (GPU build): `--workers 3` with and without turns,
  one tuning, `--device` refusals, and a `--workers 2` run interrupted
  with Ctrl-C and finished.  The emulator-only parts (two pretend
  devices, little memory) are skipped on a real GPU.

## 3. GPU workers on your step-6 survivors (about an hour each)

The same 211 survivors as R10 step 6, from degree 55.  Please close the
other programs that hold GPU memory first, as in your later R10 runs.

a. Two workers, taking turns (the main number):

       time ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-6000 \
           --workers 2 --out w2

b. The same without turns (two processes that ignore each other, as in
   R10, but tuned once):

       time ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-6000 \
           --workers 2 --no-gpu-turns --out w2n

c. Optional: three workers.  On 8 GB the third may get a smaller m, or
   refuse.  The `worker k: GPU memory` lines show what happened:

       time ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-6000 \
           --workers 3 --out w3

d. Optional: (a) with `--gcd-mt 2` and with `--gcd-mt 3` (the default is
   4 on your machine; two gcds at once may prefer fewer threads each).

* **R10 for comparison:** one process 101.6-102.0 min; two separate
  processes 66.5-73.7 min.
* **My guess for (a):** 50-60 minutes.  The first interval of a
  shallow survivor scans for ~8.5 s and its gcd takes ~17 s, so two
  workers taking turns keep the GPU busy about two thirds of the time.
* **Expect at the end:** `worker k: GPU turns: waited N s in all for the
  GPU`.  That is how long each worker waited for the other to finish its
  scan.  Small waits mean more workers could help, and large ones mean
  the GPU is the limit.
* **Task Manager:** please note how the GPU graph looks in (a) against
  (b), as in R10.
* **Also:** one `GPU squaring kernel` line and one `tuning:` line per run;
  the results files of (a)-(d) sorted should equal R10's.

## 4. Ctrl-C with GPU workers (5 minutes)

Run (a) on a fresh `--out` (here `w2i`), press Ctrl-C once after a minute
or two, then run the same command again:

    ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-6000 \
        --workers 2 --out w2i

* **On Ctrl-C:** each worker finishes its block, or its gcd, writes its
  checkpoint and exits.  Expect `interrupted (2 workers): ...`.
* **On the rerun:** `2 survivor(s) of the lists have checkpoints and go
  first`.  You can stop it after those two are done.

## 5. Ctrl-C during a rebuild (3 minutes)

    echo "12338357 u999999" > d1m.txt
    ./tsfactor_gpu 136279841 d1m.txt --maxd 1000100 --out rbi -v

Press Ctrl-C about a minute in, before `Exponentiation took`.

* **Expect:** `[interrupt: the table rebuild for s=12338357 stops here;
  ...]` within about a second, then `interrupted: 0 found, 0 u`.  No
  checkpoint is written (there was nothing to save yet).
* **Ctrl-C after `Exponentiation took`** behaves as before: the checkpoint
  is written at the next block.

## 6. The watchdog (1 minute)

A test option makes the scan hang after 5 blocks:

    echo 588 > l1.txt
    time ./tsfactor_gpu 136279841 l1.txt -u 55 --out wd --watchdog-mins 0.2 \
        --test-stall-after-blocks 5
    echo $?

* **Expect:** some 15-20 s after the start of the scan, `*** no progress
  for 1x seconds: stopping (exit status 3; ...) ***`, and status 3.
* **The default** is 60 minutes; `--watchdog-mins 0` turns it off.

## 7. The memory check on the real card (5 minutes)

    ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-300 \
        --workers 4 --out mem 2>&1 | grep -E 'GPU memory|note: m=|ERROR|could not'

* **Expect:** the first workers at m = 42, each `GPU memory` line ending in
  `X of 8192 MB still free`.  Later ones should report a smaller m, or
  `not enough GPU memory` (and `N worker(s) go on`).
* **This tells us** whether CUDA under WSL2 reports the free memory
  truthfully.  If the fourth worker starts anyway and everything crawls,
  please say so.

## 8. What to send back

The logs of steps 1-7, with the `real` times of step 3.
