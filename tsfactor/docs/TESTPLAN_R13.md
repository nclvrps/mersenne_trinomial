# Round 13 (tsfactor round 17): what to run, in order

This round adds:
* **Ctrl-C under a pipe.**  Your R12 tee.log: with `2>&1 | tee log`, the
  shell's SIGINT also reaches tee, which dies at once.  tsfactor then
  printed "[interrupt: ...]" into the dead pipe, and SIGPIPE ended it in
  mid-block, without checkpoints.  Now a closed output stops the run as an
  interrupt does.  A closed terminal (SIGHUP) does too, unless the run was
  started under `nohup`.
* **`--workers auto` goes to 4** when 4 leave 1 GB of the GPU free and the
  CPU has 8 threads or more.  On your 8 GB card it stays at 3, and says why.
* Versions 1.4.  Round-16 checkpoints resume (the tuning is redone).

Separately, `check-ntl_1.04.patch` is a proposal for check-ntl (step 6).
It is not part of this round's patch.

## 1. Build, selftests, versions (a few minutes)

    make
    ./tsfactor_cpu --selftest | tail -1
    ./tsfactor_gpu --selftest | tail -1
    ./tsfactor_cpu --version; ./tsfactor_gpu --version

* **Expect:** `SELFTEST: all PASS` twice; `tsfactor_cpu 1.4 (round 17, CPU
  build)` and `tsfactor_gpu 1.4 (round 17, GPU build)`.

## 2. Regression (about 15 minutes)

    make regress
    cd ../tests
    ./ts_regress.sh ../tsfactor/tsfactor_gpu
    ./ts_ckpt10.sh ../tsfactor/tsfactor_gpu ../tsfactor/tsfactor_cpu
    ./ts_lines.sh ../tsfactor/tsfactor_gpu
    ./ts_ckps.sh ../tsfactor/tsfactor_gpu ../tsfactor/tsfactor_cpu
    cd ../tsfactor

* **Expect:** every script ends in `all PASS`.
* **New in ts_lines:**
  * Ctrl-C to `tsfactor ... 2>&1 | tee` (status 0, not 141);
  * `-v | head -3`;
  * a hangup, plain and under nohup.
  These run on the GPU build too.

## 3. Ctrl-C under tee, on your card (about 10 minutes)

The tee.log case again, with your `dbig.txt` (smallest factors above 1800):

    ./tsfactor_gpu 136279841 dbig.txt -u 55 --ckps-threshold 0 --out dbig -v -v -v 2>&1 | tee -a dbig.log

Press Ctrl-C once, after the first gcds.  Then, at once:

    echo ${PIPESTATUS[@]}
    ls -l dbig*

* **Expect:**
  * `0 130`: tsfactor's status, then tee's (round 16: `141 130`);
  * a `.ckpt` and a `.ckps` for each survivor in progress, as without the
    pipe;
  * no `dbig.lock`.
* The log ends at the `^C`, since tee is gone.  The program goes on to its
  checkpoints regardless.

Now with `tee -i`, which ignores the Ctrl-C and keeps reading:

    rm dbig_*.ckp[st]
    ./tsfactor_gpu 136279841 dbig.txt -u 55 --ckps-threshold 0 --out dbig -v -v -v 2>&1 | tee -i -a dbig.log

* **Expect:** after one Ctrl-C, the log has the whole wind-down:
  * the `[checkpoint written: ...]` lines;
  * each worker's summary;
  * `interrupted (3 workers): ...`.

Then resume without the pipe (Ctrl-C again after a minute):

    ./tsfactor_gpu 136279841 dbig.txt -u 55 --ckps-threshold 0 --out dbig -v

* **Expect:** `3 survivor(s) of the lists have checkpoints and go first`,
  and `Resumed s=...` for each.
* Clean up: `rm dbig_*.ckp[st] dbig.results.txt`.

## 4. The automatic worker count (1 minute)

    ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-6000 --out wa

* **Expect:**
  * `workers: 3 (automatic: 4 would leave less than 1 GB of the GPU's
    memory free; --workers N to choose)`;
  * the budget line as in R12.
* Ctrl-C once it is scanning; the rest of the run is R12's step 4.

## 5. Optional: closing the terminal (5 minutes)

1. In a terminal window of its own, start step 4's command.  After a
   minute, close the window.
2. In another window, `ls -l wa_*.ckp*` should show the survivors that
   were in progress, and `ps aux | grep tsfactor` nothing left.
3. Under nohup, it runs on:

       nohup ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-6000 --out wn > wn.log 2>&1 &

   Close that window too: `wn.log` keeps growing.  Stop it with
   `kill -INT <pid>`, which still winds down cleanly.

## 6. Optional: check-ntl 1.04 (if you apply check-ntl_1.04.patch)

    cd ../../check-ntl && make && ./check-ntl --version
    ./check-ntl 74207281 <(zcat i74207281.log-ext.gz)
    printf '2 2 p7\n5 2\n8 2 p7\n' | ./check-ntl -v 7; echo $?

* **Expect:**
  * `check-ntl version 1.04 (2026)`;
  * the same `Read ... trinomials` line as 1.03 on Brent's certificate
    file.
* The three-line example is an error with status 1: line 2 has no factor.
  1.03 took line 3's factor for it, never checked s = 8, and returned 0.

## Production

Round 17 resumes round-16 checkpoints, so you can switch binaries between
two runs.  To keep a log: `2>&1 | tee -i -a gpu.log`.
