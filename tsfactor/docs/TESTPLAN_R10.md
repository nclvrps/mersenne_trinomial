# Round 10 (tsfactor round 14): what to run, in order

This round adds:
* **small checkpoints** (`.ckps`): 17 MB, written next to each `.ckpt` from
  degree 100000 on, resumable at any m on any machine;
* **h-tables rebuilt from x^(2^k)**: minutes instead of hours for a start
  deep in a scan (`s uD` lines, `.ckps` resumes, fine DDF);
* **checkpoint files as lists**, for handing a survivor over;
* **no speculation**: `--pend-max` is gone (accepted and ignored), and the
  GPU build puts up to 4 threads inside each gcd;
* **lines of any length**, so your ALL_RESULTS.txt can be a list.

Versions: tsfactor_cpu / tsfactor_gpu 1.1, factor_ec 3.04, coarse_sieve
1.0.1; irred is unchanged.

## 1. Build, selftests, versions (a few minutes)

    cd tsfactor/tsfactor
    make
    ./tsfactor_cpu --selftest | tail -1
    ./tsfactor_gpu --selftest | tail -1
    ./tsfactor_gpu --selftest | grep -E 'rebuild|small checkpoint'
    ./tsfactor_cpu --version; ./tsfactor_gpu --version
    ../factor_ec/factor_ec --version             # after make in factor_ec
    ../../coarse_sieve/src/coarse_sieve --version   # one line, no WSL2 note

* **Selftests:** `SELFTEST: all PASS` twice. The grep shows three PASS
  lines: the rebuilt table (120 cases), 12 faults caught, and the
  small-checkpoint resumes (40/40).
* **Versions:** `tsfactor_cpu 1.1 (round 14, CPU build)`, `tsfactor_gpu
  1.1 (round 14, GPU build)`, `factor_ec 3.04`, `coarse_sieve 1.0.1`.
* **nvcc:** the build should be warning-free (round 13's `rc` warning is
  fixed).

## 2. Regression (about 15 minutes)

    make regress
    cd ../tests
    ./ts_regress.sh ../tsfactor/tsfactor_gpu
    ./ts_ckpt10.sh ../tsfactor/tsfactor_gpu ../tsfactor/tsfactor_cpu
    ./ts_lines.sh ../tsfactor/tsfactor_gpu
    ./ts_ckps.sh ../tsfactor/tsfactor_gpu ../tsfactor/tsfactor_cpu
    cd ../tsfactor

* **`make regress`** now runs the new ts_ckps.sh too.
* **Expect:** every script ends in `all PASS`.
* **New in ts_regress:** a `rebuild` row (every table rebuilt), and the
  fault sites `rby` and `rbt`.
* **New in ts_lines:** a 3 MB result line.

## 3. The GPU stage without speculation (2 minutes)

Step 3 of R9 again, with no `--pend-max`:

    ./tsfactor_gpu 136279841 l3.txt c13.results.txt -u 55 --out g14 -v

(`l3.txt` and `c13.results.txt` are R9's; recreate them as in TESTPLAN_R9
step 3 if they are gone.)

* **Expect:** about 29-31 s per survivor, as R9's `--pend-max 1` run.
* **Banner:** `r=136279841 -u 55 m=42 gcd-mt=4` (it was gcd-threads=3
  pend-max=4).
* **Please send:** the three `gcd ... took` times. With 4 threads inside
  the gcd instead of 3 they may be a little shorter than R9's 19-21 s.

## 4. Tables rebuilt from x^(2^k), against irred (10 minutes)

s = 12338357 has no factor below r/3, and irred printed its residues, so
both the rebuilt table and its x^(2^k) can be checked.

**4a. At k = 30000, both ways** (near the break-even, ~38000 degrees):

    echo "12338357 u29999" > d30k.txt
    ./tsfactor_gpu 136279841 d30k.txt --m 42 --maxd 30100 --rebuild-from 1 --out rb1 -v
    ./tsfactor_gpu 136279841 d30k.txt --m 42 --maxd 30100 --rebuild-from 99999999 --out rb2 -v

(`--m 42` keeps the block size of the timings below; without it the
`--maxd` block-size rule may pick a smaller m for so short a scan.)

* **The first run (rebuilt):** expect `Exponentiation took ... (h-table
  rebuilt from x^(2^30000), residue 97b488763a1f6c36)`. That residue is
  irred's at iteration 30000 (irred TESTPLAN_R5 step 3).
* **The second run (by Frobenius steps):** the old way, about 30000 x 42
  squarings.
* **Both** end with the same `12338357 u30...` line.
* **Please send:** the two `Exponentiation took` times. The model predicts
  ~140 s and ~155 s.

**4b. At k = 10^6** (the default choice rebuilds there):

    echo "12338357 u999999" > d1m.txt
    ./tsfactor_gpu 136279841 d1m.txt --m 42 --maxd 1000100 --out rb3 -v

* **Expect:** `Exponentiation took ~250 s (h-table rebuilt from
  x^(2^1000000), residue 2f0ad6f634e15d82)`. That is irred_gpu's residue
  at iteration 1000000 (irred `logs/TESTPLAN_R4/irred_gpu_12338357.log`).
* **The old way** would have taken ~85 minutes.

## 5. Small checkpoints and a hand-over (20 minutes)

From the start of 4b, with a checkpoint every minute:

    ./tsfactor_gpu 136279841 d1m.txt --ckpt-mins 1 --out alice -v

Let it scan for 3-4 minutes after the `Exponentiation took` line, then
press Ctrl-C once.

    ls -la alice_r136279841_s12338357.ckp*

* **Expect:** a `.ckpt` of ~700 MB and a `.ckps` of ~17 MB (and their
  `.1`/`.2`).

Now hand only the small one to "bob", another --out (it could be another
machine):

    ./tsfactor_gpu 136279841 alice_r136279841_s12338357.ckps --m 36 \
        --maxd 1030000 --out bob -v

* **Import:** it says `small checkpoint of s=12338357 at degree ... ->
  bob_r136279841_s12338357.ckps` and `resumes from ... .ckps at degree
  ...: the h-table is rebuilt there first`.
* **Resume:** it gives the part of the interval alice had scanned its gcd
  (`Interval ...  (scanned before the small checkpoint)`). Then it
  rebuilds the table at bob's own m = 36 where alice stopped (around
  1.02 million) and scans on.
* **Rerun:** press Ctrl-C once while bob scans, then run the same command
  again. Expect `not copied: bob_r136279841_s12338357.ckps is at degree
  ..., as far or further`: bob continues from his own checkpoint, to
  1030000, and writes `12338357 u103....`.
* **Cleanup:** bob's checkpoints are gone at the end; alice's files are
  untouched.

Then delete alice's files (or finish her run).

## 6. Optional: two GPU processes on one card (30-45 minutes)

The GPU idles during each gcd, about 20 s of a shallow survivor's 30 s.
Two processes on disjoint ranges might keep it busier. This runs the GPU
stage straight from degree 55 on the 62 survivors below 2000 (R9 step 4's
range):

    time ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-2000 --out one
    time (./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 0-1000 --out two_a &
          ./tsfactor_gpu 136279841 out55.survivors.txt -u 55 --range 1000-2000 --out two_b;
          wait)

* **Please send:** both wall times, and `nvidia-smi` memory with two
  processes (each needs ~2.6 GB).
* **If the pair is clearly faster,** a GPU `--workers` is worth building.
* **Then try the pair with `--no-gpu-gcd`,** so that the gcds stay off the
  GPU.

## 7. Your examples

* **The long line:**

      ./tsfactor_gpu 136279841 ALL_RESULTS.txt -u 55 --out remnants -v

  It should start scanning instead of refusing line 231381. Ctrl-C is
  fine once it does.
* **Ctrl-C during a gcd:** it says `[interrupt: the gcd in progress
  finishes first, ...]`.
* **Ctrl-C twice:** it exits at once (status 130).

## 8. What to send back

* From step 1: the version lines, and anything nvcc prints.
* From steps 3-6: the times asked for.
* Anything unexpected.
