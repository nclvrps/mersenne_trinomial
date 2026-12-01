# Round 9 (tsfactor round 13): what to run, in order

This round implements your proposals for the file-based harness:
* several lists on the command line, with per-line degrees and `-u D`;
* `--range`, `--intervals N` and stream mode (`--stdin-timeout`);
* `--workers N` in tsfactor_cpu;
* versions 1.0 and `--version` everywhere;
* `--gpu-gcd` on by default.

There is no new kernel work, so the step-5 survivor is not needed this
time. irred has a one-line plan (`irred/docs/TESTPLAN.md`, round 6).

**Changes you will notice:**
* `-u D` replaces `--skip D`. `--skip` still works as the old spelling.
* A line without a degree ("s" or "s u") needs `-u`; without it the run
  refuses the list. A line's own "uD" always wins over `-u`.
* The old remnants form "s u D" is refused, with a hint.
* tsfactor_gpu uses the GPU gcd unless told otherwise (`--no-gpu-gcd`).
  `--gcd-ntl` and `--ecg-xgcd` also turn it off.
* mersenne_trinomial.py 1.0 no longer writes results.txt or remnants.txt.
  The cpustage<N>.results.txt files are the record.

## 1. Build, selftests, versions

    cd tsfactor/tsfactor
    make
    ./tsfactor_cpu --selftest | tail -1
    ./tsfactor_gpu --selftest | tail -1
    ./tsfactor_cpu --version; ./tsfactor_gpu --version
    ./tsfactor_gpu -? | head -3                  # the usage, exit status 0
    ../factor_ec/factor_ec --version
    ../../coarse_sieve/src/coarse_sieve --version   # wherever you build it

Expect `SELFTEST: all PASS` twice, then `tsfactor_cpu 1.0 (round 13, CPU
build)`, `tsfactor_gpu 1.0 (round 13, GPU build)`, `factor_ec 3.03` and
`coarse_sieve 1.0`.

## 2. Regression (about 10 minutes)

    make regress
    cd ../tests
    ./ts_regress.sh ../tsfactor/tsfactor_gpu
    ./ts_ckpt10.sh ../tsfactor/tsfactor_gpu
    ./ts_lines.sh ../tsfactor/tsfactor_gpu
    cd ../tsfactor

Every script ends in `all PASS`. ts_lines.sh now covers everything in this
round except `--workers`, which is CPU only (the GPU build must refuse
it, and the script checks that). It takes about a minute, because the
stream tests wait a few seconds on purpose.

## 3. Lists and -u at full size (5 minutes)

Three genuine survivors, one gcd each on 3 cores, then the GPU stage on
whatever is left:

    printf '266\n588\n635\n' > l3.txt
    ./tsfactor_cpu 136279841 l3.txt -u 55 --intervals 1 --workers 3 --out c13
    cat c13.results.txt
    ./tsfactor_gpu 136279841 l3.txt c13.results.txt -u 55 --out g13 -v

* **The CPU run:** it ends with `done (3 workers): ...`.
* **The results file:** expect three "s uD" lines. In the sandbox D was
  217–235; on your Zen 2 it shows where one interval ends.
* **The GPU run:** its summary line says how many lines it took from each
  list and that they are known clear beyond -u. Each s begins at D+1.
  588's factor has degree 486.

Then the refusals:

    ./tsfactor_gpu 136279841 l3.txt                    # needs -u: refused
    echo '588 u 279' > old.txt
    ./tsfactor_gpu 136279841 old.txt                   # "s u D": refused, with a hint

## 4. --workers on a slice (optional, 15–30 minutes)

The CPU stage the way you would run it, on a small range:

    ./tsfactor_cpu 136279841 /path/to/out55.survivors.txt -u 55 --maxd 279 \
        --range 0-2000 --workers 6 --out w6
    grep -c . w6.results.txt

* **Timing:** please send the wall time and the count. A survivor takes
  as long as it did under mersenne_trinomial.py with 6 instances.
* **The gain:** the survivors are handed out one at a time, so no core
  waits for the rest of a batch.
* **The block-size line:** it shows m, tuned once in the parent. Under
  this load m may still be 22–25 (the reason for the "u283" lines).

Press Ctrl-C once in the middle, then run the same command again:
* the interrupted survivors are checkpointed and go first;
* nothing is done twice;
* `cut -d ' ' -f 1 w6.results.txt | sort -n | uniq -d` prints nothing.

## 5. Stream mode: the GPU stage following the CPU stage (optional)

Let the GPU stage read the CPU results as they grow. This uses a range of
its own, so step 4 is not redone:

    ./tsfactor_cpu 136279841 /path/to/out55.survivors.txt -u 55 --maxd 279 \
        --range 2000-4000 --workers 5 --out w5 &
    ./tsfactor_gpu 136279841 - --stdin-timeout 600 --out g5 < w5.results.txt

* The factor lines are skipped and each "s u279" is scanned as it
  arrives.
* After the CPU run ends, the GPU run stops 10 minutes after the last
  line, with `no new line within --stdin-timeout; stopping`.

Your pipeline still works without the option, because input then ends at
EOF:

    cat w5.results.txt | grep ' u279$' | ./tsfactor_gpu 136279841 - --out g5b

## 6. A checkpoint of an s already finished (optional, 3 minutes)

    echo 588 > s588.txt
    ./tsfactor_gpu 136279841 s588.txt -u 279 --out k -v    # Ctrl-C after ~10 s
    mkdir -p keep && cp k_r136279841_s588.ckpt* keep/
    ./tsfactor_gpu 136279841 s588.txt -u 279 --out k       # finishes 588
    cp keep/* .
    ./tsfactor_gpu 136279841 s588.txt -u 279 --out k

The last run should have nothing to do. It prints a note, between blank
lines and repeated at the end, that the checkpoint of an s already in
k.results.txt is ignored and not deleted. Round 10 deleted it.

## 7. mersenne_trinomial.py 1.0 (optional, 10 minutes)

    mkdir /tmp/mt && cd /tmp/mt
    cp /path/to/out55.survivors.txt .
    printf 'instances: 2\nbatchsize: 3\n' > mersenne_trinomial.config
    python3 /path/to/mersenne_trinomial.py --cpu --range 500-700 --path /path/to/tsfactor/tsfactor
    python3 /path/to/mersenne_trinomial.py --gpu --range 500-700 --path /path/to/tsfactor/tsfactor

* The CPU stage leaves cpustage0/1.results.txt.
* The GPU stage leaves remnants.results.txt, in one tsfactor_gpu run.
* Neither writes results.txt or remnants.txt.

In the sandbox at r = 4423, the two stages together gave the same 121
results as one full scan.

## 8. What to send back

* From step 1: the version lines.
* From step 3: the three "s uD" lines and the GPU run's summary line.
* From step 4: the wall time, the survivor count and the tuning line.
* Anything unexpected from the other steps.
