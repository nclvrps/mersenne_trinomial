# Round 8 (tsfactor round 12) — what to run, in order

The main item: irred's squaring kernels in the GPU build. Also:
* the rename to tsfactor_gpu;
* result lines "s uD" (the degree a give-up reached), and survivor lists
  whose lines say how far each s is known clear;
* mersenne_trinomial.py driving tsfactor_cpu;
* factor_ec --help.

irred has its own short plan (`irred/docs/TESTPLAN.md`, round 5).

**Before you start: the names changed.** The GPU build is now
`tsfactor_gpu` (source `tsfactor_gpu.cu`). Delete the old `tsfactor` binary
so that no script runs it by mistake. The shared headers moved to the
top-level `include/` directory, so build from a full clone.

## 1. Build and selftests

    cd tsfactor/tsfactor
    rm -f tsfactor
    make
    ./tsfactor_gpu --selftest | grep -E 'squaring|backend|SELFTEST'
    ./tsfactor_cpu --selftest | tail -1

Expect:

    squaring: 4 kernels + legacy vs host (7170 cases)  PASS
    CPU backend == GPU backend, step by step (10 cases, all kernels) PASS
    SELFTEST: all PASS

The squaring suite checks each kernel twice. In the second check, the
words after the input hold garbage. The wide kernels read up to 5 words
past a polynomial, and the result must not depend on them. Inside an
h-table those words are the next slot.

## 2. Regression (a few minutes)

    make regress
    cd ../tests
    ./ts_regress.sh ../tsfactor/tsfactor_gpu
    ./ts_lines.sh ../tsfactor/tsfactor_gpu
    cd ../tsfactor

All four end in `all PASS`. `make regress` now also runs the new
`ts_lines.sh` on tsfactor_cpu.

## 3. The squaring kernels at full size (1 minute)

    ./tsfactor_gpu --bench 136279841 588 2>&1 | head -12

The first lines time every squaring path:
* `legacy`;
* `fused` (the round-11 kernel, 0.200 ms on your card);
* `k2`, `k4`, `k8`.

irred_gpu measured k2 0.133 ms, k4 0.137 and fused 0.240. Please send these
lines, plus the `recommended m` line at the end of the bench.

## 4. The step-5 survivor once more (3 minutes)

    echo 12337659 > one.txt
    ./tsfactor_gpu 136279841 one.txt --skip 262 --gpu-gcd --gcd-threads 1 \
        --pend-max 1 -v -v -v --no-ckpt --out r8

What to look at:

* `GPU squaring kernel: k2 0.1.. ms (fused 0.2.., k4 ..., k8 ...)`: the
  choice made at start (`--sq-kernel NAME` pins one);
* `tuning: FFT fused tlv=3 blv=3 maxch=0, m=...`. Round 11 had m = 34 and
  t_sq 0.200 ms. With t_sq near 0.12 ms, I expect m near 44, because m
  follows sqrt(t_mul / t_sq);
* `per term` in the `squares/products` lines. Round 11 took 0.013 s
  (12.95 ms per degree); I expect about 0.0105.

**Halving the squaring time does not halve the scan.** At the best m, a
degree costs m·t_sq + t_mul/m, which is about 2·sqrt(t_sq·t_mul), so the
saving is about 1 − 1/sqrt(2), around 20–25%. The products (228 ms each)
are unchanged.

The result line must still be `12337659 5816 p11a...`. The total was
192.8 s in round 11; I expect about 170 s, because the four gcds (~74 s)
do not change. The deeper a survivor, the closer the saving gets to the
per-degree figure.

Larger m also means larger state, all of it linear in m:
* the h-tables: about 1.5 GB of GPU memory at m = 44;
* the host snapshots;
* the checkpoints: about 750 MB each.

`mem_report` prints the GPU memory and the snapshot sizes at start.

## 5. The "s uD" lines, by hand (2 minutes)

    echo 588 > s588.txt
    ./tsfactor_cpu 136279841 s588.txt --skip 55 --maxd 279 --out c588 -v
    cat c588.results.txt                       # 588 u279
    ./tsfactor_gpu 136279841 c588.results.txt --skip 55 --gpu-gcd \
        --gcd-threads 1 --pend-max 1 -v -v --no-ckpt --out g588

The second run should print the following:

    1 survivors from c588.results.txt (1 known clear past --skip 55)
    (s=588 is known to have no factor of degree <= 279)
    Interval 280..

It should end with 588's factor (or `irreducible`/`primitive`, if 588
had none).

Then check that your checkers accept the new lines:

    (cd ../../check-ntl && make)
    ../../check-ntl/check-ntl 136279841 < c588.results.txt
    python3 ../../check-ntl/verify_gf2_trinomial.py 136279841 c588.results.txt

check-ntl has your strncmp change, plus `%11s` in that scanf: a longer
token would otherwise overrun `str[12]`.

## 6. mersenne_trinomial.py with tsfactor_cpu (optional, ~10 minutes)

Use a scratch directory. The script uses the current directory's config
file and its survivors file.

    mkdir /tmp/mt && cd /tmp/mt
    cp /path/to/out55.survivors.txt .
    printf 'instances: 2\nbatchsize: 3\n' > mersenne_trinomial.config
    python3 /path/to/mersenne_trinomial.py --range 500-700 --path /path/to/tsfactor/tsfactor
    python3 /path/to/mersenne_trinomial.py --range 500-700 --path /path/to/tsfactor/tsfactor --tsfactor

* **The CPU stage (first command):** two tsfactor_cpu processes, with
  prefixes cpustage0 and cpustage1. Factors go to results.txt and the others
  to remnants.txt as "s u279".
  * `--cpu-program factor_ec` gives the old behaviour; its remnants look the
    same.
  * The script used to add maxd to factor_ec's "s primitive" lines. It still
    does: factor.cpp says "primitive" when -maxd stops it.
* **The GPU stage (second command):** it reads the remnants, in either the
  old "s u 279" form or "s u279", and runs tsfactor_gpu. Use
  `--gpu-program` for another binary.

In the sandbox, at r = 4423, the CPU stage gave identical results.txt and
remnants.txt with tsfactor_cpu and with factor_ec. CPU stage plus GPU
stage gave the same results as one full scan.

## 7. factor_ec --help

    ../factor_ec/factor_ec --help      # the usage text, exit status 0 (also -h, -?)

## 8. What to send back

* The lines from step 3.
* From step 4: the kernel line, the tuning line, the per-term times and
  the total time.
* Anything unexpected from the other steps.
