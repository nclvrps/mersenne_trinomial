# Quickstart: factoring x^r + x^s + 1 for a range of s

This walk-through uses r = 136279841. It needs the programs of tsfactor
round 13 (tsfactor_cpu/tsfactor_gpu 1.0) or later. The pipeline is:

1. coarse_sieve removes every s with a factor of degree ≤ 55 and leaves
   `out55.survivors.txt`.
2. tsfactor_cpu scans the survivors from degree 56 up to about 279.
3. tsfactor_gpu continues the rest from where the CPU stage stopped.
4. check-ntl verifies every reported factor.

Every program writes plain text lines, and each kind of line can be read
back by the next program:

    s d p<hex>     the least factor has degree d (the hex digits are its
                   numerically least mask)
    s uD           no factor of degree <= D (the scan stopped there)
    s primitive    no factor up to the Swan bound (irreducible; primitive
                   because 2^r - 1 is prime)

## 1. Build and test

You need gf2x and NTL libraries built from source (the distribution packages are
about 10 times slower), g++, and the CUDA toolkit for the GPU build.

The [libmisc subdirectory](../libmisc/) provides tips for compiling
gf2x, NTL, and GMP libraries from source,
as well as patches that are needed to permit proper tuning of gf2x version 1.3.99.
This has only been tested on Ubuntu 26.04

    git clone https://github.com/nclvrps/mersenne_trinomial
    cd mersenne_trinomial/tsfactor/tsfactor
    make                          # tsfactor_cpu; tsfactor_gpu if nvcc is found
    ./tsfactor_cpu --selftest | tail -1     # SELFTEST: all PASS
    ./tsfactor_gpu --selftest | tail -1
    ./tsfactor_gpu --version                # quote this in bug reports

## 2. The CPU stage

The following scans the survivors with s below one million, on 6 cores,
up to degree 279:

    ./tsfactor_cpu 136279841 out55.survivors.txt -u 55 --maxd 279 \
        --range 0-1M --workers 6 --out cpu

* `-u 55`: the lines of the survivors file are bare `s` values, known
  clear to degree 55.
* `--maxd 279`: stop each s after degree 279 and write `s u279`. With
  `--intervals 1` instead, each s stops after one gcd, wherever the
  schedule puts it (217–235 on the sandbox's Xeon).
* `--workers 6`: 6 survivors at once, about 1.2 GB of RAM each.
* `--range 0-1M`: s in [0, 1000000). `--range` may be repeated, and also
  takes forms like `5M-5.5M`.
* Results go to `cpu.results.txt`: factors of degree ≤ 279 and `s u279`
  lines.

## 3. The GPU stage

    ./tsfactor_gpu 136279841 cpu.results.txt --range 0-1M --out gpu

The factor lines in `cpu.results.txt` are skipped. Each `s u279` line is
scanned from 280 up to its factor (or to the Swan bound r/3). No `-u` is
needed because every line carries its degree.

tsfactor_gpu works on several survivors at once (version 1.4: four if they
leave 1 GB of the GPU's memory free, else three if they do, else two, else
one; `--workers N` chooses).  On an 8 GB card that is three; four fit
there too, and were 10% faster in one test, if the desktop needs little
GPU memory.  The workers take turns: one scans on the GPU while the
others wait for their gcds on the CPU, so the GPU is not idle during gcds.
Each worker needs its own GPU memory, about 1.7 GB at r = 136279841.
The memory is checked once, before the workers start, and a `--workers N`
that does not fit is refused.  Close other programs that hold GPU memory
first: under WSL2 an overfull card does not fail, it crawls.

To have the GPU stage follow the CPU stage while it runs, read the CPU
results as they grow:

    ./tsfactor_gpu 136279841 - --stdin-timeout 3600 --out gpu < cpu.results.txt

This stops after an hour without a new line; `--stdin-timeout 0` never
stops.

## 4. Interrupting and resuming

Press Ctrl-C (or send SIGTERM). The survivor in progress is checkpointed
(`PREFIX_r<r>_s<s>.ckpt`) and the program exits; if a gcd is running, it
finishes first (up to a minute), and Ctrl-C a second time exits at once.
Run the same command again and it skips everything already in its results
file and resumes the checkpointed survivors first.

* **Long runs:** a survivor can take days. That is normal, and a factor
  of very high degree is worth having (the record is d = 19865299 for
  r = 74207281 and s=9788851).
* **Skipping a survivor:** leave it out of the list or the `--range`. Its
  checkpoint is kept for later, and the program says so.
* **Keeping a log:** `./tsfactor_gpu ... 2>&1 | tee -i -a gpu.log`.  The
  `-i` keeps tee running through the Ctrl-C, so the log gets the wind-down
  too (checkpoints written, the summary).  Without it the log ends at the
  Ctrl-C, but the run still stops as above (from version 1.4; before, the
  closed pipe ended it in mid-block, without its checkpoints).  Closing the
  terminal stops a run the same way, unless it was started under `nohup`
  (or runs in tmux or screen).
* **Small checkpoints:** past degree 100000 a `.ckps` (17 MB) is written
  next to each `.ckpt` (~700 MB on a GPU).  It resumes on any machine,
  GPU or CPU, just more slowly: the table is rebuilt first, about 2 minutes
  per million degrees on an RTX 2070 SUPER (20 minutes at degree 9.6
  million).  To park a survivor cheaply, delete its `.ckpt*` files and keep
  the `.ckps*`.
* **Handing a survivor over** (for instance after irred showed it
  reducible): give the `.ckps` to someone else.  They run it as a list:

      ./tsfactor_gpu 136279841 alice_r136279841_s12345.ckps --out bob

  It is copied to their own --out and resumed.  If their run is
  interrupted, the same command again resumes their own checkpoint.

## 5. Checking the results

    cat cpu.results.txt gpu.results.txt | grep -v ' u' | sort -n -u > factors.txt
    (cd ../../check-ntl && make)
    ../../check-ntl/check-ntl 136279841 < factors.txt
    cut -d ' ' -f 1 factors.txt | sort -n | uniq -d         # s listed twice: none

check-ntl ends with `Read N trinomials (M primitive or unknown)`. A factor
that does not divide stops it with an error and exit status 1.

For a finished range, check its coverage as well. Merge the complete
factors file (coarse_sieve's factors of degree ≤ 55 plus these, without
duplicates), take its sorted s values (`cut -d ' ' -f 1 | sort -n`), and
compare them with `seq A B-1`. They must be identical: no s missing, none
twice.

## 6. A primitive candidate

When tsfactor_gpu prints `*** PRIMITIVE TRINOMIAL CANDIDATE ***`, check it
independently. For example:

    cd ../../irred && make && build/irred_gpu 136279841 12338357

This takes about 4 hours on an RTX 2070 SUPER, or 2–3 days with
irred_cpu.

## Options worth knowing

    -u D               degree known clear for lines without one ("s")
    --range A-B        only s in [A, B); repeatable
    --maxd D           stop each s after degree D ("s uD")
    --intervals N      stop each s after N gcds ("s uD")
    --workers N|auto   N survivors at once (tsfactor_gpu: sharing the GPU;
                       its default, auto, picks 4, 3, 2 or 1 by GPU memory)
    --stdin-timeout N  stream mode: read standard input as it arrives
    --out PREFIX       PREFIX.results.txt, checkpoints PREFIX_r*_s*.ckpt
    --version, --help

All options: `./tsfactor_cpu --help`. The record of how everything works
is in `tsfactor/docs/tsfactor_handoff.md`.
