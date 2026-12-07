# tsfactor: synthesis of factor.cpp + trinomial_scan — handoff document

The complete record of tsfactor, rounds 1–17 (newest at the end).  This
file is the durable cross-session reference; update it every round.  Parts
A–E are round 1's design and are kept as written; later rounds say where
they changed things.

Pipeline (as of round 17; was coarse_sieve_wide → tsfactor → factor.cpp):

    coarse_sieve (GPU)            every factor of degree <= 55
        -> out55.survivors.txt    one s per line (~3% of the s)
    tsfactor_cpu (CPU stage)      degrees 56..~279: -u 55 --maxd 279 (or
                                  --intervals 1), --workers N on one machine
        -> PREFIX.results.txt     "s d p<hex>" (least factor) | "s uD"
    tsfactor_gpu (GPU stage)      from D+1 to the factor or the Swan bound;
                                  up to 4 workers on one GPU by default (rounds 16-17)
        -> PREFIX.results.txt     "s d p<hex>" | "s primitive"/"s irreducible"
    irred_gpu / irred_cpu         independent check of any primitive candidate
    check-ntl                     verifies every reported factor divides
    (factor_ec: the checked factor.cpp, kept as the reference; "s rA-B",
    never seen, would go to factor.cpp)

Every program reads the others' files: a list line may be "s", "s uD" or a
result line, so survivor, results and remnants files are interchangeable
lists (round 12–13).  A checkpoint file is a list too (round 14): that
is how a survivor changes hands.  The programs are the harness
(docs/quickstart.md at the top level); mersenne_trinomial.py, which ran
the two stages in one directory, is in deprecated/.

Target: r = 136279841, s in [1, floor(r/2)], smallest-degree factor of
x^r + x^s + 1 over GF(2), ties broken by numerically least mask.
Reference hardware: RTX 2070 SUPER (8 GB, CC 7.5, ~448 GB/s), 6-core
Zen 2, and cloud T4s; future: community consumer GPUs.

---------------------------------------------------------------------------
## Part A. What factor.cpp actually does (decoded from source)

This is the information the earlier chat lacked, and it changes the
design completely.  Source: gf2x/apps/factor.cpp (v2.01, GPL) +
halfgcd.cpp, now in hand and built successfully in the sandbox
(`apt install libntl-dev libgf2x-dev libgmp-dev`, then
Makefile_gf2x_apps_factor).

### A1. The double-blocking algorithm ("multi-level blocking DDF",
Brent-Zimmermann 2008, implemented in the k > k0 branch)

Per candidate-degree block of m consecutive degrees [i, i+m-1], factor
does NOT compute one Frobenius iterate + one modmul per degree the way
trinomial_scan does.  Instead it maintains an **h-table of m residues**

    h[j] = e_{j+1}( y_0, ..., y_{m-1} ),   y_t = x^(2^(i+t)) mod T,

the elementary symmetric functions of the m Frobenius iterates covering
the block.  Then:

1. **Block polynomial by Horner, no FFT muls:**
       C = x^m + h[0] x^(m-1) + ... + h[m-1]
         = prod_{t=0}^{m-1} (x + x^(2^(i+t)))  (mod T)
   built with m mul-by-x-mod-T (1-bit shift + 2-bit fixup, linear) and
   m XORs.  An irreducible f, deg f = d, divides (x + x^(2^c)) iff
   d | c, so C captures exactly degrees [i, i+m-1].
2. **Advance the whole block by m degrees with squarings only:**
   y_t -> y_t^(2^m) is Frobenius, and e_k(y^(2^m)) = e_k(y)^(2^m), so
       h[j] <- h[j]^(2^m)   (m fastsqr each, m^2 per block).
3. **One FFT-sized modmul per block** to fold C into the interval
   accumulator A <- A*C mod T (factor materializes q block C's and
   multiplies them with an OpenMP product tree; the count is the same:
   q big muls per interval of q*m degrees).
4. One FastGCD(A, T) per interval (interval = q blocks; q grows
   linearly, q_j = j*q0 with -f 1), then CanZass on the (small)
   interval gcd to extract the least-degree, lex-least factor.
   "Lex-least" = numerically least mask; the flip machinery only
   compensates for factor's internal reciprocal-trinomial trick.

**Per-degree cost = m squarings + 1/m modmuls** (+ trivial linear ops
+ amortized GCD).  fastsqr (BLZ 2003 in-place reduce+interleave, needs
r,s odd, ~60 MB traffic) is ~12 ms at r=136279841 on Zen 2; gf2x's
modmul is ~0.9 s there.  With Gord's -m 14 -q 15: 14*12ms + 0.9/14 =
0.168 + 0.064 ~= 0.233 s/degree, matching the production logs
(0.17-0.26 s/term; first-interval 0.169 = squarings only, later
intervals ~0.21-0.24 as the modmul share stabilizes).  m_opt =
sqrt(t_mul/t_sqr) ~= 8.7 on that CPU; factor's own -m auto-calibration
does exactly this measurement (see choose_m in main()).

### A2. Other facts worth keeping

- **Exponentiation** (the 6.28 s line) = init_h: Pascal-triangle build
  of the m elementary symmetric functions of (x^(2^0..2^(m-1))), then
  k*m squarings to shift to the first block.  m(m-1)/2 + k*m fastsqr.
- **Interval schedule:** q_j = j*q0 (-f 1), interval length q_j*m,
  memory = q * r/8 bytes because factor stores all q block C's for the
  OpenMP tree (this is what -z limits: -z 720 ~ 16 GB).  We accumulate
  incrementally on GPU, so this memory wall does not exist for us.
- **-z q1:** if the next interval's q would exceed q1, print "s u" and
  stop.  Gord wants an additional -Z q1 = cap q, keep scanning.
- **fineDDF:** if an interval gcd has degree >= 2*r^(2/3) (~530k for
  our r) and >= 2k and q > 1, factor bisects the interval (halving q,
  restoring h from a saved copy `hold`) before CanZass, to keep
  CanZass cheap.  Rare; must be replicated for robustness.
- **Swan:** for r ≡ ±1 (mod 8) and (s even, s ∤ 2r) or (s odd,
  (r−s) ∤ 2r), the trinomial has an odd number of irreducible factors,
  hence a factor of degree <= r/3: rhigh = r/3 (both sample logs show
  45426613 = floor(r/3)).  Else rhigh = r/2.  Condition is
  flip-invariant.
- **Flip:** factor flips to the reciprocal trinomial when 2s > r
  (cheap NTL rem) and/or to make s odd (fastsqr requirement), and
  un-flips the output mask by printing it reversed.  Working directly
  on the original trinomial with a parity-agnostic squaring kernel
  gives byte-identical output with no flip logic at all (our GPU
  spread+fold squaring has no parity constraint, and input s <= r/2
  always).  Keep this in mind if the BLZ-style odd-s squaring kernel
  is ever ported for its 2-3x traffic advantage: that would reintroduce
  flip for even s.
- **Small-degree phase** (k <= k0 <= 64): gcd(x^(2^k)+x, T) computed as
  gcd(x^K+1, x^(r mod K)+x^(s mod K)+1), K = 2^k−1 — tiny.  Irrelevant
  for us (survivors are pre-filtered; we require --skip and start
  blocking at skip+1) but useful for selftests.
- **halfgcd.cpp FastGCD**: subquadratic HGCD over gf2x mul_gen.  NTL's
  own GCD (what gf2_gcd_ntl.cpp calls) is also HalfGCD-based and
  measured comparable (62 s vs 65 s at r=136279841 on Zen 2).  Either
  backend is fine; we use NTL's via the existing glue.

### A3. The apples-to-oranges correction

The earlier chat's verdict "gf2x 0.183 s/term beats GPU modmul 0.492 s"
compared factor's **per-degree** cost (mostly squarings) against the
GPU's **per-modmul** cost.  factor performs only ~1/14 modmul per
degree.  Once tsfactor adopts the same blocking, the GPU modmul is
amortized identically and the comparison becomes: GPU squaring
(0.69 ms measured, ~0.15 ms achievable fused) vs CPU fastsqr (12 ms),
and GPU modmul (492 ms today) vs gf2x (~0.9 s single-core).  The GPU
wins both legs on current kernels; the earlier program simply lacked
the blocking.

---------------------------------------------------------------------------
## Part B. tsfactor design (implemented this round)

One new source file `tsfactor.cu` reusing the validated headers
(gf2_cantor_core/engine/cuda.h, gf2_trinomial_cuda.h, gf2_gcd.h,
gf2_gcd_ntl.cpp, cuda_emul.h).  trinomial_scan.cu remains untouched
for comparison.

### B1. Scan core (per s)

    state: h[0..m-1] device residues (17 MB each), accumulator A,
           block poly C, spread/fold scratch, FFT buffers
    init:  Pascal-triangle e_j of (x^2^0 .. x^2^(m-1)), then
           (skip+1) batched squaring steps        [init_h equivalent]
    per block (m degrees):
           C <- fused Horner over h (single gather kernel + tail fixup)
           A <- A * C mod T          (Cantor FFT modmul, 1 per block)
           h[j] <- h[j]^(2^m) all j  (m batched fused-squaring steps)
    per interval (q blocks, q_next = q + q0 by default):
           D2H copy of A (17 MB) -> GCD thread pool (NTL), speculative
           continue; verdicts consumed strictly in order
    hit:   CanZass on interval gcd -> least degree + least mask
           (existing factor_min_degree_ntl); if deg(gcd) >= fineDDF
           threshold, bisect the interval first (B4)
    stop:  factor found | k > rhigh (Swan-aware) | maxd | -z trip

### B2. Kernels (new this round, all gather-form, emulation-safe)

- `k_horner_fused`: C = x^m XOR_j (h[j] << (m-1-j)), one pass, m*17 MB
  read + 17 MB write; degree can reach r+m-2, so a tiny tail kernel
  folds the top m-1 bits (x^(r+e) = x^(s+e) + x^e) and sets bit m.
  Requires m <= 64 (single-word shifts).
- `k_sqspread_multi` / fold passes batched over the m h-slots (grid.y
  = slot): the m Frobenius chains are independent, so each of the m
  sequential steps squares all m residues in one launch (3 launches
  per step vs 3m unbatched).
- `k_square_fused_multi`: OPTIONAL single-pass composition of
  spread+fold1+fold2 (each output word gathers <= ~9 shifted spread
  words, each spread word = Morton expansion of half an input word);
  ~34 MB traffic vs ~165 MB for the 3-kernel path.  Selftest A/Bs it
  against the 3-kernel path; `--legacy-sq` forces the old path.
  [STATUS: see Part E]
- mul path unchanged: k_pack, CudaFFT fwd/inv, k_pointwise,
  k_overlap_add, k_fold_pass reduction.

### B3. GCD pipeline

GcdPool from trinomial_scan (in-order verdict consumption, speculative
scan-ahead, non-blocking discard of stale jobs on hit, shared_ptr
modulus ownership) carried over intact.  Pinned host staging for the
17 MB A copies.  Pool size --gcd-threads (default: min(4, cores-1)).
Backends: NTL GCD (production) or naive Euclid (selftests, no NTL).

### B4. fineDDF / huge-gcd localization (rare path)

If deg(interval gcd) >= max(2*m*q0, 2*r^(2/3)) [--canzass-max to
override]: recompute h at the hit interval's start (init_h cost, GPU),
then replicate factor's bisection: hold = h copy; scan first ceil(q/2)
blocks, gcd; if hit recurse into it (h <- hold) else advance (k +=,
q = floor(q/2)); stop when deg(gcd) < threshold or q == 1; then
CanZass.  Extra transient memory: one hold set (m x 17 MB).  Steady
state keeps NO h snapshots.

### B5. Checkpoint / resume

- Results file (append + fsync per s) is the source of truth for
  COMPLETED s; resume skips s already present.
- Checkpoint = state of the in-progress s at a **verified** point (all
  earlier intervals' gcds returned trivial):
      header {magic, version, r, s, m, q-schedule state, k_iv, blk},
      h[0..m-1], and (iff blk > 0) A; CRC32 per section.
- Every interval start, h is snapshotted device->host (async) into a
  small ring tagged (k_iv, q); a ring entry becomes checkpointable
  when the in-order verdict frontier reaches k_iv.  The periodic
  writer (--ckpt-mins N, default 15) prefers a mid-interval snapshot
  {h_now, A_now, blk} when the current interval's predecessors are
  already verified (usual case: gcd latency 65 s << late-interval
  scan time), else falls back to the newest checkpointable ring entry.
- SIGINT/SIGTERM: finish the current block, write a checkpoint (same
  rules; no gcd drain by default — losing the speculative tail is
  bounded by pipeline depth), then exit.  Rotation .ckpt -> .ckpt.1 ->
  .ckpt.2, write-tmp-fsync-rename, resume tries newest-first with CRC
  validation, matching the coarse_sieve conventions Gord relies on.
- Mid-interval resume restarts at (k_iv, blk) exactly; the q growth
  sequence state (q, f0) is stored so schedules continue identically.

### B6. CLI (differences from both parents)

    tsfactor <r> <survivors.txt> [options]
      --skip D        REQUIRED: no factors of degree <= D exist (36/37)
      --maxd D        stop scanning above D (emit "s u")
      --m M           block size (default: auto-benchmark, even, 8..64)
      --q0 N          first-interval block count (default ceil(600/m))
      --f {0|1}       interval growth: 0 = constant q0, 1 = linear (dflt)
      -z Q | -Z Q     factor-compatible: give up at q > Q ("s u") vs
                      cap q at Q and continue (mutually exclusive)
      --out PREFIX    PREFIX.results.txt (+ .ckpt*)  [default: ts]
      --ckpt-mins N   periodic checkpoint interval    [default: 15]
      --gcd-threads N
      --device N      CUDA device (multi-GPU: run one process per GPU
                      on a split survivor file; nothing shared)
      --canzass-max D fineDDF threshold override
      --legacy-sq     3-kernel squaring path (A/B, fallback)
      -v[v[v]]        factor-style timing lines per interval
      --selftest | --bench [r [s]]

  Verbose output mirrors factor's:
      Current q 15 / Interval 37..246: / squares/products took ... per
      term ... / gcd took ...   with gcd lines arriving asynchronously
      (tagged by interval) plus a per-s summary.

### B7. Performance model (2070 SUPER numbers)

    per-degree ~= m * t_sqr + t_mul / m        [+ Horner ~0.05 ms]
    t_sqr: 0.69 ms measured (3-kernel), ~0.15-0.2 ms fused (predicted)
    t_mul: 492 ms measured (unfused Cantor FFT, n = 2^24)

    m_opt = sqrt(t_mul/t_sqr):  ~27 today -> per-degree ~37 ms
                                ~50 fused -> per-degree ~20 ms
    factor.cpp on the 6-core Zen 2: 0.233 s/degree single-core; the
    squaring 72% is serial per s, so a single deep s runs at ~0.19-0.23
    s/degree regardless of cores.  GPU speedup on the deep tail: ~6-10x
    per box today, ~2x more with fused squaring, ~2-3x more again if
    the FFT traffic fusion ever lands.
    Easy-survivor throughput is gcd-bound either way (~1.0-1.6 full
    GCDs/survivor floor, 62-65 s each on one core); the GPU frees all
    cores for GCDs and the speculative pipeline hides their latency.
    Roughly half the total remaining work (in degree-mass) sits in the
    d > ~4*10^4 tail, which is where the GPU advantage is largest.

    VRAM at m=24: h 408 MB + scratch/FFT ~570 MB + A/C ~35 MB ~= 1.0 GB
    (hold transient +408 MB).  8 GB cards can host m = 64 if the bench
    ever favors it.

---------------------------------------------------------------------------
## Part C. Optimization roadmap (post-v1, in priority order)

1. **Fused squaring kernel** (single-pass gather; 4-5x traffic cut on
   the dominant cost).  Implemented behind a flag this round; needs
   hardware A/B: `tsfactor --bench 136279841` prints both.
2. **Shared-memory FFT passes** (radix-2^g tiles with __syncthreads,
   ~24 levels in 3-5 memory passes).  The register-tile Taylor-cascade
   fusion REGRESSED 5-9% on hardware (register spill / DRAM locality;
   hybrid routing keeps legacy kernels for large strides) — do NOT
   resurrect it as-is; shared-memory tiling is the correct successor.
   Requires upgrading cuda_emul.h to phase-synchronous block emulation
   (run threads of a block in lockstep segments between barriers) or
   validating those kernels on hardware only.  Payoff: t_mul 492 ->
   plausibly 100-150 ms; moves m_opt up and per-degree toward ~8-12 ms.
3. **Cross-s pipelining**: round-robin 2-4 s values on one GPU so easy
   survivors' gcd latency is hidden by other s's scan work (h-sets are
   400 MB each — fits).  Big win only for the easy masses; measure
   first whether gcd CPU throughput, not latency, is the binding
   constraint on the target box (6-core: likely yes -> this buys less).
4. **Hybrid GPU HGCD** (host recursion, device muls above ~10^5 bits):
   est. 8-15 s/gcd vs 62 s, but contends with scanning for the GPU.
   Only worth it if boxes are CPU-starved (community machines with
   8 GB GPUs often have 6-8 cores; revisit with real telemetry).
5. **BLZ odd-s squaring port** (~60 MB traffic, needs flip logic for
   even s): only if (1) underdelivers; the fused gather already gets
   most of the win without parity constraints.
6. Overlap h-update chain with the block modmul on separate streams
   (both saturate bandwidth, so expect <10%; free to try).

---------------------------------------------------------------------------
## Part D. Validation assets

- `factor` builds in the sandbox against apt NTL/gf2x; NTL here is NOT
  gf2x-backed (slow muls, correct results) — fine for oracles, do not
  benchmark it.
- 136279841_00M.log: full reference for s < 1.5e6 (951208 entries with
  d <= 36; 46998 with 37 <= d <= 1000; 1714 with d <= 2e4; 79 above).
  Spot-checked masks re-verified by an independent Python divisibility
  check (x^r + x^s + 1 ≡ 0 mod f) — 3/3 pass.
- Planned/implemented selftests (CPU emulation, no GPU needed):
  (a) blocked scanner vs per-degree naive oracle, r=4423, many s,
      multiple (m, q0), interval-edge hits, "u" cases, tie cases;
  (b) exact-output diff vs the real factor binary at r=44497 over an
      s range (same skip), including flip-parity s values;
  (c) checkpoint/resume equivalence: kill mid-interval, resume, diff;
  (d) fineDDF forced via tiny --canzass-max;
  (e) fused-vs-legacy squaring bit-identity across many (r, s) parities;
  (f) Horner-fused vs mulx/XOR reference bit-identity.
- Hardware validation (Gord): `--bench 136279841 <s>` component times;
  selftest on GPU; then a slice of real survivors re-checked against
  factor and/or verify_gf2_trinomial.py.

---------------------------------------------------------------------------
## Part E. Round-1 status inventory  [UPDATE EVERY ROUND]

DONE this round:
- factor.cpp fully decoded (Part A); factor built + reference runs.
- tsfactor.cu written (~1790 lines): blocked scan core, fused Horner,
  legacy 3-kernel squaring, fused single-pass squaring, GCD pool +
  speculation, interval schedule with -z/-Z, Swan/rhigh, CanZass
  resolution, fineDDF bisection, verified-state checkpointing with
  3-generation rotation + CRC + signals, factor-style verbose timing,
  selftest + bench modes; Makefile targets tsfactor / emul-tsfactor.
- VALIDATION (all in CPU emulation, g++ 13 / NTL 11.5.1):
  * --selftest: ALL PASS.  Covers: fused-vs-legacy-vs-host squaring
    (50 (r,s) cases incl. parity and word-boundary edges), mul-by-x
    kernel, init_h + fused Horner vs host block product (m in
    {2,3,5,8}, kstart in {1,5,17}), end-to-end vs per-degree oracle at
    r=4423 (104 survivors; 102 found / 2 u / 3 equal-degree ties)
    across 5 configs incl. f=0, f=2, legacy-sq, forced fineDDF
    (--canzass-max 1), -z / -Z semantics, and checkpoint kill/resume
    equivalence at kill points {0,1,3,6,11}.
  * vs the REAL factor binary at r=44497 (s = 2..499, skip 8, 106
    survivors, degrees up to 603): byte-identical results for both
    (m=8,q0=4) and (m=14,q0=2) -- including all 50 even-s cases, which
    empirically confirms the no-flip reciprocal-bijection argument.
  * real SIGTERM mid-run at r=44497 then resume: 83 + 23 survivors, 0
    duplicate lines, combined output byte-identical to factor.
  * production-scale smoke at r=136279841 (emulated, m=4): Swan bound
    45426613 printed correctly, Exponentiation 6.4 s, mid-interval
    checkpoint written (85 MB, k_iv=37 blk=2/3), resume continued the
    interval and grew q correctly, interrupted exit is fast (~19 s)
    even with a 136M-bit GCD in flight (stop_nowait + _Exit path).
  * expected first result on real hardware: "474 41 p3991ef16129"
    (from the independently re-verified 00M reference log).

NOT yet done / needs Gord:
- Any real-GPU run (no GPU in sandbox): `--selftest` on device, then
  `--bench 136279841 474` for t_sqr fused vs legacy and t_mul (auto-m
  uses these), then a survivors slice diffed against the 00M log
  and/or verify_gf2_trinomial.py.
- NTL thread-safety on Gord's build is assumed (pool default 3
  threads); if anything misbehaves, --gcd-threads 1.
- Multi-round: optimization items C1-C4 as measurements dictate.

INCIDENT (round 1a): first hardware selftest FAILED -- every factor
resolution errored "could not factor interval gcd" while all kernel
suites passed and every reported gcd degree matched a correct scan.
Root cause: the binary was built WITHOUT NTL.  The Makefile's NTL
detection try-links ntl_check.cpp; that file was not among the round-1
deliverables, so in a build directory assembled from them the probe
silently failed, NTL_OK=0, and the build proceeded cleanly on the
naive-GCD fallback, whose mask enumeration cannot handle degrees
beyond ~24.  Multi-factor interval gcds (the cases needing CanZass)
then failed while single-factor hits resolved through the
gdeg < 2*ka shortcut -- which is exactly why -z/-Z passed and why the
tight-window m=6 config showed only 2 failures.  Proven by rebuilding
the emulation with NTL_OK=0: all 55 ERROR lines (s, deg) match the
hardware log exactly.  Hardening now in place: ntl_check.cpp ships
with the deliverables; `make tsfactor` prints the NTL detection
result and HARD-FAILS on a no-NTL build unless ALLOW_NO_NTL=1;
tsfactor prints "GCD backend: ..." in the selftest banner and at scan
startup; scanning survivors without NTL is refused unless
--allow-no-ntl; a no-NTL selftest marks resolution suites
"SKIPPED (NTL required)" instead of FAIL and exits 0 when the kernel
suites pass.  Conclusion: no GPU bug exists; the device-side pipeline
is fully validated by his hardware log.

Known judgment calls (flag if you disagree):
- No flip logic: we always work on the original trinomial (s <= r/2 by
  input contract), so masks print directly; factor-output equivalence
  is by the reciprocal-bijection argument (A2) and tested in (b).
- Checkpoints only at verified states; kill loses <= speculative tail.
- -maxd exhaustion prints "s u" (factor would print "irreducible",
  which is misleading under -maxd).

## Round 2 (hybrid GPU-assisted GCD + hardening)

HARDWARE RESULTS FROM GORD (RTX 2070 SUPER, 8 GB):
- bench: sqr legacy 0.368 ms, sqr fused 0.252 ms, Horner(m=24)
  1.177 ms, modmul 506.4 ms; recommended m=48 at ~22.7 ms/degree.
  Production auto-m picked 46 and achieved 19 ms/degree.
- Validation: s in {96, 843, 2331, 4478, 9249, 19985, 29216} match the
  factor 00M log exactly (d from 94 to 70774); >1500 NEW factors for
  s in 2.0-2.3M all check-ntl verified; records d=568473 (s=2273693)
  and d=285602 (s=2247915).  GPU memory steady at 4.0 GB.
- Multithread defaults validated: s=7458 (d=30775) with gcd-threads 3 /
  pend-max 4 matches the 00M log; gcds (67-69 s) overlap the scan.
- Gord runs --gcd-threads 1 --pend-max 1 to keep CPU cores free for
  "factor"-based prefiltering (d 38..247), then tsfactor --skip 247.
  NOTE: --pend-max 2 with gcd-threads 1 is strictly better (scan runs
  one interval ahead of the single worker, no extra CPU); tsfactor now
  prints this hint.

T4 / CLOUD "HANG" ROOT CAUSE: the gcd is pure CPU work plus one ~17 MB
transfer -- CPU<->GPU bandwidth is not involved.  Either that VM's NTL
lacks the gf2x backend (an order of magnitude slower at 136M bits;
looks hung) or its vCPU is simply far slower than the Zen 2 baseline.
tsfactor now prints the gf2x status in every banner (NTL_GF2X_LIB
detection via NTL/config.h) and --bench --bench-gcd times one real gcd
so the imbalance is visible in seconds, not hours.

MAKEFILE (adopted Gord's approach): NTLLIB is now hardcoded to
"-lntl -lgf2x -lgmp" by default (correct for both /usr/local source
builds and distro packages, and gf2x is effectively required for
production anyway).  The ntl_check.cpp try-link remains as a VERIFIER:
`make tsfactor` prints "== NTL: OK/FAILED ... ==" with a specific
diagnosis and refuses to build a no-NTL binary unless ALLOW_NO_NTL=1.
`make ntl-diag` shows the raw compiler error on link failure.
Gord's simplified Makefile dropped the NTL_OK plumbing that the
emul-tsfactor target needs; the merged version restores it.

C4 DELIVERED -- HYBRID HGCD WITH GPU MULTIPLICATION OFFLOAD (opt-in):
- Engine: gf2_gcd_ntl.cpp, poly_gcd_hybrid(): classical polynomial
  half-gcd recursion (m = ceil(n/2) split, one division step across
  the straddle, second recursion at k = 2m - l), base case 4096 bits,
  tiny multiplies (<= 512-bit operand) via direct shift-xor, mid-size
  via NTL/gf2x, large via a GpuMulHook.  Postconditions checked at
  every level; any violation or non-progress falls back to plain
  poly_gcd_ntl on the ORIGINAL inputs (slow, never wrong).  Captured g
  is normalized to from_gf2x's format (byte-identical to the NTL path).
- Hook: tsfactor.cu TsGpuMul -- packs operands to 32-bit chunks, runs
  the existing Cantor-FFT convolution with lazily built per-size plans
  (shares the scan's CantorBasis, owns separate device buffers dA/dB/dP
  = at most ~335 MB at r=136M), mutex-serialized; the legacy default
  CUDA stream serializes device work against the concurrent scan.
- Flags: --gpu-gcd (enable), --gpu-gcd-min-bits N (default 2^21),
  --bench-gcd (with --bench: time one full gcd, print backend + mult
  counts).  hyb_ntl_finish_bits (2^22) hands the reduced pair to NTL.
- VALIDATION: standalone battery 119/119 byte-exact vs NTL (70 bits to
  400k bits; random / planted gcds / b=0 / a=a / unit b / huge degree
  gaps / trinomial-vs-dense), zero fallbacks; exact at 8M and 33M bits.
  Selftest suite (8): CPU-mult and GPU-hook paths vs NTL on nonlinear
  AND adversarial F2-linear (xorshift/LFSR) data -- the LFSR data is a
  deliberate stress case: consecutive xorshift outputs form one linear
  recurrence, so remainder sequences collapse via a giant quotient to
  the generator's ~4096-bit linear complexity (this initially looked
  like an engine bug; it is a property of F2-linear test data.  Use
  SplitMix64-style nonlinear generators for realistic benchmarks).
  Suite (9): full end-to-end scan with the hybrid forced through the
  pool (thresholds shrunk for r=4423) plus a ts_gcd cross-check mode
  (g_hyb_xcheck) that verifies every hybrid gcd against NTL and dumps
  operands on mismatch.
- HONEST PERFORMANCE EXPECTATIONS: HGCD's total multiplication work is
  Theta(M(n) log n) spread across ~15 recursion levels; offloading
  mults >= 2^21 bits captures roughly the top quarter-to-third of the
  mass, and the GPU's advantage per mult over gf2x-on-Zen2 is modest
  at mid sizes (per-call floor: transfers + ~7 launches + small-plan
  transform).  First-generation projection for the 67 s gcd: roughly
  45-60 s with a few seconds of CPU freed per gcd -- measure with
  --bench-gcd, and A/B a survivors slice before adopting.  The main
  wins today: weak-CPU hosts (T4-class) and partial CPU relief.
  Round-3 path to more: batch the 4 products of a mat_apply (shared
  operands: 6 forward + 2 inverse transforms instead of 12), pinned
  staging + smaller per-call overhead to take the mid-level mass, and
  trimming the hybrid's remaining ~25% CPU-constant vs NTL (mat_mul
  composition avoidance at more levels).
- EMULATION FIX (delivered cuda_emul.h): blockIdx/threadIdx/gridDim/
  blockDim are now thread_local.  They were shared statics, so
  emulated kernels launched from pool worker threads (the hybrid's
  hook) raced against the scan thread's kernels -- emulation-only
  nondeterminism; real CUDA has per-thread builtins and was never
  affected.  Suite (9) is what exposed this.

## Round 3 (batched frequency-domain matrix ops + FFT bench breakdown)

BATCHED 2x2 OPERATIONS (delivered, automatic under --gpu-gcd): the four
products of an HGCD matrix application share their operands, so
GpuMulHook gained mat2_apply(m[4], a, b -> oa, ob): the hook transforms
a and b once, streams each matrix entry through one scratch spectrum,
combines spectra by XOR (GF(2^64) pointwise sums = sums of products),
and inverse-transforms once per row -- 6 forward + 2 inverse transforms
instead of 12.  mat_mul routes column-wise through the same primitive
(column j of A*B is A applied to (B[0][j], B[1][j])): 16 transforms
instead of 24.  Engine falls back to per-product mul() whenever the
hook declines (size over plan cap, or zero batch), so behavior is
identical, just cheaper.  TsGpuMul grew two scratch buffers (dM, dR);
with --gpu-gcd at r=136279841 the hook now holds five full-size
device buffers (~603 MB total) plus lazily built plans -- still
comfortable next to the scan's 4.0 GB on an 8 GB card.  Zero-entry
matrix rows/columns (e.g. right after an elementary step) are handled
by bits==0 skipping.  Validation: selftest suites (8) and (9) exercise
the batched path (GPU-op counts dropped 616 -> 446 and 408 -> 188 with
identical results); all suites PASS, zero fallbacks.

MODMUL COMPONENT BREAKDOWN (delivered): --bench now splits the modmul
into pack / forward FFT / pointwise GF(2^64) / inverse FFT /
overlap-add / fold-reduce, each timed with device syncs.  ACTION FOR
GORD: send the breakdown from `./tsfactor --bench 136279841 474` on
the 2070 SUPER -- it decides where C2 effort goes (transform-internal
memory behavior vs. the GF(2^64) pointwise multiply vs. reduction).

MULTI-GPU NOTE: tsfactor parallelizes across survivors at the process
level today: run one instance per GPU with --device N on disjoint
survivor files (checkpoints are per-s and independent).  No code
needed; within-s parallelism is blocked by the sequential Frobenius
chain.

ROUND-4 CANDIDATES: (a) C2 FFT work from the breakdown numbers;
(b) pinned host staging + per-call overhead cuts so hyb_gpu_min_bits
can drop toward the mid-level mult mass; (c) trim the hybrid's
remaining CPU constant vs NTL (56.8 s vs 45.4 s at 8M bits on
identical data, sandbox vCPU); (d) C5 BLZ squaring variant if
squaring stays the largest per-degree term at the recommended m.

## Round 4 (C2: transform tuning infrastructure from the breakdown)

GORD'S ROUND-3 HARDWARE DATA (2070 SUPER): selftest all PASS on
hardware including both hybrid suites (fb 0).  Breakdown of the 510 ms
modmul: forward FFT 177.9 ms (x2), inverse FFT 152.5 ms, everything
else < 2 ms combined -- the transforms are 99.6% of the modmul.  gcd
bench: NTL 63.0 s vs hybrid 63.57 s (1440 GPU mults, 136M tiny CPU
mults, 0 fallbacks) -- wall-time neutral, as projected for the
first-generation offload.  --gpu-gcd production A/B: all 37 survivors
with d >= 1000 (s < 20000) match "factor" exactly.  GPU memory 4.9 GB
with --gpu-gcd vs 4.0 GB without.  NEW RECORD: s=2601234 factor of
degree 1,440,452 (~9 h wall with "factor" prefilters sharing the CPU).

DEPLOYMENT FINDING (Gord): apt libgf2x-dev is ~10x slower than
source-built-and-tuned gf2x on a c2-standard-4 ("factor": 710 s + 710 s
vs 45 s + 60 s).  Likely the original T4 story.  RULE: on cloud hosts,
build gf2x from source with its tuning step, then NTL against it.

ANALYSIS: the transform cost model is purely memory-bound and matches
measurement.  Legacy path: the Taylor cascade is m(m-1) ~ 552 streaming
passes (~55 GB) plus 24 butterfly passes (~8 GB) => ~63 GB/transform
=> ~165-178 ms on a 2070S.  The fused register-tile path (DEFAULT ON;
Gord's 178 ms measured it) should cut traffic to ~19 GB (~50 ms ideal)
but at GF2C_TAYLOR_LV=5 each thread holds 64 u64 in registers: spill +
collapsed occupancy strangle achieved bandwidth to ~30% of peak, which
is the previously observed "fusion regression".  Long-stride (large CH)
groups additionally defeat DRAM locality.

SHIPPED (gf2_cantor_cuda.h + tsfactor.cu):
- Runtime knobs: gf2c_taylor_lv / gf2c_bfly_lv (fused levels per pass;
  register cost 2^(tlv+1) resp. 2^blv u64 per thread) and
  gf2c_fuse_max_ch (groups with column stride >= this run the legacy
  streaming kernels for exactly those levels; 0 = no limit).  Defaults
  reproduce the previous behavior bit-for-bit.
- Environment overrides read at CudaFFT::init (production picks up the
  tuned config with no new flags): GF2C_FFT=legacy|fused,
  GF2C_TAYLOR_LV, GF2C_BFLY_LV, GF2C_FUSE_MAX_CH.
- --bench FFT autotune: verifies every candidate ON DEVICE against the
  legacy transform (forward byte-equality + inverse roundtrip), times
  fwd+inv for legacy and 27 fused configs (tlv, blv in {3,4,5}; maxch
  in {off, 2^16, 2^12}), leaves the best active (so a following
  --bench-gcd uses it), prints the winner as export lines, and projects
  the tuned modmul and per-degree cost.  ~1 minute on GPU.
- Selftest suite (3b): FFT variant equivalence at m=12 (legacy vs 12
  fused configs, forward byte-equality + roundtrip); NTL-free, runs in
  all build modes.
EXPECTATION: if a config reaches memory-bound, fwd+inv ~100-130 ms
(from 330 ms), modmul ~510 -> ~160-200 ms, per-degree ~21.3 -> ~12-15
ms at a lower optimal m -- and the hybrid gcd's 1440 GPU mults shrink
proportionally.  ACTION FOR GORD: run --bench 136279841 474 and adopt
the printed exports if a fused config wins and verifies.

OPEN (round 5+): probdist-driven interval scheduling (Gord supplied
p(d) ~ (16/9)/d^2 empirics from 74207281/57885161 -- geometric interval
growth should cut deep-survivor gcd counts by an order of magnitude vs
the current linear growth; needs a careful expected-cost derivation and
an opt-in growth mode + selftest config); lowering hyb_gpu_min_bits
once transforms are faster; C5 BLZ squaring if squaring becomes
dominant after FFT tuning.

## Round 5 (reliability: teardown race in the GPU gcd hook)

SYMPTOM (Gord, repeated --selftest runs): intermittent failures at the
END of the run -- "CUDA error invalid argument at tsfactor.cu:505",
"... illegal memory access at :505/:558", SIGFPE ("Floating point
exception"), or a hang with no GPU activity.  Rates: ~3/100 with
default --gcd-threads 3, ~1/100 with --gcd-threads 1, present in
rounds 2, 3 and 4 (i.e. since the hook was introduced).

ROOT CAUSE (one bug, all four symptoms): tearing down the GPU
multiplication hook while a pool worker was still inside it.  A scan
ends at a verdict via GcdPool::forget_all_pending(), which only MARKS
outstanding jobs for discard -- the worker executing one keeps running
and is still inside ts_gcd -> poly_gcd_hybrid -> the hook.  Selftest
suite (9) then did g_gm = nullptr; G.fini(); gm9.fini(), freeing dP /
dA / dB / dM / dR and deleting the CudaFFT plans.  The still-running
worker then dereferenced freed device pointers:
  - line 505 = the H2D cudaMemcpy into dP in pack_fwd -> "invalid
    argument"; line 558 = the D2H cudaMemcpy out of dP in mat2_apply;
  - a kernel launched with freed pointers -> "illegal memory access";
  - CudaFFT::fwd on a DELETED plan -> garbage m/n -> taylor_groups
    computes CH = (1 << (b_lo-2)) << L from garbage, CH = 0, then
    nwin = n / (NS*CH) -> integer divide by zero -> SIGFPE;
  - a worker stuck in a corrupted context -> the hang in pool.stop()'s
    join, GPU idle.
More gcd threads = more chances to be mid-hook = higher rate, matching
the observed 3/100 vs 1/100.
EMPIRICAL CONFIRMATION: injecting a delay into the hook (test build
only) and draining at teardown reports "drained 2" -- two jobs were
still running inside the hook at that exact point, every run.

PRODUCTION WAS NOT AFFECTED.  main() already tears down in the correct
order: pool.stop() JOINS all workers before G.fini().  The bug was
reachable only through the selftest's suite-9 teardown.  It also
cannot corrupt a computed gcd: the crash is a use-after-free of device
buffers at shutdown, and every hook call is mutex-serialized on
operands the worker owns.  No result, degree, or "smallest factor"
claim from any production run is in question.

FIXES (defence in depth, all shipped):
- GcdPool::drain(): blocks until nothing is queued or running and
  returns how many jobs were in flight; suite (9) drains before
  freeing anything and prints the count ("drained N").
- TsGpuMul::fini() now takes the hook mutex (a call already in flight
  completes first) and clears a new `alive` flag; mul() and
  mat2_apply() check `alive` under the lock and DECLINE when torn down,
  so the engine falls back to CPU multiplication instead of touching
  freed memory.  Either mechanism alone is sufficient; both are in.
- Staging copies are clamped to bits_to_words(bits) words, so a caller
  vector with trailing zero words cannot overrun dP.
- main() frees the hook explicitly after pool.stop() (provably safe).
- New flag --selftest-reps N repeats the whole selftest in-process;
  intermittent races need loops, not single runs.

FFT AUTOTUNE RESULTS (Gord, 2070 SUPER, 5 repeats, very consistent):
  legacy per-level          320-325 ms      (fwd+inv)
  fused tlv=5 blv=5 (OLD DEFAULT)  353-363 ms   <-- slower than legacy
  fused tlv=3 blv=3 maxch=off     157-169 ms   <-- best, ~2.0x legacy
  fused tlv=4 blv=*               297-345 ms   (sharp cliff at 32+
                                                registers per thread)
  maxch=2^16 / 2^12         always WORSE (226-294 ms): routing
    long-stride groups to the legacy streaming kernels HURTS -- the
    old "large strides defeat the register tile" belief is disproven
    at these sizes; keep GF2C_FUSE_MAX_CH=0.
ACTIONS TAKEN: defaults changed to GF2C_TAYLOR_LV_DEFAULT=3 and
GF2C_BFLY_LV_DEFAULT=3 (so a plain rebuild gets the 2x with no env
vars), and the sweep now also tests lv=2 -- the win was still growing
at the old lower bound, so 2 may beat 3.
EXPECTED PRODUCTION EFFECT: modmul 510 -> ~240-250 ms, per-degree
~21-23 -> ~15.6-16.4 ms at a lower optimal m (30-32 rather than 48):
roughly a 30% throughput gain on the squares/products phase.

PROBDIST ANALYSIS (for round 6, from Gord's r=74207281 and r=57885161
files, 37.1M and 28.9M trinomials): the small-degree values are exact
rationals (p(2)=1/3, p(3)=4/21, p(4)=2/21 to 5 decimals in both), and
the SURVIVAL function fits S(k) = P(no factor of degree <= k) =
(16/9)/k to 3-4 significant figures over four decades and in both
files:
    k        37       247      1000     10000    100000
    S(k)   0.04746  0.00719  0.00177  0.00018  0.00002
    16/9k  0.04805  0.00720  0.00178  0.00018  0.00002
CONSEQUENCE for scheduling: expected scan cost to depth K is
proportional to K, but the number of GCDs under the current LINEAR
interval growth is ~sqrt(2K/(m*q0)) (~375 to full depth at
r=136279841), whereas GEOMETRIC growth (interval k -> rho*k) needs
only log_rho(K/k0) (~30 at rho=1.5).  With c_g ~ 63 s per gcd and
c_s ~ 16-21 ms per degree, the optimum rho balances (rho-1)/ln(rho)
expected scan overshoot against rho/(rho-1) gcd density; S(k)=C/k
makes the expectation integrable in closed form.  Deliver as an opt-in
growth mode with its own selftest config, then A/B on a survivor slice.

## Round 6 (probdist-driven interval scheduling: --sched opt)

ROUND-5 CONFIRMATIONS (Gord, 2070 SUPER): selftest 100/100 clean both
with default threads and --gcd-threads 1 (teardown race fixed).  New
3/3 FFT defaults verified: modmul 510 -> 228-231 ms (fwd 76.6, inv
76.9), best per-degree m=32 at 15.8 ms/degree in bench and 13-14
ms/degree in production.  Sweep at lv=2 confirms 3/3 remains best
(tlv=2 is worse: fewer levels fused = more passes; the optimum is
bracketed).  BENCH REDUNDANCY: --bench --bench-gcd --gpu-gcd is a
superset of the other two variants; run the plain --bench when only
FFT numbers are wanted.

PEND-MAX A/B (Gord, two survivors with d ~ 24.1k/24.6k, --gpu-gcd,
--gcd-threads 1, "factor" instances loading the CPU): with pend-max 2
the gcd latency inflates 75 -> 132 s as intervals lengthen (the
hybrid's GPU mults queue behind continuous scan kernels), and since
the single gcd worker is the bottleneck stream at these depths
(gcds ~73 s vs interval scans 8-85 s), the inflation ate the overlap:
wall 1068 s (pend 2, incl. one speculative interval) vs 1034 s
(pend 1).  CONCLUSION: at shallow-to-mid depths with 1 gcd thread the
run is GCD-STREAM-BOUND either way; pend-max 2 only wins deep (scan >
gcd per interval) or with more gcd threads.  Gord's home-vs-cloud
framing adopted: home users may prefer pend-max 1 (energy/heat, same
wall time in this regime); cloud users should verify pend-max 2
actually wins on their instance before paying for it.  The real fix
for the gcd-stream regime is fewer gcds -- which is this round.

SCHEDULING THEORY (from the probdist survival law S(k) = (16/9)/k,
verified to 3-4 significant figures over four decades in both of
Gord's files): minimize E = sum_j S(k_{j-1}) (c_s w_j + c_g).  The
stationarity condition is k_{j+1} = k_j^2/k_{j-1} - G with
G = c_g/c_s in degrees (~4000 at 63 s / 15.8 ms) -- ratios start
large and settle toward ~1.3.  Numeric study at c_s=13.5 ms,
c_g=73 s, skip=247, K=r/3:
                       E[cost|surv]  E[gcds]  gcds to 24.6k/1.44M/K
  linear (current)        170.5 s     1.66        9 / 68 / 384
  pure geometric (best)   181.6 s     1.46       (worse than linear!)
  euler-optimal           153-157 s   1.26-1.3    4-5 / 12-29 / 19-80
KEY INSIGHTS: (a) conditioned on surviving skip=247, 71% of factors
land in the FIRST interval, so E[gcds] is small under any schedule
and pure geometric LOSES (its big first interval overshoots the near
field); (b) the euler shape = gentle near field + geometric far
field; (c) the big structural wins are E[gcds] -24% (CPU freed for
"factor" prefilters) and deep-run gcd counts cut 4-9x (matters for
wall on deep/Swan-capped runs, for weak-CPU hosts, and for the
gcd-stream serialization above); E[wall] improves ~8-10%.

IMPLEMENTATION (--sched opt, default remains linear):
- QSched gained an opt mode: first interval end k1 chosen by a 96-
  point argmin scan of the closed-form cost model (guarded above
  sqrt(k0*G), where the recurrence would otherwise degenerate); then
  widths follow w' = w*k/(k-w) - G (the stationarity recurrence in
  width form), monotone non-decreasing and snapped to blocks.  The
  width form needs only the current position and width -- exactly what
  checkpoint resume restores -- so the schedule continues bit-exactly
  across kills with NO checkpoint format change (verified: kill/
  resume at r=44497 under --sched opt is byte-identical to the
  uninterrupted run).
- --sched-G N overrides G (default 4000; retune from --bench: G =
  gcd_seconds / per_degree_seconds).  -z/-Z caps still apply after
  growth.  Banner prints the mode.
- Selftest: new end-to-end config "m=6 sched-opt G=60" vs the oracle
  (all 104 survivors identical); full selftest all PASS.
GUIDANCE: use --sched opt for production; expect the same factors
(any in-order interval partition finds the same smallest factor),
~24% fewer gcds in expectation, and dramatically fewer on deep runs.
DYNAMIC ADAPTATION (Gord's suggestion -- adjust G from observed
runtimes mid-run): deliberately deferred; a static per-run schedule
keeps resume deterministic and testable.  A v2 could re-derive
FUTURE widths from an EWMA of measured c_g/c_s (the width-form
recurrence makes this a one-line change), at the cost of resume
reproducing decisions from the checkpointed width rather than the
adapted history -- still correct, mildly nondeterministic.

## Round 6b (schedule saturation fix, --f retirement, memory accounting)

FIELD REPORT (Gord): --sched opt A/B on three survivors, factors
byte-identical.  Shallow pair (d ~ 24k): 940 s -> 685 s (-27%; the
schedule's 5 gcds vs linear's 9 in a gcd-stream-bound regime).  Deep
(d=185321): 4167 s -> 3661 s, but q CAPPED AT 473 -- and that cap was
a BUG, not memory:

SATURATION BUG: the stationarity recurrence's ratios decrease by G/k
each interval (rho' = rho - G/k).  For k1 choices whose ratio budget
rho_1 - G*sum(1/k_j) crosses 1.0, the ratio decays below 1, the
monotone-width guard freezes the width, and the schedule degenerates
into a constant-width tail (reproduced exactly from the log: widths
freeze once w*k/(k-w) - G < w).  E[cost] barely notices (survival is
tiny out there) which is why the k1 argmin happily picks such
trajectories -- but deep-run WALL pays ~(D/w_frozen) gcds: a d=1.44M
run would have paid ~100 gcds.  FIX: a geometric floor,
w' >= (rho_min - 1)*k, rho_min default 1.25 (--sched-rho), applied in
both the recurrence and the argmin's internal model.  The floor
matches the depth-conditional optimum rho*ln^2(rho) =
2*ln(D/k1)*c_g/(D*c_s), which spans ~1.2 (D=1.44M) to ~1.65 (D=185k):
1.25 covers deep runs at negligible shallow cost.  Same trajectory now
reaches d=1.44M in ~22 gcds.

--f RETIRED (per Gord; no external users yet): the factor.cpp-inherited
growth modes (f=0 constant, f=1 additive, f>1 crude geometric) are
gone; non-opt growth is plain linear (q += q0), --sched opt is the
sophisticated path.  CkptHdr keeps the f0 field as reserved (written
0) so the checkpoint FORMAT is unchanged; resuming an old checkpoint
under the new binary continues with linear growth from the stored
(k, q).  Selftest configs reworked: constant-q coverage now via the
-Z cap (P.Zq=1); all 16 suites PASS.

--sched-G GUIDANCE (Gord's measurement): idle ~4000, loaded ~5000.
The expectation is flat across that range; either value is fine, and
the schedule is deterministic per run either way.

GPU MEMORY ACCOUNTING (Gord's question; also now printed at startup):
allocations are FIXED at init and independent of q/depth --
  h-tables: 2*m*ceil(r/64)*8 B (dH ping-pong; ~1.02 GB at r=136.3M,
    m=30; ~1.56 GB at m=46) + the same again lazily for dHold on the
    first fineDDF localize;
  FFT: dFA+dFB (2 * 2^24 * 8 = 268 MB) + twiddle table (~134 MB);
  scan scratch: dA/dC/dTmp/dS0/dS1 (~120 MB);
  --gpu-gcd hook: five buffers ~610 MB + small lazy per-size plans;
  plus CUDA context (~300-500 MB) and whatever the GUI holds.
The q=473 cap had nothing to do with memory; there is no memory-based
q logic anywhere.  On a 16 GB T4 usage is identical (depends on r and
m, not the card).  The old log's slow creep to ~4.2 GB was most
plausibly dHold materializing plus lazily built gcd-hook plans.

## Optimization roadmap: status and what remains

DONE (original Part C and successors):
  C1 fused squaring        -- delivered R1; 0.36 -> 0.26 ms measured.
  C4 hybrid GPU HGCD       -- delivered R2-R3 (opt-in --gpu-gcd);
                              wall-neutral vs NTL on a loaded Zen 2,
                              wins = CPU relief + weak-CPU hosts;
                              batched mat ops (R3) cut its transforms.
  C2 FFT                   -- delivered R4-R5: runtime knobs + autotune;
                              tlv=3/blv=3 default; transforms 2.16x
                              faster; 19-21 -> 13-14 ms/degree in
                              production.
  scheduling               -- delivered R6/R6b: --sched opt (+ rho
                              floor); -27% on shallow survivors,
                              4-9x fewer deep gcds.
  reliability              -- R5: hook teardown race fixed (drain +
                              alive-guard); --selftest-reps; 100/100.
  C3 cross-s pipelining    -- RETIRED: superseded by Gord's
                              factor-based CPU prefilter workflow.

REMAINING CANDIDATES, in rough value order:
  1. FFT achieved-bandwidth work: at tlv=3 the ~29 GB of fused traffic
     runs at only ~45% of streaming peak -- the strided register-tile
     gathers are the suspect.  Needs Nsight Compute profiles from the
     2070S (memory workload analysis on k_taylor_reg NS=16) before
     touching code; potential is another ~1.5-2x on transforms.
  2. C5 BLZ squaring: m*t_sq is now ~7.8 of 15.5 ms/degree -- the
     LARGEST per-degree term post-FFT-tuning.  A ~30-40% squaring cut
     is ~2-3 ms/degree.
  3. Hybrid gcd mass: with faster small-plan transforms, lower
     hyb_gpu_min_bits toward the mid-level mult mass; add pinned host
     staging to cut the per-call floor.  Target: 63 s -> 35-45 s
     hybrid with most mass on GPU.
  4. Dynamic schedule adaptation (Gord's idea): EWMA of measured
     c_g/c_s feeding the width recurrence; one-line change, mildly
     nondeterministic on resume -- do when static tuning feels stale.
  5. Two-GPU single-s: hand the h-table to a second GPU each interval
     (~1 GB transfer, ~100 ms over PCIe) so GPU2 scans interval j+1
     while GPU1 finishes j -- speculative but architecturally cheap;
     only worth it once single-GPU per-degree cost stops improving.
  6. Primitive-trinomial mode polish: for full-depth campaigns (the
     three-irreducibles hunt), the "u"/primitive paths plus sched-opt's
     ~20-30 gcds to r/3 make exhaustive runs ~178 h -> dominated
     purely by scan; any FFT/squaring win transfers 1:1.

## Round 6c (schedule behavior confirmed; C3 re-evaluated; release notes)

Q-PLATEAU IS BY DESIGN, NOT A GLITCH.  All three of Gord's observed q
sequences (G=4000/5000/6000, m=30, k0=248) were reproduced EXACTLY
from the schedule arithmetic.  The opt schedule has three regimes and
takes the max of three rules each step:
  1. recurrence   w' = w*k/(k-w) - G     (ratios decay by ~G/k)
  2. monotone     w' >= w                (never shrink an interval)
  3. geometric    w' >= (rho_min-1)*k    (floor, default rho 1.25)
Early on rule 1 governs; its ratio decays until it drops below the
current width; for ONE OR TWO intervals rule 2 holds the width flat
(the plateau) until the growing floor 0.25*k overtakes it, after which
rule 3 governs and widths grow at exactly 1.25x forever.  Traced for
G=5000: recurrence for 4 intervals, one monotone hold at q=250
(rec=5613, floor=6392, both < w=7500), then geometric floor from
q=276 on.  The plateau is the handoff between regimes, costs
essentially nothing, and cannot recur (the floor only grows).

--sched-G EMPIRICS (Gord, s=2469396, d=185321, moderate load):
  G=4000 (default)  3602.6 s   207750 degrees scanned
  G=5000            3568.6 s   197100 degrees   <- best
  G=6000            3966.1 s   265110 degrees   (11% worse: big early
                                ratios overshoot the answer)
GUIDANCE: G in 4000-5000; measure as gcd_seconds/per_degree_seconds
and do not round up.  Larger G buys fewer gcds at the price of
overshoot, and past ~5000 the overshoot wins.

C3 CROSS-S PIPELINING: RE-EVALUATED, STILL NOT WORTH REVIVING -- but
the overlap it was designed to capture IS now available for free.
Under --sched opt the intervals grow geometrically, so scan time per
interval overtakes gcd time: for s=2469396 (G=5000) scan > gcd in
12 of 14 intervals.  Cost model vs observation: serial (pend-max 1)
predicts 3557 s, observed 3569 s; ideal one-deep overlap predicts
2743 s, i.e. ~814 s / 23% available from --pend-max 2 ALONE.  This is
exactly what the earlier pend-max A/B could not show, because under
LINEAR growth intervals stayed short and the gcd stream was the
bottleneck; geometric growth inverts that.  So:
  - FIRST re-run the pend-max 1 vs 2 A/B under --sched opt on a deep
    survivor.  If gcd latency inflation (the 75->132 s effect from
    GPU contention) eats the win, the targeted fix is STREAM
    SEPARATION -- give the gcd hook its own non-blocking CUDA stream
    (or build with nvcc --default-stream per-thread, which gives each
    pool worker its own stream; the hook's blocking D2H already
    synchronizes before the mutex is released, and buffers are
    disjoint) -- NOT cross-s pipelining.
  - C3's only remaining niche is shallow survivors whose single s has
    too little scan work to hide its own gcd.  That is precisely the
    regime Gord's CPU "factor" prefilter already owns, and C3 would
    cost a second GPU h-table (~1 GB at m=30), multi-s checkpoint
    state, and verdict routing across s -- large complexity for a
    shrinking niche.
VERDICT: leave C3 retired.  If the pend-max 2 A/B disappoints, add
"gcd hook on its own stream" to the roadmap at position 2 (cheap,
contained, same benefit); C3 stays off the list.

CODE CLEANLINESS: after the --f removal the whole translation unit
compiles warning-free under -Wall -Wextra (g++ 13/15).  No dead code
or refactoring debt found worth churning before release.

RELEASE READINESS / PARTICIPANT CAMPAIGN NOTES:
  - Recommended production invocation:
      ./tsfactor <r> <survivors> --skip <d> --gpu-gcd --sched opt \
        --gcd-threads 1 --pend-max 2 --ckpt-mins 60 --out <prefix>
    (drop --gpu-gcd if the host CPU has spare cores and gf2x-backed
    NTL; use --pend-max 1 to minimise GPU energy at equal wall time
    in the shallow regime.)
  - Each participant should run --selftest once (expect 16 PASS) and
    --bench <r> 474 once, adopting the printed GF2C_* exports if their
    card's best config differs from the 3/3 default.
  - Verify every returned factor with check-ntl before merging results.
  - ERROR CHECKING matters MORE for a distributed campaign than for a
    single operator: check-ntl proves a REPORTED factor divides the
    trinomial, but it cannot detect a MISSED factor caused by a silent
    hardware error -- a false negative looks like a clean "no factor
    below d" result and would silently corrupt the campaign's coverage
    claim.  The separate error-checking analysis in this project found
    a Gerbicz-style accumulator that is DETERMINISTIC in
    characteristic 2 (Frobenius is additive, so the check is pure XOR)
    at ~2-5% overhead, plus Bezout-cofactor certification for the gcd.
    That work is the natural next priority if the campaign is to make
    a defensible completeness claim over the full s range.

## Round 7 (fine DDF: no more re-exponentiation)

PROBLEM (Gord's large-degree log): entering fine DDF cost a full rebuild
of the h-table at the hit interval's start -- init_h_at(ka) ends with ka
Frobenius steps, i.e. ka*m squarings.  Observed: 2756 s at ka=501728,
6845 s at ka=1250318, and 26417 s (7.3 h) at ka=4843958 for s=5408270,
whose localization was then lost entirely to a reboot.

ROOT INSIGHT: that state is not missing, it is discarded.  The scan HELD
exactly the h-table at ka when it began that interval; it was simply
overwritten as the scan moved on.  factor.cpp had to rebuild because it
kept nothing, and tsfactor inherited the behavior.

FIX (three layers, all shipped):
1. RAM snapshot per outstanding interval.  Each interval start copies
   the h-table to host (~m*nw*8 B: 511 MB at r=136279841, m=30) into a
   shared_ptr carried by its Pend entry, so the snapshot stays alive
   exactly as long as that interval's gcd is unresolved -- note
   consume_verdict copies the Pend before clearing the queue, so the
   buffer survives into localize.  localize() then does one H2D instead
   of ka*m squarings.  Budget: --hsnap-mb (default 2048), one snapshot
   per interval with an outstanding gcd; the startup banner prints the
   per-snapshot size, how many fit, and warns when the budget is below
   pend-max+1.  --hsnap-mb 0 restores the old rebuild.
   NOT snapshotted: an interval we resumed INTO mid-way (blk>0), where
   the device h is already past the interval start -- that one interval
   still rebuilds if it hits.
2. On-disk standby file <ckpt-base>.fine, written when fine DDF is
   actually entered and refreshed at each bisection step: (r, s, skip,
   m, nw, ka0, q0, kcur, qcur) + the h-table at kcur, CRC'd and written
   atomically through the existing write_file_atomic.  Removed on every
   localize exit.  So a crash or reboot mid-localization loses neither
   the rebuild nor the bisection progress.
3. Resume straight into localization: scan_one_s checks for a matching
   .fine before the interval loop and, if found, re-enters localize at
   the saved window and resolves from there -- no rescan of the (up to
   multi-hour) hit interval.  This is sound because verdicts are
   consumed in order and the first hit returns, so every degree below
   ka0 was already verified clear when the file was written.
BONUS: localization is now INTERRUPTIBLE.  localize checks g_stop right
after refreshing the standby file, so SIGINT/SIGTERM during a
multi-hour bisection now exits cleanly and resumes where it stopped;
previously the signal was ignored until localization finished.

TESTS: selftest is now 17 suites, all PASS.  Suite 5 runs the forced
fineDDF battery TWICE -- once reusing the snapshot, once with
--hsnap-mb 0 forcing the rebuild -- and both must match the oracle.
New suite 7b picks an s whose hit genuinely goes through localize,
interrupts it inside the bisection (die_in_fine hook, at 3 different
points), and re-runs with only the standby file on disk, requiring the
same factor degree.  CLI check at r=4423: both paths give byte-identical
results, and the .fine file is created during bisection (7 refreshes)
and gone after completion.

EXPECTED EFFECT on Gord's cases: the 2756 s / 6845 s / 26417 s rebuilds
become a single ~0.1 s host-to-device copy.  The bisection scan itself
is unchanged (it is bounded by the interval width, which is work
already budgeted); the pure waste was the rebuild, which was
proportional to the ENTIRE depth reached so far, not to the interval.

REJECTED ALTERNATIVE (so it is not re-proposed): doing the localization
modulo the interval gcd g instead of modulo T.  g is ~40x smaller than
T, but T is a sparse trinomial whose reduction is a near-free fold,
while g is dense and needs Barrett/Newton reduction -- roughly two FFT
multiplications per squaring.  At r=136M that is ~0.26 ms per squaring
mod T versus ~20 ms mod a 3.5M-degree dense g: about 85x WORSE.
Bisection modulo T is the right algorithm.

MINOR NOTES: a .fine file for an s that is never re-run stays on disk
(it only matches its own r/s/skip/m/nw, so it is inert -- just delete
it); at m=30 it is ~511 MB, refreshed once per bisection step.

---------------------------------------------------------------------------
## Round 8 (error checking on by default; certified gcd)

[Round 9 note.  This section is kept as written, with two exceptions marked
"R9:".  Everything it says about gcd SPEED was measured against the
distribution's gf2x and did not survive contact with a tuned one -- see
Round 9.  Its "not yet run on a GPU" caveats are obsolete: Gord ran the whole
test plan on the real card and it passed (Round 9, first paragraph).
Defaults that Round 9 changed: --gcd-mt (now automatic), --no-ec's gcd
backend (now the engine, uncertified), --sched-G (now measured), and the
pre-wait snapshot threshold (now 2 s).]

Written in the error-checking conversation, against the tsfactor.cu dated
Sep 16 (the one with the fine-DDF standby state and --hsnap-mb).  The
mathematics and its history are in errorcheck_handoff.md; this section is
the tsfactor-specific record: what was added, where it sits, how it was
tested, and what still needs a real GPU.

STATUS AT A GLANCE
  - Error checking is implemented and ON BY DEFAULT.  --no-ec restores the
    old program exactly.
  - The gcd is CERTIFIED by default, by a new engine path that is also
    faster than NTL's gcd on CPU multiplications (in the authoring sandbox:
    -24% at 4 Mbit, -27% at 16 Mbit, -32% at 136 Mbit).  --gcd-ntl restores
    the plain NTL gcd.  THIS IS THE ONE DEFAULT THAT CHANGES RUN TIME; confirm
    it on the production machine with `make gcdbench && ./gcdbench
    136279841 588` before trusting the sandbox ratio.
  - --gcd-mt N (opt-in) runs the independent products of each gcd on N CPU
    threads.  Verified correct; 1.29x from 2 threads on the sandbox's two
    virtual CPUs, unmeasured on real cores.
  - Validated under CPU emulation only (no nvcc in the authoring sandbox):
    selftest 32/32 PASS (15 new suites), 20 consecutive repeats clean,
    ASan + UBSan clean (selftest and the CLI regression), 33 CLI
    configuration runs byte-identical to the ORIGINAL binary, 11 injected
    faults caught and recovered from on the command line, one run at the
    production exponent r=136279841 (see VALIDATION).
  - NOT yet compiled by nvcc, NOT yet run on a GPU, NOT yet timed there.
    The first thing to do is `make tsfactor && ./tsfactor --selftest`.

FILES
  gf2_ec.h         NEW.  Host fold algebra (EcFold, ecf_*) + the device
                   kernels (k_ec_*).  Header-only; define GF2_EC_HOST_ONLY
                   to get the host part alone (the gcd engine does).
  tsfactor.cu      2844 -> 4816 lines: EC state in TsGPU, verified
                   transfers, restart logic in the scan, options, selftest
                   suites.  The stale --f line is gone from the usage text.
  gf2_gcd.h/.cpp   certified gcd (poly_gcd_certified), split application of
                   half-gcd matrices (hyb_split_apply), factor verification
                   (trinomial_divisible_ntl).  poly_gcd_ntl is unchanged;
                   poly_gcd_hybrid returns the same answers, faster.
  gcdbench.cpp     NEW.  CPU-only timing of the gcd paths; `make gcdbench`.
  gcdstress.cpp    NEW.  CPU-only randomized cross-check of every gcd path
                   against NTL; `make gcdstress`.
  Makefile         gf2_ec.h added to the tsfactor / emul-tsfactor /
                   emul-trinomial_scan rules; gcdbench, gcdstress targets.
  (devkit) tests/ts_regress.sh   CLI regression, see VALIDATION.

WHAT IS CHECKED, AND BY WHAT (numbers refer to the header of gf2_ec.h)

  h-table squarings      Mechanism 1, the Frobenius-linear Gerbicz chain.
  + idle h-table         S = XOR_j h[j];  sigma(D) + D == S_first + S_last
                         over a window, compared at FULL WIDTH on the
                         device (k_ec_or4 -> one flag word).  One extra
                         pass over the table per block (k_ec_block_pass)
                         plus m squarings per window (--ecw, default 8).
                         With no block since the last check the same call
                         reduces to "S unchanged", which is how an idle
                         table is checked: at the start of every interval
                         (i.e. after the gcd wait under --pend-max 1),
                         before every checkpoint, before every fine-DDF
                         window.
  h-table initialisation Mechanism 2, NEW MATHEMATICS THIS ROUND: the
                         digest has a closed form,
                             1 + S_k = (1+x)^(2^k (2^m - 1))  mod T,
                         so (1+y_k)(1+S_k) == 1+y_(k+m), y_t = x^(2^t).
                         TsGPU::ec_verify_table_at: k+m squarings of ONE
                         residue + one modmul.  A failed init is rebuilt
                         (init_h_checked).  --eci0 skips it.
                         COST IN PERSPECTIVE: tsfactor's init is squarings
                         only, about m(k + m/2) of them -- roughly half a
                         second at skip 55, m ~ 28 on a 2070 SUPER.  The
                         check is one modmul (~0.25 s) plus k+m squarings.
                         Neither matters next to a 60 s gcd, so there is no
                         case for making --eci0 the default.  (On a deep
                         resume the init is k*m squarings and the check k:
                         there it really is 1/m.)  R9: factor_ec's init
                         is squarings-only too (882 of them at m=14,
                         k=56); what made it the largest EC cost there
                         was running it twice.  Round 9 gives factor_ec
                         this same check.
  Horner build of C      Mechanism 3.  The per-block table pass also folds
  FFT product A*C        the unreduced Horner sum, independently of
  reduction mod T        k_horner_fused; k_horner_tail reports its
                         quotient mask; the host predicts phi(C).  The
                         unreduced product is folded in three segments by
                         ONE pass (k_ec_fold3_part), which yields phi(t)
                         and the quotient fold; the reduced A is folded
                         once.  Host: phi(t) == phi(A)*phi(C) and
                         phi(A') == phi(t) + phi(q)*phi(T).  phi(A) is
                         CARRIED on the host from block to block (never
                         recomputed), so a flip in the idle accumulator
                         breaks the next product check, and A's download
                         is checked against it for free.
  transfers, snapshots   Mechanism 4.  h_to_host_ec / h_from_host_ec /
                         A_to_host_ec: fold on the device vs fold on the
                         host, re-read up to 3 times.  Every host snapshot
                         (HSnap) carries its fold and is re-verified when
                         used, so RAM rot while it waits is caught.
  the gcd                see GCD below.
  reported factors       trinomial_divisible_ntl: x^r mod f by repeated
                         squaring; a factor that does not divide T, or
                         whose degree lies above its interval, is an EC
                         event, never a result.

  Fold length: EC_NF = 61 words (3904 bits), deliberately not a power of
  two.  With 4096 bits an error that repeats with a power-of-two period (a
  stuck bus lane; a constant pattern over a power-of-two FFT sub-block)
  folds onto itself an even number of times and cancels.  Do not "tidy"
  this to 64.

  tsfactor enforces 2s < r (set_s).  The reduction prediction
  (ecf_reduce_predict) is valid ONLY there; for 2s > r the quotient has
  more terms.  factor_ec lives in the other regime and uses a different
  reduction check for that reason.

RECOVERY
  A failed check never patches anything in place (one exception below).
  scan_one_s_once returns ScanOut::EC_RETRY with *resume filled from `rb`,
  the newest state known good, kept in RAM:
      - the interval-start snapshot, captured when everything below it has
        a clear verdict (same condition as the checkpoint candidate), or
      - the mid-interval state written by the last periodic checkpoint
        (verified BEFORE it is saved: the chain window is closed first),
      - or the state the scan was resumed from.
  scan_one_s (the old name, now a wrapper) re-enters through the ordinary
  resume path; with no RAM state it falls back to the disk checkpoint, then
  to restarting the s.  The same restart point failing more than
  --ec-retries (3) times in a row is a persistent fault: ScanOut::EC_FATAL,
  no result line for that s, loud message, exit status 3.
  The exception: after an interval that took >= 30 s (SParams::
  ec_presnap_secs) the NEXT interval's start table is downloaded before the
  gcd wait; an idle flip during the wait is then repaired by reloading it
  ("in-place repair" in the summary) instead of rescanning the interval.
  Nothing unverified is ever written to a checkpoint or fine-DDF file.

GCD
  The gcd is about a minute of CPU work in ordinary RAM per interval and,
  under --pend-max 1, most of the wall time of a shallow survivor.  A fault
  there can turn a hit into a miss, and nothing downstream would notice.

  THE CERTIFICATE.  The engine (hyb::hgcd in gf2_gcd_ntl.cpp, the one
  behind --gpu-gcd) reduces the pair by steps of two kinds,
      (a,b) <- M (a,b)      and      (a,b) <- (b, a - q b).
  Each is verified on the host with folds carried from the step that
  produced an operand to the step that consumes it (hyb::Cert), and the
  finish is an NTL XGCD of the small remaining pair whose Bezout identity
  is verified the same way.  Every step is an exact GF(2)[x]-linear
  combination, so every common divisor of (A, T) divides every later pair
  and the result: a returned degree of 0 PROVES coprimality.  No
  determinant check and no cofactor accumulation are needed, and only the
  depth-0 transformations need checking: the recursive calls only produce
  a matrix, and ANY matrix applied through a verified step preserves the
  invariant.  The fold work is linear; certification cost between 1% and
  9% in the gcdbench runs below (the larger figures include timing noise).

  THE SPEEDUP (split application).  hgcd recurses on the top half of the
  pair, IN PLACE on a copy, and gets back a matrix R.  The old code then
  applied R to the full-length operands.  But
      R (a, b) = x^k * R (a >> k, b >> k)  +  R (a mod x^k, b mod x^k)
  and the first term is exactly the pair the recursion already holds.  So
  only the low k bits are multiplied (mat_apply_split): the engine's
  largest products shrink from (n/4 x n) and (n/4 x 3n/4) to (n/4 x n/2)
  and (n/4 x n/4).  Counting balanced products of size n/4 per level:
      old engine  36 (28 at the top)    NTL HalfGCD  24 (28)    now  20 (12)
  which is why the old engine was 30-40% slower than NTL on the CPU (the
  "remaining ~25% CPU-constant" of Round 2) and the new one is faster.
  hyb_split_apply = false / --gcd-full-apply restores the old behaviour.

  Measured in the sandbox (one core of a 2.1 GHz Xeon, distro gf2x 1.3.0,
  UNTUNED; r, finish threshold as shown; `gcdbench`):
                                   4.0 Mbit / 131072    16 Mbit / 524288
      NTL GCD                          5.43 s               39.06 s
      CERTIFIED, NTL XGCD              7.63 s  +40.6%       56.00 s  +43.4%
      engine, full apply (old)         7.08 s  +30.5%       55.02 s  +40.9%
      engine, split apply              3.95 s  -27.2%       28.38 s  -27.3%
      CERTIFIED chain (the default)    4.15 s  -23.5%       28.61 s  -26.7%
                                   136 Mbit / 4194304 (the production size and threshold)
      NTL GCD                          972.0 s
      engine, split apply              605.8 s  -37.7%
      CERTIFIED chain (the default)    657.7 s  -32.3%
  (the 136 Mbit rows were timed while other tests used the second core)
  The ratio is a property of the multiplication counts, so it should carry
  over to a tuned gf2x; it has NOT been measured there.

  THREADS INSIDE ONE GCD (--gcd-mt N, default 1).  The four products of a
  matrix application are independent, and so are the eight of a matrix
  product; with N > 1 they run side by side (par_run / cpu_mat2 / mat_mul
  in gf2_gcd_ntl.cpp) whenever both operands have >= hyb_mt_min_bits
  (32768) bits.  The two recursive calls of a half-gcd are inherently
  sequential, as are the division steps, the base cases and the folds, so
  the gain is bounded well below N.  MEASURED ONLY ON THE SANDBOX'S TWO
  VIRTUAL CPUS: 31.1 s -> 24.1 s at 16 Mbit, 1.29x from 2 threads (the NTL
  gcd took 44.4 s in that run).  Two vCPUs that may share a core say little
  about 4-6 real ones: `./gcdbench 136279841 588 4194304 quick 4` prints
  the number that matters.  Under --pend-max 1 the scan waits for the
  gcd, so idle cores are otherwise wasted during it.  CPU products only:
  it does nothing under --gpu-gcd, --gcd-ntl or --ecg-xgcd.  Needs a
  thread-safe NTL (NTL_THREADS, the default) and gf2x >= 1.2; total gcd
  threads = --gcd-threads x --gcd-mt.  Results are identical by
  construction (same products, same order of additions); gcdstress runs a
  third of its cases on three threads, clean under ThreadSanitizer.

  MODES
    default                the certified chain on CPU multiplications.
    --gpu-gcd              the same chain with its large products on the
                           GPU (certified as before; the hook's
                           multiplications are covered by the same folds).
                           Was wall-neutral vs NTL (63.0 vs 63.6 s) with
                           the OLD full application and before the FFT
                           tuning: both changes favour it, neither has been
                           measured.  Under --pend-max 1 the GPU is idle
                           during every gcd.
    --gcd-ntl              plain NTL GCD.  The input is verified on arrival
                           and a reported factor is verified; the gcd
                           itself is NOT checked.  The banner says so.
    --ecg-xgcd             certify with one NTL XGCD of the whole problem,
                           Bezout identity fold-verified.  ~1.4x NTL's
                           gcd.  An independent reference for the chain.
    --ecg-dup              NTL, twice, compared; third run on a tie.
    --ecg                  accepted, redundant (factor_ec's option name).
    --no-ec                NTL (or the uncertified engine under --gpu-gcd),
                           as before this round.
  A failed certificate is a fault DURING the gcd: it is rerun once; twice
  failed is an EC event and a restart.  If the chain ever declines (a
  half-gcd postcondition fails: never observed) the gcd is certified by the
  XGCD instead, so "not certified" cannot happen in an NTL build.
  Below --gcd-finish-bits (4 Mbit) the pair goes to the verified XGCD; at
  small r that is the whole gcd.

OPTIONS (all new)
  --no-ec  --ecw N  --ect  --eci0  --ec-retries N  --ec-fault SITE:N
  --gcd-mt N  --gcd-ntl  --ecg-xgcd  --ecg-dup  --ecg
  --gcd-finish-bits N  --gcd-full-apply
  --bench R S --bench-gcd now times NTL, then (under --gpu-gcd) the
  uncertified engine, then the certified gcd the configuration would run.
  Environment: TSFACTOR_ARGS="--ect,--ecw,4" (comma or space separated) is
  appended to the command line -- for wrapper scripts whose configuration
  can set environment variables but not arguments (mersenne_trinomial.py's
  tsfactor_env line splits on whitespace: use commas).
  Detections go to stderr immediately and to PREFIX.ec.log (created only
  if something happens).  The exit summary counts blocks, windows,
  detections by category, restarts, repairs, transfer re-reads, gcd
  re-runs; --ect adds a cost table (it inserts device synchronisation, so
  use it to measure, not in production).
  Exit status 3 = persistent fault (EC_FATAL).  mersenne_trinomial.py
  relaunches tsfactor regardless of exit status; the devkit's
  mersenne_trinomial.ec.patch makes it stop on 3.

COST OF THE SCAN CHECKS (ESTIMATES -- the emulator cannot time a GPU)
  per block     1 table pass (about one Horner: ~1.2 ms at m=24 measured
                in R2) + 51 MB of streaming folds + a 2.4 KB readback
  per window    m squarings + 1 digest pass
  per s         k+m squarings + 1 modmul (init verification), ~0.25 s
  => expected 0.5-1% of scan time at m ~ 30, --ecw 8.  `--bench R S` now
  prints the measured EC kernel times and a projected percentage per m.
  VRAM: 5 residues + small = 81 MB at r=136279841.  Host RAM: one extra
  h-table copy while a mid-interval rollback state is held.

VALIDATION (emulation)
  selftest, new suites:
    EC: device folds vs host (48 (r,s,m) cases)
    EC: block predictions vs real C, A*C, A*C mod T
    EC: one flipped bit trips the matching check
    EC: h-table chain, clean / one flip / idle flip
    EC: closed-form table digest (init verification)
    EC: no false alarms (~6500 blocks, ~4100 windows across suites 4-9)
    EC: single-fault sweep -- 14 sites, 216 faults: 0 wrong answers with
        checking; 81 of 206 wrong without
    EC: faults under speculation (84 runs, answers only)
    EC: persistent fault gives up cleanly (EC_FATAL)
    EC: restart from a mid-interval verified state
    EC: idle flip repaired from the pre-wait snapshot
    EC: certified gcd == NTL (75 gcds: chain/CPU, chain/GPU hook, XGCD,
        declined chain, chain on 3 threads)
    EC: certified gcd under faults (600 runs: every fired fault caught)
    EC: scans with certified gcd; faults inside the gcd (reruns)
  The same selftest built with -DEC_NBLK_MAX=1 (every fold kernel takes
  many strides per thread, as at production size) passes.
  The fault sites (also --ec-fault): h hmid a c t red idle init xferh
  xfera snap hold job gcd.

  gcdstress: 3100 randomized inputs up to 200000 bits (prescribed quotient
  sequences incl. all-degree-1 and huge straddling quotients, planted
  common factors, b | a, a == b, zero operands, the production shape; NTL
  finish threshold from 64 bits up), four engines each: 0 mismatches,
  0 spontaneous declines.

  tests/ts_regress.sh NEW ORIG: r = 3217, 4423, 9689 (294 survivors) in
  eleven configurations each, results identical to the ORIGINAL
  (pre-round) binary; options from the environment; eleven --ec-fault
  runs (ten caught with identical results, one landed in a snapshot that
  was never read again); persistent fault -> exit 3; three interruptions
  and resumes; a fault after a resume.  All PASS, also under ASan + UBSan.

  Production exponent, emulated (m=8, q0=4, s=320, skip 55; the oracle
  says a factor of degree 74):
    default     (final binary) result line identical to the oracle, 4
                blocks + 2 windows verified, 0 detections, the gcd
                certified by the chain in 660 s
    --ecg-xgcd  (earlier binary, when that mode was spelled --ecg) the
                same, the gcd certified by the XGCD in 1360 s
  (NTL's plain gcd on this input size and machine: 972 s.)
  These are the only tests in which the fold kernels and the certified
  chain ran inside tsfactor at production size.

  What the sweep shows about consequences (unchecked column):
    h, hmid, init, idle  ~always wrong: the table stays wrong forever
    a, c, t, red         wrong only if the fault lands in the hit interval
                         at or after the factor's block (1 in 30 here)
    gcd                  a hit turned into a miss is silent; a clear
                         turned into a bogus hit is REPORTED AS A FACTOR
                         without the divisibility check

KNOWN GAPS
  1. Not compiled by nvcc; not run on hardware.  Emulation is sequential:
     a race in a kernel would not show.  The EC kernels are gather-form
     with one writer per output word (k_ec_or4/k_ec_neq have many writers
     of the SAME value), which is why a race is unlikely -- not proof.
  2. The gcd timings are sandbox timings on an untuned gf2x.
  3. Two faults in ONE window with identical error polynomials cancel in
     the XOR accumulator.  The realistic instance is a stuck bit hitting
     the same cell twice; it cancels in about half the windows, is caught
     in the others, and then fails every retry -> EC_FATAL.  --ecw 1
     removes the window.
  4. Control flow (loop counters, k, q) is not covered by any identity.
  5. CanZass / the fine-DDF resolution of a NONTRIVIAL gcd are checked only
     through the final "does the reported factor divide T, and is its
     degree in the interval" test.  That makes a wrong factor impossible
     to report; it does not prove that the reported factor is the one of
     LEAST degree if the equal-degree split itself were faulted.

WHAT TO RUN ON THE GPU FIRST  (details in TESTPLAN_EC.md)
  1. make tsfactor && ./tsfactor --selftest          expect 32 PASS
  2. ./tsfactor --selftest --selftest-reps 20
  3. make gcdbench gcdstress && ./gcdstress && ./gcdbench 136279841 588
  4. ./tsfactor --bench 136279841 588 --bench-gcd [--gpu-gcd]
     (EC kernel times + projected overhead; NTL vs certified)
  5. one known survivor with and without --no-ec, -v -v -v --ect:
     identical result line, 0 detections, and the --ect total against the
     wall-clock difference
  6. the same survivor with --ec-fault h:200, then idle:1, then t:50
  7. tests/ts_regress.sh ./tsfactor

OPEN QUESTIONS / NEXT STEPS
  - gcdbench on the production machine: is the certified chain faster than
    NTL there too?  And is --gpu-gcd now faster still?  If the latter, the
    recommended invocation gains --gpu-gcd.
  - Frequency-domain batching on the CPU.  The four products of a matrix
    application share operands (6 forward + 2 inverse transforms instead of
    12) and a 2x2 matrix product needs 8 + 4 instead of 24.  The GPU hook
    already does this (mat2_apply); on the CPU it needs gf2x's FFT
    interface (gf2x-fft.h) instead of NTL's mul.  Estimated: a further
    25-35% off the CPU gcd.  This is the next gcd speedup if the gcd is
    still the bottleneck.
  - Strassen for the 2x2 matrix product (7 products instead of 8, as
    gf2x/apps/halfgcd.cpp does): about 4% of the gcd.  Small and safe.
  - Fuse k_ec_block_pass into k_horner_fused's read stream, or the digest
    into the last squaring's store, if --bench shows the table pass matters.
  - Control-flow guards (redundant counters; assert k2 == k + q*m - 1).
  - Port the closed-form init check to factor_ec (there it replaces a
    duplicate init costing ~7.6 s per s with ~2 s).  R9: done.

---------------------------------------------------------------------------
## Round 9 (the gcd's base case; threads by default; a schedule that measures itself)

Written in the error-checking conversation (its round 5), from Gord's logs
of the Round 8 test plan on the real hardware.

WHAT GORD'S RUN OF ROUND 8 SHOWED  (RTX 2070 SUPER, 6-core Zen 2, tuned gf2x)
  - nvcc compiles it (5 unused-variable warnings); --selftest 32/32, 21
    consecutive runs; ts_regress.sh ./tsfactor all PASS; four injected
    faults at production size caught with the same result line; interrupt
    and resume fine.  THE ERROR CHECKING WORKS ON THE REAL CARD.
  - scan checks: --bench projects 0.6% (m = 24..32); a real survivor
    (s=12337659, skip 262) measured +1.0% (124.0 -> 125.2 s of scanning).
  - but the survivor took 305.5 s instead of 280.2 s, because each of its
    three gcds took 59 s instead of 51 s: Round 8's default gcd, measured
    27-32% faster than NTL in the sandbox, was 6% SLOWER on the real machine
    (gcdbench: NTL 51.9 s, certified chain 55.1 s; 59 s inside tsfactor).
  - the gcd was 58% of that survivor's wall time (177 of 305 s).
  - --gcd-mt 4: 35.1 s, only 1.57x (2: 42.1 s, 3: 39.7 s, 5: 35.1 s).

DIAGNOSIS
  The sandbox's gf2x was the distribution package (no PCLMUL): its products
  are ~10x slower than a source-built gf2x, so there the gcd was nothing
  but large products.  With fast products the rest of the engine showed.
  1.57x from 4 threads means half the time was outside the threaded
  products, and --bench-gcd had been printing why all along:
      mults: gpu 0 cpu 135960386
  136 million multiplications per gcd -- the base case.  Below 4096 bits
  hyb::hgcd did Euclid one division step at a time on std::vector
  operands, each step followed by two bit-level shift-xor "products" to
  maintain the matrix, each of those allocating, each taking a mutex to
  bump a statistics counter.  A profile confirmed it: ~90% of the engine's
  own instructions were in that loop.
  LESSON, recorded so it is not relearned: gcd timings from a build with
  the distro gf2x say nothing about production.  The sandbox now builds
  gf2x from Gord's source tree (hwdir x86_64_pclmul, untuned thresholds);
  with it NTL's 136 Mbit gcd takes 52-53 s there, the same as on his
  machine, and the round-8 engine reproduces his +6%.

WHAT CHANGED

1. gf2_hgcd_base.h (NEW): the word-level base case.
   The polynomial form of Lehmer's method.  Take the top 64 bits of the
   pair (same alignment); run Euclid on those two words, accumulating a 2x2
   matrix of word-sized polynomials (hgb::euclid64: shifts and xors); apply
   it to the operands and to the accumulated matrix with carry-less word
   products (hgb::lin2, PCLMULQDQ through ecf_cl64) -- about 31 quotient
   bits per pass.  Fixed stack arrays, no allocation, no library call.
   EXACTNESS: no carries in GF(2)[x], so the rule is clean.  With the
   dividend's leading bit at bit 63 of the window, a division step whose
   divisor has window degree v is the TRUE step iff 2v >= 63.  So the
   window Euclid runs while the divisor's degree is >= 32 (the ordinary
   half-gcd rule for a 64-bit pair) or until the true degree would drop
   below the caller's target, and the result is not approximate: quotient
   sequence, matrix and reduced pair are IDENTICAL to the old loop's.  A
   quotient of degree >= 32 (rare; it happens with sparse inputs) takes one
   plain multiword division step.
   The old loop is kept as hyb::hgcd_base_ref: it is the reference
   (hyb_base_selfcheck compares the two word for word) and the fallback if
   the word-level routine ever declines (size bound; never observed).
   Hand-over size: hyb_base_bits, default 2048 (--gcd-base-bits; anything
   from 512 to 8192 measures the same within noise; maximum 16320).
   In certified mode a top-level base case is verified as ONE matrix step
   (cert_matstep), like every other step of the chain.

2. Products call gf2x directly.
   cpu_mul now calls gf2x_mul on the engine's word arrays instead of
   converting both operands to NTL::GF2X and the result back.  Compile-time
   switch -DHAVE_GF2X, set by the Makefile when gf2x_check.cpp (NEW) links;
   without it the NTL path remains.  gf2x_mul is re-entrant (it allocates
   its own pool when called with none), which the threads rely on.
   The statistics counters are atomics; the mutex is gone.

3. Division steps: a quotient shorter than 64 bits is done by shift-xor
   passes at any operand size (it was converted to NTL above 65536 bits).

4. Threads.
   --gcd-mt now defaults to AUTOMATIC: (cores - 1) / gcd-threads, at most 4
   (the selftest stays on 1).  hyb_mt_min_bits 32768 -> 65536: a thread is
   spawned per product, ~50 us, and a 32 kbit product now takes ~20 us.
   Threads and the GPU hook work TOGETHER: under --gpu-gcd the products
   below the hook's size threshold run on the threads (they used to run
   serially whenever a hook was present).

5. The engine is the gcd backend whether or not checking is on.
   --no-ec used to mean NTL's gcd; it now means the engine, uncertified
   (g_engine_cpu).  --gcd-ntl selects NTL in either case.

6. The interval schedule measures its own G.
   --sched opt needs G = (seconds per gcd) / (seconds per scanned degree).
   It was the constant 4000 (63 s / 15.8 ms).  It is now an exponential
   average of the measured gcd time over the measured scan rate
   (g_cost_gcd, g_cost_deg, sched_G_now), process-wide, so every survivor
   after the first starts informed; 3000 until the first gcd finishes.
   --sched-G N fixes it, as before, and is what the selftest and the
   regression use (a measured G makes the interval boundaries depend on
   timing; results never do).  -v -v prints the G in use.
   This matters now: with the gcd several times cheaper the optimal
   intervals are several times shorter.

7. Checkpoints are deleted when their s is finished.
   PREFIX.ckpt, .ckpt.1, .ckpt.2 (0.5 GB each at r=136279841) used to stay
   on disk after the result line was written.  remove_ckpts runs right
   after the result file's fsync.

8. Pre-wait snapshot threshold 30 s -> 2 s (SParams::ec_presnap_secs).
   Gord's idle:1 demo restarted the first interval (16 s of scanning plus
   a second 59 s gcd) because that interval was under the 30 s threshold.
   The snapshot is taken while the scan would be waiting for the gcd
   anyway, so it is free in wall time; now any interval worth 2 s gets one
   and an idle flip costs a reload.

9. nvcc's five warnings: the bench autotune now restores the FFT
   configuration it changed (it had been leaving its last trial setting in
   place for the gcd bench that follows); allow_no_ntl exists only in
   builds without NTL.

10. Tools.  gcdbench shows every generation of the engine side by side
    (round 3: full apply; round 4: split apply; now: word-level base case),
    the certified chain on one thread, and on as many as tsfactor would
    pick; built with -DHYB_PROF it prints where the time goes.  gcdstress
    adds the base-case-vs-reference comparison (124,000 small pairs of
    every shape and 3100 stress cases at seven hand-over sizes: identical).
    ts_regress.sh checks that no checkpoint file is left behind.

NUMBERS  (136 Mbit, `gcdbench 136279841 588`)
                                  Gord, Round 8 code     sandbox, Round 9 code
                                  (tuned gf2x)           (gf2x from the same source)
    NTL GCD                          51.9 s                 53.4 s
    CERTIFIED, NTL XGCD              60.9 s  +17%           63.4 s  +19%
    engine as of round 3             78.2 s  +51%           70.8 s  +33%
    engine as of round 4             54.8 s   +6%           47.2 s  -12%
    engine now, uncertified                                 37.7 s  -30%
    CERTIFIED chain, 1 thread        55.1 s   +6%           38.8 s  -28%
    CERTIFIED chain, 2 threads       42.1 s  -19%           24.6 s  -54%  (22.7 s in another run)
    CERTIFIED chain, 4 threads       35.1 s  -32%           (two cores only)
  (The sandbox's "round 3/4" rows are those algorithms inside today's code,
  so they already benefit from the direct gf2x calls.)
  Where the time goes now, one thread: products >= 64 kbit 87%, smaller
  products 6.5%, base case 2%, everything else 4.5%.  The serial fraction
  fell from ~50% to ~13%, so four threads should give about 3x instead of
  1.57x: expect the certified gcd near 40 s on one thread and 12-15 s on
  four on Gord's machine.  NOT MEASURED THERE YET.
  Production-size emulated scan (s=320, the oracle's degree-74 factor):
  same result line, gcd certified in 23 s on two threads (Round 8: 660 s on
  the distro gf2x).

MEASURED AND NOT ADOPTED: frequency-domain batching on the CPU
  Round 8 proposed it as the next gcd speedup (est. 25-35%).  gf2x exports
  the interface (gf2x-ternary-fft.h: dft / addcompose_n / ift), and the
  devkit's experiments/fftbatch_bench.cpp times it against separate
  gf2x_mul calls: 0% at 130 kbit operands, 12-25% from 2 Mbit up for the
  ternary FFT, and the Cantor FFT loses everywhere.  That is ~10% of a
  single-threaded gcd.  It does not combine with threads (6 transforms,
  then 4 pointwise passes, then 2 inverses is slower on four cores than 4
  whole products side by side), and the distro libgf2x does not export the
  interface at all.  Threads give 3x; this would give 1.1x; not adopted.
  The GPU hook, which does batch (cheap pointwise products in the additive
  FFT), is the place for it.
  Also not done: Strassen for the 2x2 product (4% on one thread, nothing
  on four).

OPTIONS
  new:      --gcd-base-bits N
  changed:  --gcd-mt N      default automatic (was 1)
            --sched-G N     default measured (was 4000)
            --no-ec         gcd = the engine, uncertified (was NTL)
  Makefile: GF2X_OK / -DHAVE_GF2X (automatic), gf2x_check.cpp,
            gf2_hgcd_base.h in the tsfactor and emulation rules.

VALIDATION (emulation and CPU tools; g++ 13.3; gf2x from Gord's source)
  - tsfactor --selftest 32/32 (certified-gcd suite now 90 gcds: + threads
    sharing the work with the GPU hook); repeated; ASan + UBSan.
  - ts_regress.sh against the ORIGINAL (pre-Round-8) binary: all PASS.
  - gcdstress: base case == reference (124,000 small pairs + 3100 cases),
    all engines == NTL, a third of the cases threaded; ASan + UBSan;
    ThreadSanitizer; products through NTL (GF2X_OK=0); portable carry-less
    multiply (-mno-pclmul).
  - one emulated scan at r=136279841.

NOT VERIFIED
  - Round 9 has not been through nvcc or run on a GPU.  All its changes are
    host code.
  - The gcd on more than two cores; on the tuned gf2x; --gpu-gcd with
    threads at production size (emulated at small sizes only).
  - The self-measuring schedule over a long production run.

WHAT TO RUN FIRST  (details: TESTPLAN_R5.md)
  1. make tsfactor gcdbench gcdstress      (the first line printed should
     end ", gf2x called directly")
  2. ./gcdstress ; ./gcdbench 136279841 588
  3. ./tsfactor --selftest
  4. ./tsfactor --bench 136279841 588 --bench-gcd   (and with --gpu-gcd)
  5. the survivor of Round 8's step 5, default options, -v -v -v

OPEN QUESTIONS / NEXT STEPS
  - The numbers above on the real machine.  If --gpu-gcd beats the threaded
    default there, the recommended invocation gains --gpu-gcd; if not, the
    GPU hook is only worth keeping for machines short of cores.
  - --gpu-gcd-min-bits (2 Mbit) was tuned against a slower CPU side.
  - With the gcd at ~13 s the scan is ~80% of a survivor again: the next
    improvement has to come from the scan (FFT transform, squaring), not
    from the gcd.
  - Control-flow guards; fusing the EC table pass into the Horner kernel
    (1.36 ms vs 1.08 ms per block: that is most of the 0.6%).

---------------------------------------------------------------------------
## Round 10 (one driver, two backends: tsfactor_cpu; tuning at start; per-survivor checkpoints; the optimal schedule)

Written in the error-checking conversation (its round 6), from Gord's
message with the TESTPLAN_R5 logs, the news below, the public repository
(github.com/nclvrps/mersenne_trinomial) and four requests.

THE PRIMITIVE TRINOMIAL
  x^136279841 + x^12338357 + 1 is PRIMITIVE.  tsfactor found no factor
  (result line "12338357 primitive", i.e. none up to the Swan bound r/3),
  and irred confirmed irreducibility; 2^136279841 - 1 is prime, so
  irreducible means primitive.  An independent recheck by a second program
  on other hardware is still worth having before any announcement (a GPU
  irred, ~8 h instead of days, would be the fast way: see the irred
  handoff).

WHAT GORD'S RUN OF ROUND 9 SHOWED  (TESTPLAN_R5: RTX 2070 SUPER, 6-core Zen 2)
  - nvcc builds warning-free; --selftest all PASS; gcdstress PASS.
  - gcdbench 136279841 588 (several runs, spread under 1%):
        NTL GCD                      51.0 s
        CERTIFIED chain, 1 thread    36.3 s   (-29%; predicted ~40 s)
        --gcd-mt 2                   23.7 s   (1.53x)
        --gcd-mt 4                   17.0 s   (2.14x; predicted 12-15 s)
        --gcd-mt 6                   17.1 s   (2.13x)
    One thread came out as predicted; the threads saturate at ~2.1x from 4
    on (the largest products are memory-bound; four of them at once fill
    the memory system).  Recorded so it is not re-predicted.
  - --bench-gcd inside tsfactor: CPU certified 21.7 s, --gpu-gcd 19.1 s.
    --gpu-gcd stays in the recommended invocation (Gord uses it).
  - The step-5 survivor (s=12337659, skip 262): same result line, three
    gcds at 17 s -- but 342 s in all (Round 8: 305 s), because the third
    interval, 5573..21862, scanned 16,000 degrees past the factor at 5816.
    His question: "after resuming, G is reset to the default of 3000 --
    intentional?"  No.  G was measured in-process only; it is now saved in
    the checkpoint (5. below).  And the planning itself was the bigger
    problem (5. below): with the Round 10 schedule this survivor would
    take about 177 s.
  - Results identical across the three step-5 runs and to Round 4.

REQUESTS AND WHAT WAS DONE
  a. Tune automatically at the start of a run, not when resuming unless
     the version or platform changed; --retune as in coarse_sieve; no more
     GF2C_* environment variables.                      -> 3.
  b. r and s in the checkpoint names (as irred), so one s can be set aside
     while others continue.                             -> 4.
  c. Merge factor_modified_20260830.cpp into factor_ec. -> factor_ec 3.01
     (factor_ec/BUILD_ec.md).
  d. factor_ec lags tsfactor (manual -m/-q, no checkpoints, old gcd): port
     the improvements, or unify the CPU and GPU code.   -> unified: 1, 2.
  e. irred: no more reading of 0.20 checkpoints.        -> irred devkit r3.

1. ONE DRIVER, TWO BACKENDS
   tsfactor.cu was 4941 lines, all of it CUDA-compiled.  Now:
     ts_core.h (NEW, ~4300 lines)  everything that is not arithmetic on
                       residues: survivor loop, schedule, gcd pool and the
                       certified gcd, checkpoints, the error-checking logic
                       (the fold algebra), fine DDF, the selftest suites,
                       option parsing and main (ts_main).  No CUDA.
     struct TsDev (in ts_core.h)   the interface.  A backend owns the
                       h-table (m residues), A, C and the checking state
                       (digest D, folds) and implements: init / set_m /
                       set_s / fini; init_h_at, reset_A, horner_C,
                       mul_A_by_C, square_all_step, square_steps; the EC
                       hooks (ec_setup, ec_block_pre, ec_read_block,
                       ec_chain_reset, ec_window_check, ec_verify_table_at,
                       table_fold, hold_fold); transfers of h and A; the
                       hold table; fault injection; time_square/time_mul.
     struct TsPlatform (ts_core.h) what differs between the programs: name,
                       tuning fingerprint, extra options, tune/apply/
                       describe, choose_m, bench, selftest, defaults.
     tsfactor.cu (1495 lines)      the kernels (unchanged), TsGPU, the GPU
                       multiplier hook, the FFT sweep, gpu_bench,
                       GpuPlatform, main.
     ts_cpu.h (NEW)    TsCPU.
     tsfactor_cpu.cpp (NEW)        CpuPlatform and main; g++ only.
     gf2_trin_host.h (NEW)         the host bit-level oracles, moved out of
                       gf2_trinomial_cuda.h so the CPU build includes no
                       CUDA header.
   The state is bit-identical between backends, so a checkpoint written by
   one build resumes in the other (tested both ways, 6. below).

   Evidence that the port changed nothing: ts_regress.sh against the
   ORIGINAL (pre-Round-8) binary, every configuration identical, for both
   builds; selftest all PASS for both; and a new GPU-build suite, "CPU
   backend == GPU backend, step by step", runs TsCPU and TsGPU side by side
   on 10 (r, s, m, k) cases and compares h-table, A, C, D, the table folds
   and the block folds after the init and after every block.
   Latent bug fixed in the port: TsGPU::set_m did not free the hold table,
   so a change of m would have used one of the old size.  A change of m
   can now happen (a resumed survivor keeps its checkpoint's m).

2. tsfactor_cpu
   The same program -- command line, results file, checkpoints, schedule,
   certified gcd, error checking, fine DDF -- with the arithmetic on the CPU
   (ts_cpu.h).  Meant for the CPU stage: coarse_sieve's survivors (skip 55)
   up to d ~ 279, on cheap cloud cores, where it replaces factor_ec.

   Squaring.  BLZ in place, as factor.cpp's fastsqr (factor_modified's
   version of it), for s odd and > 128.  factor.cpp flips an even s to the
   reciprocal trinomial (r - s is odd), and every residue with it -- the
   reason tsfactor's and factor's states could never be compared.
   tsfactor_cpu does not flip: s even gets its own in-place reduction,
   derived in ts_cpu.h's header.  In the scrambled order position
   p >= alpha+1 stands for x^(2p) = x^(2p-r) + x^(2p-r+s).  The first term
   is odd and stays at p.  For s even the second is odd too, at position
   p + s/2, final -- no cascade -- except for the top s/2 positions, where
   2p-r+s >= r and it reduces once more to two even terms, at positions
   p-r+s/2 and p-r+s, both below s.  So: XOR the top s/2 bits into [0, s/2)
   and into [s/2, s); then bits [alpha+1, r-s/2) into themselves shifted up
   by s/2, top down; then the usual interleave.  Odd s <= 128 (64 of the 68
   million) use a generic spread-and-fold squaring (4x slower).
   Products: gf2x_mul, then the two linear fold passes, as word runs.

   Speed.  The first version was 1.6x slower than factor_ec per degree.
   Two causes, both fixed: (a) the hot loops read the geometry through a
   struct reference that stores could alias, so nothing vectorised -- the
   squaring took 8.6 ms against factor_modified's 2.7 ms on the same data;
   rewritten with plain values and __restrict__, 2.6 ms; (b) the table was
   advanced one squaring of every slot at a time (the GPU's order), so each
   step streamed all m residues; TsCPU now squares one slot m times before
   the next (TsDev::square_steps; the GPU keeps the default), working set
   two residues: another 30-40% here.  The reduction became word runs (23
   -> 8 ms).  Numbers (one core of the sandbox's 2.1 GHz Xeon, gf2x built
   from Gord's tree, r = 136279841):
       squaring 2.9-3.4 ms     product 1.1-1.25 s     reduction 8 ms
       m = 19-20 (tuned)       ~0.13 s per degree with checking
       error checking +3.3% (per block: table pass 26 ms, product folds
       18 ms; chain check 66 ms per window)
   Production shape, s = 588, skip 55, maxd 279, run one after another:
       factor_ec 3.01          84.3 s  one interval 56..279, scan 30.3 s
                                       (0.135 s/degree), NTL gcd 48.1 s
       factor_modified 2.02    83.2 s  scan 0.131 s/degree, gcd 49.2 s
       tsfactor_cpu, final     84.7 s  tuning 3.7 s (once per process),
                                       init 5.6 s, one interval 56..293
                                       (m = 17) at 0.130 s/degree, certified
                                       gcd 43.9 s
       tsfactor_cpu, G0 200    135.5 s the same scan rate, but the first
                                       interval was planned before any gcd
                                       was timed: two intervals, two gcds
   So the scan runs at factor's rate, with checking.  With G0 = 200 the
   schedule split 56..279 in two (a coin toss in expectation at G ~ 200,
   a clear loss at the measured G ~ 360 here, ~280 with Gord's 36 s gcd);
   the CPU default is now G0 = 300, which takes one interval.  Expected per
   survivor on Gord's machine: about factor_ec's time minus 15 s (certified
   gcd 36 s against NTL's 51 s), plus the tuning once per process.
   Full-size cross-check: six random s (skip 1, maxd 40), tsfactor_cpu and
   factor_ec 3.01 give identical result lines (factors of degree 2 to 16,
   both parities of s), and again after the speed work.

   Defaults: one process per core (--gcd-threads 1, --pend-max 1, one
   thread inside each gcd, --threads 1); schedule G0 300.  --threads N
   splits the slots between N squaring threads (OpenMP; 2 threads halve
   the table step here).  Memory at r = 136279841, m = 19 (MiB, as the
   start-up line prints them): h-table 325, scratch 227, the hold table
   (m residues, ~310) when an interval has more than one block, and one
   h-table snapshot (309) per interval with an outstanding gcd: about
   1.2 GB per process.  GPU-only options
   (--device, --fft, --legacy-sq, --gpu-gcd) are refused with a message.

   A NEAR MISS, RECORDED.  The word-run reduction first assumed that the
   scratch beyond its logical end was zero.  It is not after the tuning,
   which runs at s = (r-1)/2 and leaves words there; a later, smaller s
   then read them.  The small-r selftests reuse a device only with s
   increasing, so they passed; the first production-size run failed its
   init verification four times in a row and stopped with exit status 3,
   "persistent fault", writing nothing -- the error checking did its job
   on our own bug.  Fixed (reduce() clears the words pass two reads), and
   the product test now reuses one device with s DECREASING (verified to
   fail without the fix).

3. TUNING AT START
   A run times its configurable arithmetic before it scans.  The GPU build
   sweeps the FFT configurations (fused transform, 2-4 Taylor x 2-4
   butterfly levels, plus legacy; seconds) and then times t_sq and t_mul at
   the winner to choose m (even, 8..64); the CPU build times t_sq and t_mul
   (m = round(sqrt(t_mul/t_sq)), 4..64; 4 s at full size).  The record --
   TsTune: FFT configuration, m, t_sq, t_mul and a fingerprint
       "tsfactor round 10 on <GPU name> (sm_XY, N SMs)"
       "tsfactor_cpu round 10 on <CPU model> (N CPUs, T threads)"
   -- goes into every checkpoint.  A run whose first resumable checkpoint
   carries its own fingerprint adopts the record ("tuning: from the
   checkpoint of s=..."); another round or another device tunes again
   (saying why); --retune always tunes; --no-tune takes the compiled-in
   defaults (m still timed unless --m); --fft T,B[,C] | legacy pins the
   FFT (what the GF2C_* variables did); --m pins m.  --retune with
   --no-tune is refused, as in coarse_sieve.  There is no --tune: tuning
   is what a run does unless told otherwise (coarse_sieve has none either).
   GF2C_FFT, GF2C_TAYLOR_LV, GF2C_BFLY_LV, GF2C_FUSE_MAX_CH are no longer
   read (gf2c_read_env is gone; gf2c_clamp_config keeps values in range).

4. PER-SURVIVOR CHECKPOINTS
   PREFIX_r<r>_s<s>.ckpt (+ .1, .2) and PREFIX_r<r>_s<s>.fine (the fine-DDF
   standby file), one set per survivor.  At start the run looks for them
   for every pending s of ITS list; those s go first (list order), the rest
   follow.  Checkpoints of s not in the list are kept and listed ("kept for
   later"); running a list that contains such an s resumes it.  Files of an
   s already in the results file are deleted.  A skip mismatch or an
   earlier format is reported and ignored; a round 1-9 checkpoint
   (PREFIX.ckpt, one per prefix) is recognised and reported with its s
   ("finish it with the earlier binary, or delete it") -- the new format is
   not backward compatible, as agreed.
   One process per prefix: PREFIX.lock is flock()ed for the life of the
   process; a second run with the same --out stops with a message (exit 1).
   The lock file stays behind (deleting it at exit would race; harmless).
   Format version 2: magic "TSFC2", 408-byte header (static_assert-pinned)
   with the tuning record, the measured costs (5.) and reserved space.

5. THE SCHEDULE: EXPECTED-COST OPTIMUM BY DYNAMIC PROGRAMMING
   --sched opt (the default since Round 9) planned with the stationarity
   recurrence k_{j+1} = k_j^2 / k_{j-1} - G, which carries the previous two
   points: when G changes mid-run (measured: 3000 until the first gcd,
   then ~1300) the trajectory keeps the old G's shape.  Expected cost
   relative to the optimum (skip 262, K = r/3, survival S(k) = (16/9)/k;
   simulation reproduces Gord's q sequences exactly):
       Round 9 code, G 3000 then 1300 (his step 5)     +40.9%
       Round 9 code, G fixed at 1300                    +7.0%
       Round 9 code, G fixed at 4000 (Round 6-8)        +5.3%
       linear, q0 = 20                                  +0.7%
       Round 10 (dynamic programming)                    0
   Round 10 solves V(k) = min_{k'>k} [(k'-k) + G + (k/k') V(k')], V(K+1) = 0,
   on a geometric grid (ratio 1.002, ~6000 points to r/3, 11 ms) and
   re-solves when G moves by more than 2%; it plans from wherever the scan
   is, so a resume, a G change or an -Z cap cannot derail it.  For Gord's
   step-5 survivor (G0 1500, then 1300): 263..1062, 1063..2598, 2599..5062,
   5063..8550 -- four gcds and 8288 degrees, ~177 s, instead of 342 s.
   The measured costs (seconds per gcd, per degree) go into every
   checkpoint, and a resumed run starts from them (-v prints "[schedule
   costs from the checkpoint: ...]").  Selftest: DP == brute force on all
   integer partitions for three G, and a full-size solve that is monotone
   and fast.  --sched-rho is accepted and ignored (the DP needs no floor).
   CPU regime (56..279, G ~ 300): one interval, matching Gord's factor_ec
   setting (-q 16 -m 14 covers 56..279 exactly).

6. TESTS AND TOOLS
   selftest: the CPU build runs every scan/EC/gcd suite on TsCPU plus its
   own kernel suites (squaring 3934 cases of both parities and the generic
   path vs the bit-level oracle; product, mul-by-x and squaring on one
   device with s decreasing; word-run fold vs windowed fold, 77 cases); the
   GPU build runs those too, plus the cross-backend suite.
   tests/ts_regress.sh: detects the CPU build ("CPU build" in --version)
   and skips the --gpu-gcd row there; new "linear" row; leftover pattern
   now PREFIX_r*_s*.ckpt*.
   tests/ts_ckpt10.sh NEW (either build; optionally the other build as a
   second argument): per-survivor names; a survivor set aside and resumed
   later; two interrupted survivors resumed first by one run; tuning
   measured at start / adopted on resume / --retune; the schedule's costs
   restored on resume; the prefix lock; a checkpoint of one build resumed
   by the other (tunes again, same result).
   Makefile: `make` builds everything this machine can (the CUDA build is
   skipped with a note when nvcc is missing); `make cpu`, `make cuda`;
   `make emultest` (both selftests, no GPU); `make regress` (both scripts
   on tsfactor_cpu, ORIG=... to compare with an older binary).  Removed:
   the emultest dependency on cantor_cuda (its source is gone: that target
   would have waited on stdin), the dead generic emul-% rule, the undefined
   CPU variable.

VALIDATION (sandbox: g++ 13.3, NTL 11.6 + gf2x from Gord's tree, 2 cores)
  - selftest all PASS: GPU build (emulated) and CPU build (also with
    --threads 2); both under ASan + UBSan.
  - ts_regress.sh against the ORIGINAL binary: all PASS, both builds; the
    CPU build also under ASan + UBSan.
  - ts_ckpt10.sh: all PASS, CPU->GPU and GPU->CPU; ASan for the CPU build.
  - full size: the six-survivor cross-check with factor_ec (identical);
    the production-shape timing above; TsCPU squaring and product checked
    against NTL's SqrMod/MulMod for s = 588, 12338357, 68139920, 200, 101.

NOT VERIFIED
  - Not compiled by nvcc.  The kernels are unchanged and the new host code
    uses nothing beyond C++14, but the CUDA file was restructured: build it
    first (TESTPLAN_R6 step 1).
  - The start-up FFT sweep's choice on the real card (it should pick 3/3,
    the Round 5 winner) and its duration.
  - tsfactor_cpu on Zen 2 or cloud CPUs: the slot-at-a-time order helps
    where two residues (34 MB) fit in the cache; on a Zen 2 CCX (16 MB L3)
    they do not, so expect less gain there than here.

WHAT TO RUN FIRST  (details: TESTPLAN_R6.md)
  1. make; ./tsfactor --selftest; ./tsfactor_cpu --selftest
  2. make regress (and ts_regress.sh ./tsfactor)
  3. ./tsfactor_cpu --bench 136279841 588 against factor_ec on one survivor
  4. the step-5 survivor again (expect ~177 s instead of 342 s)
  5. suspend/resume one survivor of a list (ts_ckpt10.sh does it small)

OPEN QUESTIONS / NEXT STEPS
  - The orchestrator: tsfactor_cpu could replace factor_ec in
    mersenne_trinomial.py's CPU mode (command line in TESTPLAN_R6 step 6);
    not changed here.
  - GPU irred on the TsDev pattern (the irred handoff has the sketch).
  - On the GPU the scan is ~80% of a survivor again: FFT bandwidth and the
    fused EC table pass remain the scan-side items.
  - CPU: at the tuned m the squarings and the products cost the same,
    sqrt(t_sq t_mul) per degree each, so halving either buys ~29%.  The
    squaring now matches factor_modified's; the product is gf2x's.

## Round 11 (small fixes from the R6 test plan; the CPU stage's last blocks)

Written in the error-checking conversation (its round 7), from Gord's
TESTPLAN_R6 logs (now in the repository: `logs/TESTPLAN_R6/`).  The main
work of that round was GPU irred (irred handoff §4b); tsfactor got the
fixes below.

WHAT GORD'S RUN OF ROUND 10 SHOWED  (RTX 2070 SUPER, 6-core Zen 2)
  - nvcc builds; two warnings (fixed, 1. below).  Both selftests all PASS,
    the GPU one ten times in a row (--selftest-reps 10); ts_regress.sh all
    PASS for both builds; ts_ckpt10 behaviour as designed.
  - Start-up FFT tuning on the card picked fused tlv=3 blv=3 (the round-5
    winner) in 10.5 s; t_sq 0.195 ms, t_mul 228 ms, m = 34.
  - The step-5 survivor (s=12337659, skip 262): 192.8 s (round 9: 342 s;
    predicted ~177 s): intervals 263..1078, 1079..2710, 2711..5362,
    5363..9136, the factor of degree 5816 found in the fourth, 8874
    degrees scanned.  Same results file as rounds 4-9 (sha256 8f7104e4...).
  - Setting a survivor aside and resuming it later works; the "kept for
    later" note was hard to spot (2. below).  The lock file stayed behind
    after a run (3. below).  A rerun with every survivor done still tuned
    the FFT for 10.5 s before saying so (4. below).
  - Step 5, tsfactor_cpu against factor_ec on one survivor (s = 588, skip
    55, maxd 279): 75.5 s against 74.9 s -- "somewhat similar, which might
    be unexpected".  It is what the numbers give; my round-10 prediction
    (~15 s ahead) was wrong because it compared the certified gcd with
    NTL's GCD (51 s in gcdbench), but factor_ec calls halfgcd.cpp's
    FastGCD, which took 42.5 s.  The whole difference, from the two logs:
        tuning (once per process)            +3.4 s
        start (m = 17 instead of 14)         +0.6 s
        14 degrees more (56..293, whole
          blocks of 17, vs 56..279)          +1.7 s
        0.123 vs 0.121 s per degree          +0.4 s
        certified gcd 36.6 s vs FastGCD 42.5 -5.9 s
    5. below removes the overshoot; in a process that does many survivors
    (tuning once) tsfactor_cpu should then be ~5 s (7%) faster per survivor
    than factor_ec, with full error checking and a certified gcd.  The
    number that matters for the cloud is still the one with every core
    busy (TESTPLAN_R6 step 5, second part).

CHANGES
  1. nvcc warnings: `allow_no_ntl` exists only in builds without NTL; the
     device name in the tuning fingerprint is cut at 120 characters
     (`%.120s`), so the 176-byte field can no longer truncate.
  2. The set-aside note is printed between blank lines as
     "*** NOTE: 1 checkpoint(s) for s not in this list are kept for
     later: ... ***", and again at the end of the run.
  3. The prefix lock file is deleted at every normal exit (also after an
     interrupt or a persistent fault).  Safe against a concurrent start: a
     process that gets the flock checks that the file it locked is still
     the one at the path (inode and device) and starts over if not.
  4. Nothing pending -> "done: nothing to do -- all N survivors of LIST
     are in PREFIX.results.txt", exit 0, before the device is set up or
     anything is tuned.
  5. Exact --maxd for one-interval scans.  When the whole scan of a
     survivor, skip+1 .. maxd, is one interval (the CPU stage), the tuned m
     makes the last block end up to m-1 degrees past maxd.  maxd_block_size
     picks m' in [3m/4, m] (never more: no memory growth) with the least
     modelled cost: m'(k0 + m'/2) squarings to start, then ceil(L/m')
     blocks of m'^2 squarings plus one product (t_sq, t_mul from the tuning
     record).  It applies only to a survivor started from scratch, without
     --m, -Z, or a checkpoint, and says once per change: "block size 16
     instead of 19 for the scan 56..279 (one interval): 14 blocks end at
     --maxd exactly (m=19: at 283)".  Full size in the sandbox (s = 588):
     Interval 56..279, 224 degrees.  With Gord's timings (m = 17): m' = 16,
     about 1.7 s less per survivor.
  6. TS_ROUND_STR "round 11": a round-10 checkpoint is resumed (format
     unchanged) but tunes again, as for any change of binary.
  7. A survivor with no factor up to the bound is reported as "s
     primitive" only when r is one of the 52 known Mersenne exponents
     (mersenne_exponent()); otherwise "s irreducible" -- the scan proves
     irreducibility, and primitivity needs 2^r - 1 prime.  Checked at
     r = 9001, s = 1599 (irreducible by survlaw, CPU irred and the emulated
     irred_gpu).

VALIDATION (sandbox)
  - selftest all PASS, CPU build and GPU build (emulated).
  - make regress: ts_regress.sh and ts_ckpt10.sh all PASS (CPU build).
  - by hand: the lock file is gone after a normal run; a second run of the
    same list prints "nothing to do" without tuning; the block-size choice
    at small r (keeps m when fewer, larger blocks are cheaper, as at small r
    where the product dominates) and at full size (above).

ON GORD'S QUESTIONS
  - "--sched linear, --m, --q0, -f: relics?"  --sched linear and --q0 are
    kept as test knobs (ts_regress and the selftest use them to vary the
    block structure while the results must not change); they could leave
    the usage text.  --m stays useful (pins m and skips the m timing).
    tsfactor has no -f.
  - Survival law for non-Mersenne prime r: measured in the sandbox, see
    `docs/harness_design.md` (repository top level), section "Survival
    law".  The 1/k law and the constant 16/9 do not depend on whether
    2^r - 1 is prime; the schedule needs no change for other r.

## Round 12 (irred's squaring kernels; tsfactor_gpu; "s uD" lines)

Written in the error-checking conversation (its round 8), from Gord's
TESTPLAN_R7 and irred TESTPLAN round 4 logs (`logs/TESTPLAN_R7/`,
`../irred/logs/TESTPLAN_R4/`).

WHAT GORD'S RUNS SHOWED
  - irred_gpu (round 4 of irred): x^136279841 + x^12338357 + 1 confirmed
    irreducible in about 4.2 h on the RTX 2070 SUPER (0.109 ms per
    squaring with error checking), against 2.3-2.7 days on the CPU.  Its
    start-up timing of the squaring kernels: k2 0.133 ms, k4 0.137, k8
    0.168, fused (tsfactor's) 0.240.  Hence this round's main item.
  - tsfactor R7: selftests and regression all PASS; the exact-maxd block
    size works (block size 14 instead of 17 for 56..279, 70.1 s against
    round 10's 72.0 s); the rerun says "nothing to do" in 3 ms; the "kept
    for later" note seen in production.
  - The all-cores comparison (Step_3_*cores*.log, s = 843 in every
    process, -z 40, m = 14; factor_ec scans 56..1063, tsfactor_cpu 56..924
    to 56..1119 as its schedule decides), mean wall seconds per process
    and, in brackets, seconds per degree scanned (tuning, start and three
    gcds included):
        processes   factor_ec          tsfactor_cpu
            1       258  (0.256)       249  (0.234)
            2       279  (0.277)       263  (0.249)
            4       340  (0.337)       296  (0.291)
            6       417  (0.414)       348  (0.365)
    factor_ec's gcd grows from 42.4 to 54 s with six processes, the
    certified gcd from 36.5 to 48-50 s.  tsfactor_cpu is 9% faster per
    degree on one core and 13% with six processes.  Both lose 35-40% of
    their per-core speed when six processes share the memory bandwidth.
    Gord's note: in the cloud the usual thing is one-core instances (an
    N-core spot instance costs more than N one-core ones), so the 1-core
    row is the cloud number.

CHANGES
  1. The squaring kernels of irred (include/gf2_trin_sqr.cuh, now in the
     top-level include/ directory, shared with irred_gpu): trsq_fused (the
     round-4 kernel, moved there from tsfactor.cu) and the wide kernels
     k2/k4/k8 (one thread per K output words, ~2.5 loads per word instead
     of 10).  TsGPU::sqk selects one; SQ_LEGACY (the spread + two fold
     passes) stays as the fifth path.  A run times the four kernels in
     TsGPU::init (s = r/4; >= 0.05 s or 200 squarings each) and prints
         GPU squaring kernel: k2 0.133 ms (fused 0.240, k4 0.137, k8 0.168;
         --sq-kernel to choose)
     before the FFT tuning, so t_sq and m are measured with the chosen
     kernel.  --sq-kernel auto|fused|k2|k4|k8|legacy pins it
     (--legacy-sq = --sq-kernel legacy).  The choice is not part of the
     tuning record: the checkpoint format is unchanged, and the timing
     takes well under a second.
  2. The wide kernels read up to 5 words past their input.  Inside an
     h-table those words belong to the next slot, so their content must not
     matter: the two rare terms of the formula, SQ[t+2r-s] and
     SQ[t+2r-2s], are now masked to t < s and s <= t < 2s (they are zero
     outside those ranges when the input is canonical; the masks make
     every output bit t < r a function of the input bits below r alone).
     irred keeps zeroing its pads; the masks cost it nothing measurable
     (only threads below 2s run those terms).  Every residue buffer gets
     TRSQ_PAD = 8 more words (TsGPU::dalloc); a table needs them only at
     its end.
  3. Selftest: every path against the host squaring for 239 (r, s), with
     r in {129, 257, 263, 383, 1279, 4097, 4159, 4229, 4423, 9689} and s at
     the bounds of the kernels' masks (s and 2s next to word and K-word
     thread boundaries), three inputs each, once with zero and once with
     garbage after the input: 7170 comparisons.  Mutation check: with
     term 3 unmasked, the garbage case fails at once (r = 129, s = 1).  The
     CPU-vs-GPU step-by-step suite now uses k2, fused, k4, k8 in turn.
     Every other suite runs with k2 (variant 0); variant 1 is still the
     legacy path ("alt-sq" config).
  4. Renamed: the GPU build is tsfactor_gpu (tsfactor_gpu.cu); `make emul`
     builds build_emul/tsfactor_gpu (emul-tsfactor remains as an alias).
     PL.prog(), the selftest banner and the tuning fingerprint say
     tsfactor_gpu.  TS_ROUND 12 / "round 12": a round-11 checkpoint is
     resumed with its own m and tunes again.
  5. "s uD" result lines.  ScanOut::cleared = vf - 1 (the verified
     frontier) at both give-up points; the result line is "s u<cleared>":
     under --maxd it is >= maxd (= maxd when the exact-maxd block size
     applies), under -z the end of the last interval whose gcd came back.
     check-ntl.c reads it with Gord's strncmp change (and %11s, so a long
     token cannot overrun str[12]); verify_gf2_trinomial.py skips "s uD".
  6. Survivor lists say what is known per line (parse_sline):
         s           a survivor (no factor of degree <= --skip)
         s uD        no factor of degree <= D;  "s u D" (remnants.txt) too
         s u         no degree: as a plain s
         s d p<hex>, s primitive, s irreducible, s rA-B   resolved: skipped
     so a results file or a remnants file can be the next run's list.  An s
     starts at max(--skip, D) + 1 (SParams::skip per survivor; the
     exact-maxd block size and the checkpoint header use it).  Anything
     else is an error with the line number; a line "s uD" with D at or
     past the scan's bound (r/3 or r/2) is refused as suspect (it would
     report "primitive" without scanning).  --skip stays required.
  7. The results file: a result or a "u" line without a degree finishes s
     (as before).  A "uD" line finishes s for a run with --maxd <= D, and
     for any -z run; otherwise the run continues s from D+1 ("N continue
     past the degree they reached").  So a --maxd stage and the
     open-ended stage can share one --out.
  8. Checkpoints made with less known are still valid: a checkpoint (or
     fine-DDF checkpoint) is used if its skip is <= the skip known now
     (before: equal).  One that assumed more is ignored with a note.
  9. mersenne_trinomial.py: the CPU stage runs tsfactor_cpu by default
     (--cpu-program / config cpu_program: factor_ec for the old one), one
     --out prefix per instance slot (cpustage0, cpustage1, ...), --maxd
     = k + m*q as before, --no-ckpt (a survivor takes a minute; an
     interrupted one is redone by whichever slot gets it, and no 300 MB
     orphan checkpoints pile up).  Remnants are written as "s uD"; every
     reader accepts "s u D" and "s uD", from remnants files and from
     results files (tsfactor's own cpustageN.results.txt), and where two
     degrees differ the larger counts (before: an error).  The GPU stage
     runs tsfactor_gpu (--gpu-program).  factor_ec's "s primitive" under
     -maxd is still taken as a remnant at maxd (factor.cpp's quirk).
     "s rA-B" lines go to results.txt (they were dropped).
 10. factor_ec 3.02: -h, --help, -? print the usage (exit 0); factor_ec.patch
     regenerated.

PER-DEGREE GAIN TO EXPECT (from Gord's numbers; not measured yet)
  At the best m, a degree costs m*t_sq + t_mul/m ~ 2*sqrt(t_sq*t_mul).
  t_sq 0.200 -> ~0.12 ms with t_mul 228 ms: m 34 -> ~44, 12.95 -> ~10.5 ms
  per degree, about 20%.  The step-5 survivor (8874 degrees, four gcds of
  ~18.5 s): 192.8 s -> ~170 s.  Deep survivors gain the full 20-25%.
  Memory grows with m: h-tables 2*m*17 MB on the GPU (1.5 GB at 44),
  snapshots and checkpoints m*17 MB (750 MB).

VALIDATION (sandbox)
  - selftest all PASS: tsfactor_cpu, and tsfactor_gpu emulated (7170
    squaring comparisons; CPU == GPU step by step with all four kernels).
  - ts_regress.sh all PASS on both builds (the emulated GPU build picking
    its kernel at r = 3217/4423/9689); ts_ckpt10.sh and the new
    ts_lines.sh all PASS on both.
  - Full size, emulated GPU: `GPU squaring kernel: k8 19.171 ms (fused
    44.074, k2 24.253, k4 25.436)` (the emulation's ranking says nothing
    about a GPU); s = 588, --skip 55 --maxd 75 --m 10: "588 u75" from both
    builds.
  - mersenne_trinomial.py at r = 4423 (k = 5, m 6, q 5, 2 instances): CPU
    stage with tsfactor_cpu and with factor_ec give identical results.txt
    and remnants.txt; CPU stage + GPU stage (emulated tsfactor_gpu) = one
    full scan.
  - check-ntl and verify_gf2_trinomial.py on a results file with "s uD"
    lines: accepted.

NOT DONE (proposed for next round, see docs/harness_design.md §2.9)
  - Stream mode (read the list as it arrives).
  - Small checkpoints: x^(2^d) alone (17 MB), the h-table rebuilt from it
    with ~m^2/2 products; Gord's plan: a converter from a full checkpoint
    plus resume from the small file, as a "small and slow" checkpoint type.

## Round 13 (lists, ranges, workers, stream mode; versions 1.0)

Written in the error-checking conversation (its round 9), from Gord's
TESTPLAN_R8 logs (`logs/TESTPLAN_R8/`) and his proposals for the rest of
docs/harness_design.md §2.9.

WHAT GORD'S RUNS OF ROUND 12 SHOWED  (RTX 2070 SUPER, 6-core Zen 2)
  - nvcc builds; both selftests, ts_regress, ts_ckpt10 and ts_lines all
    PASS on both builds.
  - --bench at s = 588: k2 0.097 ms, k4 0.097, k8 0.124, fused 0.211,
    legacy 0.362.  The start-up timing at s = r/4 (more threads run the
    two rare terms): k2/k4 0.128 ms, fused 0.229-0.231.  So a squaring
    costs ~0.10 ms for small s and ~0.13 ms for s near r/4, against
    0.21-0.23 ms before.
  - The step-5 survivor (s=12337659, skip 262): tuning m = 42 (t_sq
    0.122 ms, t_mul 228.4 ms), 0.010 s per degree (round 11: 0.013),
    175.8 s in all (round 11: 192.8 s; predicted ~170 s), four gcds of
    ~18 s, 9744 degrees, the factor of degree 5816 as before.
  - "s uD" by hand: tsfactor_cpu --maxd 279 wrote "588 u279";
    tsfactor_gpu took the results file as its list, began at 280 and found
    588's factor (degree 486) in 29.9 s.  check-ntl and
    verify_gf2_trinomial.py accept the file (check-ntl's sign-compare
    warning at line 34 is in Brent's code, not in the round-12 change).
  - mersenne_trinomial.py with tsfactor_cpu (CPU stage) and, after Gord
    renamed --tsfactor to --gpu, the GPU stage on its remnants: the same
    factors as the oracle.
  - Gord sees an occasional "u283" under --maxd 279.  That is the
    exact-maxd block size declining: with a tuned m of 22-25 (under the
    load of six processes the measured t_mul/t_sq ratio grows), no block
    size in [3m/4, m] divides 224 = 279 - 55, and the cheapest choice is
    12 blocks of 19, ending at 283.  The line says 283 because degrees
    280-283 were scanned too.

CHANGES (Gord's proposals, as he put them unless noted)
  1. Lists.  `tsfactor_?pu r LIST [LIST...]`: several lists, each a file or
     `-` (standard input); an s gets the largest degree any of its lines
     gives it; resolved lines (results) are skipped wherever they appear.
     `-u D` (Gord's name; --skip D is kept as the old spelling) is the
     degree of lines without one ("s", "s u"); without -u such lines are
     an error, so a list of "s uD" lines needs no option.  A line's own
     "uD" is never overridden by -u (round 12 took the maximum).  The old
     remnants form "s u D" is refused with a hint (Gord converted every
     such file).  So
         tsfactor_gpu 136279841 out55.survivors.txt cpustage.results.txt -u 55
     resumes the GPU stage from wherever each s stands.
  2. --range A-B (repeatable), with mersenne_trinomial.py's syntax: [A, B),
     N, 1.2M = [1200000, 1300000), k and M suffixes.
  3. --intervals N: give up each s ("s uD") after N intervals of this run.
     --intervals 1 = one gcd per survivor without a fixed --maxd; on the
     sandbox CPU the schedule ends that interval at 217-235 (from 56; its
     G is measured per process).  A "uD" line in the results file
     finishes s for a later run without --maxd that uses -z or --intervals
     (so a rerun of the same command has nothing to do), and for a run
     with --maxd <= D; any other run continues s from D+1.
  4. Stream mode, --stdin-timeout N (Gord's design): without it input ends
     at EOF as before.  With it, standard input is read as lines arrive:
     a pipe is polled, a regular file (`- < file`) is followed as it grows
     (like tail -F); the run stops after N seconds without a new line (0 =
     never; a pipe also ends when its writer closes it).  What is there at
     the start is handled as a list (checkpointed s first); later lines are
     queued in arrival order.  StdinStream in ts_core.h (poll/read on fd 0,
     no stdio).
  5. --workers N (tsfactor_cpu): N survivors at once.  The parent reads the
     lists, tunes once, then forks N workers (after the tuning, before the
     gcd pool exists: no threads are alive at the fork; --threads must stay
     1) and hands them survivors one at a time through a SOCK_SEQPACKET
     socket pair (one message = one survivor, taken by whichever worker is
     free), so the checkpointed s still go first and stream mode works the
     same.  Each worker is the ordinary program with its own gcd pool and
     checks; all append whole lines to the one results file (O_APPEND,
     fflush + fsync per line).  The parent holds the prefix lock (workers
     never delete it), forwards SIGTERM, stops everything if a worker exits
     with status 3, and prints the totals from shared counters ("done (3
     workers): ..."); each worker prints its own error-checking summary,
     prefixed "worker k:".  Memory ~1.2 GB per worker at r = 136279841.
     Why processes and not threads: the per-survivor state is the same
     either way, and the driver's process-wide state (gcd pool, schedule
     costs, error-checking counters, fault injection) would all have had
     to become per-survivor.
  6. A checkpoint of an s already in the results file (left by a crash
     between the result and the cleanup, or copied in) is now ignored and
     kept, with a note between blank lines, repeated at the end (round 10
     deleted it).
  7. Versions: tsfactor_cpu and tsfactor_gpu 1.0 (TSFACTOR_CPU_VERSION /
     TSFACTOR_GPU_VERSION, strings, separate); --version prints e.g.
     "tsfactor_cpu 1.0 (round 13, CPU build)"; -h, --help, -? print the
     usage on stdout with status 0.  irred_cpu/irred_gpu 1.0 (irred
     handoff §4d), factor_ec 3.03, coarse_sieve 1.0: --version everywhere.
  8. --gpu-gcd is the default of tsfactor_gpu (--no-gpu-gcd turns it off):
     R5 measured 19.1 s against 21.7 s for the threaded CPU gcd, and Gord
     runs it in production.  +610 MB of GPU memory.  An explicit
     --gcd-ntl or --ecg-xgcd turns the default off (ts_regress found the
     contradiction error on those rows); an explicit --gpu-gcd with either
     is still refused.
  9. mersenne_trinomial.py 1.0: --cpu (the default) and --gpu are one
     exclusive choice; the CPU stage is tsfactor_cpu only (factor_ec and
     cpu_program are gone); results.txt and remnants.txt are no longer
     written (cpustage<N>.results.txt is the record; old files are still
     read); the GPU stage sends "s uD" lines and needs no -u, in one run
     instead of one per degree; --version.
 10. ts_lines.sh covers all of it: two lists, a line's own degree against
     -u, refusals, --range, --intervals 1 and its rerun, stream mode (a
     pipe with a pause, an idle writer and the timeout, a growing file),
     --workers 3 (and with stream mode); the GPU build refuses --workers.
     ts_ckpt10.sh gains case 1b: a checkpoint of an s already finished is
     ignored, kept, and noted twice.
 11. The prefix lock file is also removed at an error exit (atexit), so a
     refused list no longer leaves PREFIX.lock behind.  A leftover file was
     harmless, since the flock, not the file, is the lock.

VALIDATION (sandbox: tsfactor_cpu, and tsfactor_gpu as the emulation
build; logs in logs/round13/)
  - --selftest, ts_regress, ts_ckpt10 (both directions, CPU <-> GPU) and
    ts_lines: all PASS on both builds.
  - --workers at full size (r = 136279841, survivors 266, 588 and 635,
    -u 55 --intervals 1 --workers 3): SIGINT during the run wrote the
    checkpoints of 266 and 635 (588 had finished); the rerun said "2
    survivor(s) of the lists have checkpoints and go first", finished both
    from their checkpoints (588 u217, 266 u217, 635 u235) and deleted
    them.
  - mersenne_trinomial.py 1.0 at r = 4423 (m 6, q 5, 2 instances): the CPU
    stage wrote 104 factors and 17 "s u35" lines into cpustage0/1; the GPU
    stage finished the 17 (14 factors, 3 primitive) in one run; together
    identical to one tsfactor_cpu pass over the 121 survivors.  Reruns of
    either stage have nothing to do.
  - --version and --help: tsfactor_cpu, tsfactor_gpu, irred_cpu,
    irred_gpu (emulation), factor_ec, coarse_sieve (emulation).

NOT DONE (next round)
  - Small checkpoints (.ckps, Gord's name): header + A, 17 MB, written
    alongside the .ckpt; design and costs in docs/harness_design.md §2.9
    item 4.
  - With them, starting at a high degree k by rebuilding the table from
    x^(2^k) (k squarings under a Gerbicz chain, then m(m-1)/2 products by
    that residue) instead of init_h_at's m*k squarings: about 5 minutes
    instead of 85 on the GPU at k = 10^6, worth it above ~m^3/2 degrees.

## Round 14 (small checkpoints; tables rebuilt from x^(2^k); no speculation; 1.1)

Written in the error-checking conversation (its round 10), from Gord's
TESTPLAN_R9 logs and NOTES (`logs/TESTPLAN_R9/`) and his message of
2026-11-30.  Versions: tsfactor_cpu / tsfactor_gpu 1.1 (TS_ROUND 14),
factor_ec 3.04, coarse_sieve 1.0.1; irred unchanged (1.0).

WHAT GORD'S RUNS OF ROUND 13 SHOWED  (RTX 2070 SUPER, 6-core Zen 2)
  - nvcc builds with one warning (ts_core.h:4796, `rc` set but not used:
    fixed).  Both selftests, ts_regress, ts_ckpt10 and ts_lines PASS on
    both builds.  `--version` everywhere; irred 1.0's selftests pass
    (irred/logs/TESTPLAN_R6).
  - Step 3, the GPU stage on 266, 588 and 635 from their "s u225" lines:
        --pend-max 4 (the default)  105.1 / 241.3 / 180.4 s, 8778 / 18522 /
                                    9492 degrees
        --pend-max 2                 45.0 /  58.6 /  64.4 s
        --pend-max 1                 29.0 /  31.4 /  29.7 s, 756 / 882 /
                                    882 degrees
    With the gcd on the GPU (the default since round 13) the speculative
    scan and the gcd compete for the card: the first gcd took 95-220 s
    instead of 19-21 s, and the scan ran up to three intervals past the
    hit before the verdict was looked at.  Gord: make 1 the default, or
    remove the option.  Round 14 removes speculation (CHANGES 4).
  - Step 4, `--workers` on the 62 survivors below 2000 (-u 55 --maxd 279):
    6 workers 1095 s, 4 workers 1329 s (1.21x for 50% more processes:
    memory bandwidth).  Interrupt and resume: no s twice.  But two runs
    wrote different lines for the same s ("266 u279" in one, "266 u293"
    in the other): the exact-maxd block size applied only when the
    schedule planned 56..279 as one interval, and with G measured under
    load it sometimes planned two (two gcds; m = 17 blocks end at 293).
    That is also the likelier cause of the "u283" lines of round 12 (m =
    19: 283), rather than the explanation in Round 13 above (no exact
    block size for m = 23-25), which only applies at those m.  Fixed by
    CHANGES 6.
  - Step 5, stream mode: the GPU stage, reading 4 CPU workers' results
    file as it grew, kept up easily (s = 2331, a factor of degree 16837,
    included).  Gord: in practice the GPU will need input from other
    machines, or will take degree-55 survivors itself.
  - Step 6: a checkpoint of an s already finished is ignored, with the
    note; Gord: name the file in it (CHANGES 7).
  - Step 7: mersenne_trinomial.py --cpu/--gpu as expected; Gord has since
    moved it to deprecated/.
  - Also from Gord: a results file with a factor line longer than 512
    bytes is refused as a list ("... is not a survivor line"): the list
    and results readers read 512 bytes at a time (CHANGES 5).

CHANGES
  1. Small checkpoints, PREFIX_r<r>_s<s>.ckps (+ .1, .2), Gord's design.
     The header of a .ckpt (CkptHdr, magic TS_CKPS_MAGIC, version 1) and
     the accumulator A when the state is inside an interval; no h-table.
     17 MB at r = 136279841 (a .ckpt at m = 42 is ~700 MB).
     - Written with every .ckpt once the state's degree (k_iv + blk*m) is
       at least --ckps-threshold D (default 100000; 0 = always), from the
       same verified state; rotated like the .ckpt; deleted with it when s
       is finished.  Writing one costs a 17 MB write: A is already on the
       host for the .ckpt.
     - Resume order: the .ckpt if one is valid for this run, else the
       .ckps, else the degree the lists give (load_resume, also used by
       the error-check restart).  The checkpoint discovery, the "kept for
       later" and "already finished" notes and list_ckpt_s know .ckps.
     - Resuming from one (scan_one_s_once, `small_resume`): the part of
       the interval scanned before it, [k_iv, k_cur-1], gets its gcd at
       once (A from the file); a hit there is localized as any hit is (the
       table at k_iv is built when needed, item 2).  Then the scan goes on
       from k_cur as a fresh interval, with a table built at k_cur -- with
       THIS run's m: a .ckps moves between machines, builds and tunings.
       One extra gcd per resume; nothing else in the scan changes.
  2. h-tables rebuilt from y = x^(2^k).  A table at degree k used to cost
     m*k squarings (init_h_at: the table at degree 0, then k Frobenius
     steps of every slot).  From y it costs k squarings of one residue
     and m(m-1)/2 products by y (and as many squarings):
         E_t(z) = (z + y) * E_(t-1)(z)^(2),   E_1(z) = z + y,
     E^(2) being E with every coefficient squared; slot j of the table is
     the coefficient e_(j+1) of E_m.
     - TsDev gains five scratch residues ("registers", RB_Y, RB_V, RB_V2,
       RB_D, RB_W; allocated on first use, freed after) with rb_set_x,
       rb_copy, rb_xor, rb_square, rb_zero4, rb_to_host, rb_flip, and
       table_from_reg(i) and ec_verify_table_reg(i).  TsGPU keeps y's
       forward transform in dFB, so a product by y is one forward and one
       inverse transform.  TsCPU uses gf2x.
     - rb_compute_y: y by k squarings under a Gerbicz chain, irred's check
       on one residue: blocks of L squarings (L ~ sqrt(k)/4, 16..512),
       windows of L blocks, F^L(D) == D + V + Y per window.  The verified
       start V is kept twice (V, V2); a failed window is redone from V, or
       from x if the two copies disagree.
     - rebuild_h_checked: y, the table from it, then mechanism 2 against
       the VERIFIED y in RB_V (a buffer the build does not read):
       (1 + y)(1 + S) == (1 + y)^(2^m).  The identity holds for any table
       built from any y, so it is the chain that vouches for y, and this
       check for the table and its products.  A failure starts over from x.
     - init_table_at chooses: use_rebuild prices both with the tuning
       record's t_sq and t_mul; the rebuild wins from k ~ (m-1) t_mul /
       (2 t_sq): ~38,000 degrees on the 2070 SUPER, ~2,500 on a CPU.
       --rebuild-from D decides instead (tests).  Used at the start of a
       survivor (deep "s uD" lines), in localize when no snapshot of the
       interval start is at hand, and after a .ckps resume.
     - The "Exponentiation took" line then gives the residue: "(h-table
       rebuilt from x^(2^k), residue 97b488763a1f6c36)", the low 64 bits of
       x^(2^k) mod T -- the number irred prints at iteration k.
     - Cost at r = 136279841, GPU (t_sq 0.122 ms, m = 42, a product by y
       ~0.155 s estimated from the transform times): ~2.2 minutes of
       products plus 0.122 ms per degree --
       ~2.5 min at k = 10^5 (Frobenius: 8.5 min), ~4 min at 10^6 (85 min),
       ~1.6 h at r/3 (64 h).  CPU (t_sq ~3.2 ms, m = 17-20): measured 220 s
       at k = 30000, m' = 15 (Frobenius: ~1400 s).
  3. A checkpoint file given as a list.  So handing a survivor over is
     "tsfactor_gpu 136279841 alice_r136279841_s12345.ckps --out bob".
     - peek_ckpt, while the lists are read: recognised by its magic, its
       header checked (CRC, r, s), its s added to the work, known clear to
       k_iv - 1.  --range applies to it and --no-ckpt refuses it, both
       before anything is copied.
     - import_ckpt, once the results file is read: copied to this --out's
       name for its s and read back in full (CRC).  Not copied when s is
       already finished (a note), nor when this --out already has a
       checkpoint of s by that name as far or further ("not copied: ...
       as far or further"): so rerunning the same command after an
       interruption resumes bob's own checkpoint.  One that is behind the
       file, or unreadable, is not overwritten: the run stops and says so.
  4. No speculation.  The scan waits for each interval's gcd before the
     next interval.  Gone: the pending queue, the polling between blocks,
     the checkpoint candidate (the state between blocks is now always
     checkpointable), the drains, selftest suite 11b ("faults under
     speculation").  --pend-max is accepted and ignored, with a note.
     The pool keeps one thread (--gcd-threads 1; 2 with --ecg-dup, which
     runs its two copies side by side), and the cores go to the threads
     inside the gcd: tsfactor_gpu's automatic --gcd-mt is now (cores - 1),
     at most 4 (it was 3 with three pool threads on Gord's machine);
     tsfactor_cpu keeps 1.  The banner says "gcd-mt=N".  While a gcd runs,
     a SIGINT is acknowledged ("the gcd in progress finishes first");
     a second SIGINT exits at once (status 130; the last checkpoint
     stands).  Only SIGINT counts twice, so the SIGTERM a --workers parent
     sends its workers after a Ctrl-C does not cut them short.
  5. Lines of any length.  The list and results readers use getline
     (LineReader).  Stream mode already kept whole lines; it now also
     splits its buffer in linear time (round 13 erased each line from the
     front of the buffer, a cost proportional to the buffer per line; now
     one erase per read, and the search resumes where it stopped).
  6. The exact-maxd block size applies whatever the number of intervals:
     every interval starts on the m' grid from k0, so the last one ends at
     --maxd.  Its cost model prices the table build by the method
     init_table_at will use, and the note says where the blocks end
     ("14 blocks end at 279 = --maxd", or "7 blocks end at 30104" when no
     m' divides the range).
  7. The notes about checkpoints name the files (Gord's R9 step 6):
     "*** NOTE: 1 checkpoint(s) for s already finished in k.results.txt
     are ignored (not deleted): k_r136279841_s588.ckpt ***".
  8. A result line is written with one write() and fsync'ed, and checked,
     before the s's checkpoints are deleted (append_result).  A failure
     (disk full) stops the run with status 1 and keeps the checkpoints;
     a --workers parent stops too.  The single write keeps workers'
     lines whole when a factor line is long.
  9. SParams::tune was not initialised for a default-constructed SParams
     (the selftest's): garbage timings.  Harmless until round 14's cost
     model read it -- the selftest's fault sweep then never reached the
     init site.  Now `TsTune tune{}`.
 10. Messages: the memory report says how many table copies are kept (up
     to 3); "interrupted: ... exiting" no longer mentions abandoned gcds.
     Usage: --ckps-threshold, --rebuild-from, the checkpoint-as-list
     rule, the fault sites rby and rbt.  factor_ec 3.04: `--version`
     prints its one line only.  coarse_sieve 1.0.1: `--version`/`--help`
     before the WSL2 note.
 11. A checkpoint write that fails (.ckpt, .ckps or the fine-DDF file) is
     reported without -v too, with the reason: "[checkpoint FAILED (No
     space left on device): s=... ]".  Before, only -v showed it, so a full
     disk could stop the checkpoints silently.  The run goes on (the
     previous generation is kept as .1), as before.

VALIDATION (sandbox: tsfactor_cpu, and tsfactor_gpu as the emulation
build; logs in logs/round14/)
  - --selftest: all PASS on both builds.  New suites: the rebuilt table
    equals init_h_at's word for word (120 cases: r = 4423, four s, m 2-13,
    k 0-2600), 12 faults in y or in the table all caught with the right
    table; and a small-checkpoint resume at another m (40 runs: the .ckpt
    deleted, half with every table rebuilt, some through fine DDF; 4 with
    the factor inside the part scanned before the checkpoint).
  - ts_regress (new row "rebuild": every table rebuilt; new fault sites
    rby and rbt), ts_ckpt10, ts_lines (a 3 MB result line as a list, in
    stream mode and in the results file) and the new ts_ckps.sh (small
    checkpoint next to the big one, resumed alone at another m; every
    table rebuilt; a deep "s uD" start; a .ckps handed from one --out to
    another as a list, the receiver interrupted and the same command run
    again (his own checkpoint resumed, nothing copied), and once more
    after the end (nothing copied, nothing left); refused over an older
    checkpoint; the threshold; faults in the rebuild; the other build
    resuming it): all PASS on both builds, in both directions.
  - A disk that refuses the big checkpoint (logs/round14/
    ckpt_write_fail_cpu.log: ulimit -f 4 at r = 9689, s = 84, no -v):
    "[checkpoint FAILED (File too large): s=84 ... f_r9689_s84.ckpt]",
    while the 1.6 KB .ckps was written; the rerun resumed from it
    ("resumes from f_r9689_s84.ckps at degree 906") and wrote the
    reference result, "84 u2501".
  - Full size, CPU build (logs/round14/fullsize_rebuild_cpu.log):
    s = 12338357 from "12338357 u29999": the table rebuilt at degree
    30000 in 220 s (m' = 15; by Frobenius steps ~1400 s), residue
    97b488763a1f6c36 -- irred's at iteration 30000 (irred
    logs/TESTPLAN_R5/Step_3.log) -- then 30000..30104 scanned and its
    gcd: "12338357 u30104".
  - Full size, a small checkpoint resumed alone, CPU build
    (logs/round14/fullsize_ckps_cpu.log): the same s and start, --maxd
    30600 --ckpt-mins 0.5 --ckps-threshold 0 (m = 19, block size 14; the
    table rebuilt at 30000 in 190 s, irred's residue again).  SIGINT after
    the first small checkpoint; the interrupt wrote the second, at degree
    30308.  With the .ckpt files deleted, the rerun with --m 16 printed
    "Resumed s=12338357 from its small checkpoint at degree 30308
    (interval begun at 30000)", ran the gcd of 30000..30307 (45 s),
    rebuilt the table at 30308 (235 s), scanned 30308..30611 and ran its
    gcd: "12338357 u30611", .ckps files deleted, 362 s in all.
    Rebuild times fit k squarings (3.24 ms each) plus m'(m'-1)/2 products
    (~1.1 s each): 190 s at m' = 14, 220 s at 15, 235 s at 16.
  - Its u-line: the uninterrupted run would have said u30601 (blocks of
    14 from 30000); the resumed one ends on its own grid, blocks of 16 from
    30308.  Both lines are true.  A resume at the same m and block size
    ends where the uninterrupted run would.
  - Interrupts at full size: a SIGINT during the gcd of s = 588 printed the
    note, waited for the verdict, wrote "588 u279" and exited (status 0);
    two SIGINTs during a scan exited at once (status 130).
  - A results file that cannot grow (ulimit -f): "ERROR: cannot write the
    result of s=84 ... (File too large); stopping.  Its checkpoints are
    kept.", status 1.

NOT VERIFIED
  - Not through nvcc; table_from_reg's GPU code (the cached transform),
    the rebuild's speed on a card, and a .ckps at full size on a GPU are
    TESTPLAN_R10's.

NOT DONE / IDEAS
  - The GPU idles while each gcd runs (~20 s of a ~30 s shallow survivor):
    two tsfactor_gpu processes on disjoint ranges can share one card (each
    ~2.6 GB), each scanning while the other waits.  TESTPLAN_R10 step 6
    measures it; if it pays, a GPU --workers could follow.
  - --pend-max is still accepted (and ignored, with a note) so that old
    command lines run; it can go in a later release.

## Round 15 (GPU workers; a memory check; the watchdog; --gpu-gcd off)

Written in the error-checking conversation (its round 11), from Gord's
TESTPLAN_R10 logs (`logs/TESTPLAN_R10/`) and his round-15 message.

WHAT GORD'S RUNS OF ROUND 14 SHOWED  (RTX 2070 SUPER, 6-core Zen 2, WSL2)
  - nvcc builds; both selftests, ts_regress, ts_ckpt10, ts_lines and
    ts_ckps all PASS on both builds.
  - Step 3, the GPU stage without speculation: 26.5-27.0 s per survivor
    (predicted 29-31): gcd ~17 s (--gcd-mt 4), scan 7-8 s, the table 1.4 s.
  - Step 4: the table at k = 30000 rebuilt in 136.1 s against 146.9 s by
    Frobenius (predicted ~140 / ~155), residue 97b488763a1f6c36 = irred's;
    at k = 10^6 in 244.1 s (predicted ~250), residue 2f0ad6f634e15d82 =
    irred's.
  - Step 5, alice -> bob: import, the gcd of alice's part interval, the
    table rebuilt at bob's m = 36, and "not copied" on a rerun all work.
    Two things to note:
    * A Ctrl-C during the rebuild waited for it to finish (3.5 min):
      change 4.
    * The second bob run copied alice's file again.  The import does that
      only when bob has no .ckps of that name: a code review and a small
      reproduction say "not copied".  bob's .ckps was 408 bytes, which is
      normal: it was written at an interval boundary, so it has no A.
      Perhaps it was deleted because it looked broken.
  - Step 6, the 211 survivors of 0..6000 from degree 55 (-u 55):
        one process, --gpu-gcd                        101.6 min
        one process, --no-gpu-gcd                     102.0 min
        two processes, --gpu-gcd                       73.7 min
        two processes, --no-gpu-gcd                    69.7 min
        two, kernel and FFT pinned, started 3 s apart  66.5 / 67.3 min
    So two processes on one card do the work 1.46-1.53x faster, and the
    GPU gcd gains nothing.  Two side effects:
    * Each process tuned while the other was running, so m came out
      anywhere from 26 to 64 (2079 MB of h-tables at m = 64 against 1300
      at m = 40: Gord's "2000 MB sometimes"), and k8 was picked over k2.
      Larger ranges only made the start-ups overlap less.
    * The first pair run, with other programs holding VRAM, stalled at
      ~7.5 of 8 GB: an oversubscribed card under WSL2 pages instead of
      failing.  Gord asked whether the program could tell it is stuck.
  - Step 7: line 231381 of ALL_RESULTS.txt (a long factor line) works as a
    list; Ctrl-C during a gcd is acknowledged; Ctrl-C twice exits with 130.

CHANGES
  1. tsfactor_gpu --workers N: N survivors at once on one GPU, in one run.
     Processes, as in tsfactor_cpu --workers: the same dispatch through a
     SOCK_SEQPACKET pair, the shared counters, the parent holding the
     prefix lock.  What is new for the GPU:
     - The parent never touches CUDA, which is not fork-safe; since CUDA
       12, cudaSetDevice already creates the context.  So the device is
       chosen in the process that uses it (TsPlatform::select_device).  The
       GPU platform's start() no longer calls cudaSetDevice.
     - One tuning: a child process (the tuner) does what a single process
       does at start: times the squaring kernels, sweeps the FFT (or
       adopts a checkpoint's record), measures t_sq and t_mul, chooses m.
       It does this once per distinct device in --device (identical GPUs
       share a record), passes {record, kernel, m} back through a pipe and
       exits.  So a run prints one "GPU squaring kernel" line and one
       "tuning:" line.
     - Each worker sets up its own device with the tuner's record and
       kernel (TsPlatform::pin_kernel, no kernel line).  It does so one
       worker at a time, holding the lock of the GPU's turns (2.) even
       with --no-gpu-turns, so that its memory check (3.) sees the memory
       the workers before it took.  Each prints "worker k: GPU memory ...".
     - --gcd-mt automatic with N workers: ceil((cores - 1) / N), at most 4
       (still 4 on Gord's 12 hardware threads with 2 or 3 workers).
     - A worker that cannot set up its GPU exits with status 4; the others
       go on, and if none can, the run stops (status 1).
     - TsDev objects are created before the fork but initialised only in
       the process that uses them (dev_up); the parent never calls fini.
  2. The GPU's turns (GpuTurn, gpu_acquire/gpu_release).
     - The lock: a robust, process-shared pthread mutex in the workers'
       shared memory.  A worker holds it from the start of a survivor
       (run_s) to its end, except while it waits for a gcd (wait_gcd lets
       go and takes it back).  So a scan has the GPU to itself, and one
       worker's gcd runs on the CPU while another scans.
     - Why: Gord's two independent processes overlapped at random.  They
       scanned at half speed each, and then both sat in gcds with the GPU
       idle.
     - A stopping worker (g_stop) stops waiting within 250 ms and carries
       on without the turn, to write its checkpoint.  One that dies
       holding it hands it on (EOWNERDEAD).  Correctness never depends on
       the turns.
     - Waiting counts as progress for the watchdog.  Each worker prints
       "GPU turns: waited N s in all for the GPU" at the end.
     - --no-gpu-turns turns the lock off (for comparison).
  3. A GPU memory check (fit_m), for one process and for every worker.
     - After the device's fixed allocations, cudaMemGetInfo gives the free
       memory.  The need is m x 2 residues (the ping-pong h-tables), plus
       7 residues (rebuild registers, slack), plus a 256 MB margin.
     - If the need exceeds the free memory, m is lowered in steps of 2
       (down to 8) with "note: m=16 instead of 32: the GPU has ... MB
       free ...".  It is refused if m = 8 does not fit, or if --m was
       given and does not fit.
     - The "GPU memory" line ends in "; X of Y MB still free".
     - The emulator's EMUL_FREE_MB hook tests it.
  4. Ctrl-C during a table rebuild stops it at once.
     - g_stop is checked between the blocks of the Gerbicz chain (L <= 512
       squarings) and between the steps of the table build (both devices'
       table_from_reg), with "[interrupt: the table rebuild for s=...
       stops here; ...]".
     - The scan returns INTERRUPTED with nothing written: the checkpoint
       or list line it started from stands.
     - In localize's fallback rebuild it is the same, with no EC event.
       g_rb_interrupted is reset by every init_table_at.
  5. The watchdog.
     - ts_heartbeat() marks progress: every block, every window of the
       rebuild, every gcd verdict, every 250 ms of waiting for the turn,
       and every 1024 steps of the GPU's init_h_at.
     - It is armed while a survivor is worked on (run_s).  It rests in
       CanZass, whose time grows with the gcd's degree, and between
       survivors, since stream mode may wait for input for ever.
     - A thread checks every 5 s.  After --watchdog-mins (default 60; 0 =
       off) without progress it prints "*** no progress for N minutes:
       stopping (exit status 3; the checkpoints on disk stand) ***" and
       calls _exit(3); the stuck thread may be inside the GPU driver.
     - The --workers parent stops everything on status 3, as for a
       persistent fault (its message now names both causes).
     - Test hook: --test-stall-after-blocks N.
  6. A slowness warning (slow_check).
     - Each interval's scan time is set against the tuning's model, m *
       t_sq + t_mul / m per degree, over windows of 2 minutes.
     - More than 4x slower prints a warning, at most once an hour: is
       something else using the device, is its memory oversubscribed, or
       is it throttled?
     - Within the turns a scan has the device to itself, so the ratio is
       ~1; without them, ~2 for two workers.
     - Test hook: --test-slow-window S.
  7. --gpu-gcd off by default again (round 13 had turned it on).  Step 6
     measured no gain, the GPU is the shared resource once there are
     workers, and it costs 610 MB per process.  --gpu-gcd turns it on;
     --no-gpu-gcd is accepted.
  8. TSFACTOR_ARGS removed (options from the environment, for
     mersenne_trinomial.py's configuration).  ts_regress's test of it is
     gone.
  9. --device N[,M...] (or repeated).  Worker k runs on the k-th device,
     cyclically.  A list needs --workers at least as long; a missing
     device is refused (in the tuner, status 4, then "the GPU could not be
     set up and tuned").  Tested only with the emulator's EMUL_NDEV=2:
     there is no multi-GPU machine here, and Gord has none either.
 10. The emulated build's --version says "GPU build, CUDA emulation", so
     ts_lines.sh runs the emulator-only tests (EMUL_NDEV, EMUL_FREE_MB)
     only there.
 11. Versions: tsfactor_cpu / tsfactor_gpu 1.2, TS_ROUND 15.  A round-14
     checkpoint is resumed and tuned again, as after any change of binary.

VALIDATION (sandbox: tsfactor_cpu, and tsfactor_gpu as the emulation
build; logs in logs/round15/)
  - --selftest, ts_regress, ts_ckpt10 (both directions), ts_lines and
    ts_ckps (both directions): all PASS on both builds.
  - ts_lines, new on the GPU build:
    * --workers 3, with and without turns: results = the reference, one
      tuning;
    * --device refusals; EMUL_NDEV=2 --device 0,1 --workers 3;
    * EMUL_FREE_MB=100 refused, by one process and by --workers 2 ("no
      worker could set up its GPU");
    * on both builds, a --workers 2 run interrupted (Ctrl-C to the process
      group) and finished: results = a single run's, no file left.
  - Interrupting GPU workers by hand, six runs (at 0.15-1.0 s, one core):
    each printed "interrupted (2 workers)", wrote the checkpoints of the
    survivors in progress, and the reruns finished them.  The final
    results were identical to one process's, with no file left.
  - The memory fit at full size (logs/round15/memory_fit_fullsize_gpu_emul.log;
    emulated GPU, EMUL_FREE_MB=900, --no-tune): "note: m=16 instead of 32:
    the GPU has 900 MB free (of 900 MB), and the h-tables take 32 MB per
    unit of m", then "588 u70"; with 500 MB free, refused.
  - Ctrl-C during a rebuild (logs/round15/rebuild_interrupt_cpu.log; CPU
    build, r = 3021377, "12345 u599999"): the run stopped 0.007-0.015 s
    after the interrupt, with the note and no checkpoint.  (Before the per-block check it took up to a window, 3 s
    here.)
  - The watchdog (logs/round15/watchdog.log), --watchdog-mins 0.05
    --test-stall-after-blocks:
    * CPU build, one process: status 3 after 5 s;
    * GPU workers: status 3 after 10 s, and the parent stopped the other
      worker: "stopped (2 workers) ... exit status 3 (a PERSISTENT FAULT,
      or no progress ...)".
  - Step 5's copy: a small reproduction (bob interrupted right after the
    rebuild, leaving a 408-byte .ckps and a .ckpt at an interval
    boundary; then the same command again) says "not copied: ... as far or
    further" and resumes bob's .ckpt.

NOT VERIFIED
  - Not through nvcc.
  - GPU workers on a real card: the speed with and without turns, the
    --gcd-mt that suits two gcds at once, and whether cudaMemGetInfo
    under WSL2 reports the free memory truthfully (TESTPLAN_R11 steps
    3, 7).
  - --device with several real GPUs.

NOT DONE / IDEAS
  - --workers 2 as tsfactor_gpu's default, if TESTPLAN_R11 step 3 bears it
    out.
  - Halving the GPU's h-table memory: m + 1 residues and a spare instead
    of the 2m of the ping-pong pair, ~680 MB less per worker at m = 42.
    Needs per-slot pointers in the Horner and EC kernels and in the
    checkpoint transfers; worth it if 8 GB cards should run 3 workers.
  - After its last gcd a worker waits for the turn even when it only needs
    CanZass and the result line (no GPU).  The delay is short.  Taking the
    turn lazily would need a hook in every device call.
  - The schedule's G with workers.  A gcd costs its wall time, but while
    it runs the other worker scans, so in GPU time it costs less.  A
    smaller G (more, shorter intervals) may suit GPU-bound workers.
    Measure before changing.
  - The u-line after a .ckps resume at another m (Round 14, VALIDATION)
    is a different but true degree.  It cannot arise in the CPU stage,
    where no .ckps is written below 100000 and a .ckpt resume keeps its
    block size.

## Round 16 (half the GPU memory per worker; --workers auto; the workers' memory budget)

From Gord's TESTPLAN_R11 logs (`logs/TESTPLAN_R11/`) and his round-16
message.

WHAT GORD'S RUNS OF ROUND 15 SHOWED  (RTX 2070 SUPER 8 GB, 12 threads, WSL2)
  - Step 1-2: nvcc builds, versions 1.2; every suite PASS on both builds.
  - Step 3, the 211 survivors of 0..6000 from degree 55 (one process took
    101.6-102.0 min in R10 step 6):
        --workers 2, --gcd-mt 4 (auto)                60.9 min
        --workers 2, --gcd-mt 3 / 2                   67.6 / 69.7 min
        --workers 2 --no-gpu-turns                    63.6 min
        --workers 3, --gcd-mt 4 (auto)                47.3 min
        --workers 3, --gcd-mt 3 / 2                   49.4 / 52.2 min
        --workers 4, --gcd-mt 2                       hung (Ctrl-C at 5.7 min)
    So 3 workers do the work 2.15x as fast as one process, 2 workers
    1.67x; the turns help (60.9 against 63.6); --gcd-mt 4 is right.  Each
    worker waited 0-11% of its time for the GPU, so the GPU was not yet
    saturated by 3.  nvidia-smi: ~5.9 GB used with 2 workers, ~7.5 of 8 GB
    with 3.  Windows stays responsive at that unless browsers want VRAM.
  - The memory check: workers 2, 3 almost always printed the "still free"
    figure worker 1 had printed (5247 or 5311 MB) -- each saw only its
    own allocations.  So 4 workers at m = 42 all passed it, and the card
    was oversubscribed: one process at 100% CPU, three at 0%, the GPU
    "busy" with silent fans (WDDM paging), nothing written in 5.7 min.
  - Steps 4-6: Ctrl-C with workers, Ctrl-C during a table rebuild (the
    rebuild at 10^6: 183.3 s, residue 2f0ad6f634e15d82 = irred's), and the
    watchdog (status 3 after 16 s) all as intended.
  - R10's step 5 puzzle: bob's files had been removed between his runs.
  - Production since: tsfactor_cpu --workers 2 on degree-55 survivors,
    tsfactor_gpu --workers 3 on "s u2xx" lines.

CHANGES
  1. The GPU's h-table is a ring of m + 1 residues instead of a ping-pong
     pair of 2 x m (TsGPU::dH, hb, hs).
     - Slot j lives at position (hb + j) % (m + 1); the free position is
       (hb + m) % (m + 1).  A Frobenius step squares slot m-1 into the
       free position, slot m-2 into the place slot m-1 left, ..., slot 0
       into slot 1's, then hb moves on by one.  The same squarings as
       before, in the same kernels.
     - Positions are hs = nw + TRSQ_PAD words apart.  A squaring reads up
       to 5 words past the end of its input (gf2_trin_sqr.cuh: their
       contents do not matter); with the pad between positions those words
       are never the ones the squaring writes.
     - The kernels that read the whole table take (H, hb, np, hs) and
       address slot j at H + ((hb + j) % np) * hs: k_horner_fused,
       k_ec_block_pass, k_ec_digest, and a new k_ec_fold_tab, the fold of
       the table in slot order (the fold of its host copy, as before).
       The hold table and host copies stay plain (m consecutive slots;
       copies go slot by slot), so checkpoints are unchanged.
     - Memory: (m + 1)(nw + 8) words instead of 2m nw: at m = 44, r =
       136279841, 731 MB instead of 1430 MB.  A worker now takes ~1727 MB
       of GPU memory with its CUDA context, against ~2425 MB, and 3 workers
       ~5.2 GB of an 8 GB card.
     - The selftest's output is identical to round 15's, fault statistics
       included (logs/round16/selftest_gpu_emul.log).
  2. The workers' memory budget, decided once in the parent.
     - The tuner measures the free memory after its tuning, with its
       buffers freed again: its context then holds the kernels a worker's
       will (CUDA 12 loads them lazily).  It sends free and total, the
       bytes of one table position (the h-table is m + 1 of them) and the
       fixed bytes (PL.fixed_bytes: FFT, scratch, error checking, the
       --gpu-gcd hook) with the tuning record.
     - Free memory: what the tuner saw plus one CUDA context (its own,
       gone when it exits), capped at the card's size.  A worker takes its
       fixed buffers, m positions and a context of its own, which cannot
       be measured from here.  From R11 step 3's nvidia-smi figures a
       context is ~260-360 MB, so 384 MB is assumed.  Kept free: the
       rebuild registers once (the turns serialise rebuilds; per worker
       with --no-gpu-turns) and 256 MB.
     - --workers N: if N do not fit at the tuned m, m is lowered while its
       cost per degree (m t_sq + t_mul / m, from the tuning) stays within
       5%, with a note.  Otherwise the run is refused before any worker
       starts, naming the number that fits and the m that would let N
       fit.  An explicit --m is never lowered.
     - The workers no longer print "still free" (their own figure
       misleads under WSL2); the parent prints the budget:
         GPU memory: ~7672 of 8192 MB free; 3 workers at ~1727 MB each
         (h-table 731 MB at m=44, other buffers 611 MB, a CUDA context
         ~384 MB) leave ~2491 MB
       Each worker's own check (fit_m) stays: it can only lower m, and on
       native Linux it sees the other workers.
     - Why not a staggered start (Gord's idea): under WSL2 a later figure
       need not include the other processes either.  One measurement
       before any worker exists, and arithmetic, does not depend on it.
  3. --workers auto, the default of tsfactor_gpu on a GPU.
     - 3 workers per GPU if they leave 1 GB of it free (for the desktop
       and other programs), else 2 if they fit, else 1; no more than there
       are survivors (unless in stream mode).  One line says which and
       why: "workers: 3 (automatic; --workers N to choose)", "workers: 2
       (automatic: 3 would leave less than 1 GB of the GPU's memory
       free; ...)", "workers: 1 (automatic: 1 survivor to do)".
     - On Gord's card the rule gives 3 (they leave ~2.5 GB).  Before the
       ring it would have given 2 -- his suggestion of 2 for 8 GB and 3
       from 12 GB, for the same reason.
     - When it settles on 1, the parent sets up the device itself with
       the tuner's record (no second tuning) and runs as one process.
     - --gcd-mt automatic is computed again for the number chosen, and its
       line printed then.
     - tsfactor_cpu and the CUDA emulation keep one process by default
       (PL.auto_workers()); --workers auto in tsfactor_cpu is 1.  The
       emulation's ts_lines tests use --workers auto with EMUL_TOTAL_MB
       (new, the card's size) and EMUL_FREE_MB.
  4. -v with workers: "Current q 102     (s = 16649250)" (Gord's proposal),
     so that the interleaved lines can be told apart.  Other lines as
     before; one process prints "Current q 102" as always.
  5. The fine-DDF hold table (m residues) is freed when the localisation
     ends (TsDev::drop_hold, a scope guard in localize).  It used to stay
     allocated to the end of the run, outside any budget.
  6. Versions: tsfactor_cpu / tsfactor_gpu 1.3, TS_ROUND 16.  Round-15
     checkpoints resume (tuned again, as after any change of binary).

THE SCHEDULE AND THE SURVIVAL LAW (Gord's two questions; analysis only)
  - Interval widths.  Gord's s=16649250 log (round 14, --sched opt, G
    measured at 2000-2160, m = 42): 91 intervals, every width within
    0.93-1.05 of sqrt(2 G k) after the first; q rose by a median of 49 =
    G / m per interval.  That is Young's optimal checkpoint interval: a gcd
    plays the checkpoint, a factor the failure, and the survival law makes
    the hazard at degree k ~1/k.  So q grows linearly in the interval
    count, i.e. like sqrt(k) -- "slightly sub-linear" in Gord's words --
    and the widths stay below the fine-DDF threshold (2 r^(2/3) ~ 529644)
    up to k ~ 70M > r/3.
  - His s=12338357 log (the primitive one) came from a binary before round
    10: its interval starts satisfy the round-6 recurrence k_{j+1} = k_j^2
    / k_{j-1} - G with G = 4285 +- 0.5% throughout, whose widths grow
    geometrically (width/k -> 0.445; 30205312..43658781).
  - Cost: for survivors from k = 262 (S(k) ~ 1/k, the DP's own model), the
    old trajectory costs 2.1% more scanning than the DP at its G (~4880:
    63 s gcds, 13 ms/degree); a DP solved with G off by a factor of 2
    either way costs 1.6-1.7% more; sqrt(2 G k) alone 0.2-0.3%.  The
    expected cost hardly cares; what the old schedule did cost was
    latency: a factor at 7.9M sat in a 3.1M-degree interval, not 173k.
  - With workers the DP still optimises one worker's wall time.  In GPU
    time a gcd is free while another worker scans, which argues for a
    smaller G, but Gord's workers waited for the GPU only 0-11% of the
    time (gcd-bound), where a smaller G means more gcds.  --sched-G N
    allows the experiment (TESTPLAN_R12, step 6).
  - The survival law, from Gord's probdist files (smallest-factor degrees
    of every s, ten Mersenne exponents 3021377..74207281, 170 million
    trinomials): S(k), the fraction with no factor of degree <= k, is
    C / (k + 1/2) within 0.2% from k = 24 to 4096 (and within noise to
    65536), with C = 1.7784 +- 0.0005 (fit over d = 24..4096); 16/9 =
    1.7778.  k S(k) creeps up instead (1.743 at 24, 1.773 at 128).  Then
    p(d) = S(d-1) - S(d) = C / (d^2 - 1/4) exactly, and the hazard p(d) /
    S(d-1) = 1 / (d + 1/2), which is 1 - e^(-1/d) to O(1/d^3): the
    coarse_sieve handoff's mid-range shape and the (16/9)/d^2 asymptote
    are one law.  Below d ~ 24 no smooth formula fits: the hazard per
    degree swings with the arithmetic of GF(2^d) (d = 8: 25% below 1 /
    (d + 1/2), d = 9: 18% above, d = 12: 15% below, d = 16, 18, 20: 6-7%
    below; within ~1% from d ~ 21).  Some
    irreducibles can never divide a trinomial x^r + x^s + 1: e.g. x^4 +
    x^3 + x^2 + x + 1, whose roots b have order 5 while 1 + b is a root
    of x^4 + x^3 + 1, of order 15.  Exact small values: p(2) = 1/3, p(3)
    = 4/21, p(4) = 2/21.

VALIDATION (sandbox: tsfactor_cpu, and tsfactor_gpu as the emulation
build; logs in logs/round16/)
  - --selftest, ts_regress, ts_ckpt10 (both directions), ts_lines and
    ts_ckps (both directions): all PASS on both builds.  The emulated
    GPU selftest prints exactly what round 15's did.
  - ts_lines, new: --workers 4 refused in 1100 MB ("--workers 2 fits");
    --workers auto giving 3 (8000 MB free), 2 (1500 MB: 3 would leave less
    than 1 GB), 1 in-process (500 MB), and 1 for a one-survivor list (no
    "worker 1:" lines); -v with --workers: every "Current q" line tagged,
    without: none; tsfactor_cpu --workers auto: one process.
  - The budget at full size (logs/round16/workers_budget_fullsize_gpu_emul.log;
    emulated, EMUL_TOTAL_MB=8192 EMUL_FREE_MB=7288 to match Gord's card):
    per worker ~1727 MB at m = 44; 5 refused ("--workers 4 fits"); 4
    refused with 6000 MB free ("--workers 3 fits"); auto with 5500 MB
    free: 2 workers ("3 would leave less than 1 GB"), interrupted cleanly.
  - Round 16 resumes round 15's checkpoints (Gord's production binaries,
    origin/main 293a7fd; logs/round16/resume_round15_checkpoints.log): a
    .ckpt, and a .ckps alone, on both builds; tuned again, results equal
    to an uninterrupted run's.

  - nvcc 13.5 (from pip; no GPU here) for sm_75: tsfactor_gpu.cu compiles
    and links warning-free with -Wall -Wextra, and its --version runs.
    No kernel spills; the four table kernels use 20-52 registers (round
    15's three: 46-58).  The kernels step the slot position along with j
    instead of dividing (k_ec_fold_tab: one division per thread).

NOT VERIFIED
  - Not on a real GPU: the ring's speed (it should not change: the same
    squarings; the table kernels run once per block), and the 384 MB
    context estimate (TESTPLAN_R12 steps 3-4).

NOT DONE / IDEAS
  - 4 workers fit on 8 GB now (~400 MB left).  Whether they are faster
    than 3 is TESTPLAN_R12's optional step 4b.
  - The schedule's G with workers (above).
  - After its last gcd a worker waits for the turn even when it only needs
    CanZass and the result line (from round 15).

## Round 17 (Ctrl-C under a pipe; 4 workers when they fit; the survival constant; 1.4)

From Gord's TESTPLAN_R12 logs and NOTES (`logs/TESTPLAN_R12/`, with
tee.log and restart_16649250.log) and his message of 2026-12-06.
Versions: tsfactor_cpu / tsfactor_gpu 1.4 (TS_ROUND 17).

WHAT GORD'S RUNS OF ROUND 16 SHOWED  (RTX 2070 SUPER 8 GB, 12 threads, WSL2)
  - Steps 1-2: nvcc builds (no warning), versions 1.3; every suite PASS on
    both builds.
  - Step 3, the ring against round 15 (one survivor, m = 42): 51.8 s
    against 52.0 s, squares/products 11.4 against 11.5 s, results equal;
    "h-table 699 MB" against "h-tables 1365 MB".  Same speed, half the
    memory.
  - Step 4, the 211 survivors of 0..6000 from degree 55 (one process:
    101.6-102.0 min in R10):
        auto (3 workers, m = 42)      47.9 min  (2.13x one process)
        --workers 4 (m = 44)          43.3 min  (2.35x; 9.5% less time)
        --workers 5                   refused at once, "--workers 4 fits"
        one survivor                  "workers: 1 (automatic: 1 survivor)"
    Each of 4 workers still waited for the GPU only 6-14% of the time.
  - The budget against nvidia-smi (8192 MiB card; "leave" is the budget's
    prediction, one process its own "still free"):
        run              used    free   predicted   free - predicted
        1 process (42)   2886    5306   5979        -673 (WSL2 hides the desktop)
        2 workers (42)   4205    3987   4117        -130
        3 workers (42)   5533    2659   2423        +236
        4 workers (44)   7016    1176    599        +577
    Readings by eye at some moment of each run; the desktop's share moves
    by hundreds of MB.  The 384 MB context estimate errs on the safe side
    for 3-4 workers; nothing to change.
  - Step 5: every "Current q" line of workers tagged "(s = ...)".
  - Step 6, --sched-G 700 with 3 workers: 49.5 min, 3.2% slower than the
    measured G (more gcds: 91-93 per worker against 80-81).  The schedule
    keeps G as measured, workers or not.
  - restart_16649250.log: s = 16649250 has a factor of degree 9646574
    (Gord).  His last .ckpt resumed it in 817 s; the .ckps alone (degree
    9644134) in 3299 s, 1224 s of it the table rebuild; "16649250
    u9509607" in 3021 s, 1212 s rebuilding.  0.127 ms per squaring, about
    2.1 minutes per million degrees on his card.
  - tee.log: "tsfactor_gpu ... 2>&1 | tee -a dbig.log" and one Ctrl-C ended
    the program at once: one .ckpt for one worker, no .ckps (with
    --ckps-threshold 0), dbig.lock left.  Without the pipe the same run
    wound down as it should.
  - check-ntl is GPL (2003, Zimmermann and Brent); Gord's 1.03 takes a file
    name.

CHANGES
  1. A closed output stops the run as an interrupt does (on_sigpipe).
     - Why tee.log happened: Ctrl-C sends SIGINT to the whole foreground
       pipeline, tee included, and tee dies at once.  tsfactor handled its
       SIGINT and printed "[interrupt: ...]" -- to the pipe, whose reader
       was gone -- and SIGPIPE's default action ended it there, in the
       middle of a block; each worker likewise.
     - Now SIGPIPE sets g_stop, as SIGTERM does (it does not count as a
       first Ctrl-C).  The block or gcd in progress finishes, the
       checkpoints are written, the lock is released, status 0; the
       writes that fail meanwhile fail with EPIPE, harmlessly.  One note
       goes to stderr, for when it still reaches a terminal ("| head"):
       "[output closed (SIGPIPE): stopping as after an interrupt; the
       checkpoint is written]".
     - A worker that stops by an interrupt exits with status 5 (was 0).
       Its parent may not have seen the signal (a worker's own SIGPIPE),
       so status 5 sets the parent's g_stop: it stops handing out
       survivors and sends the others SIGTERM.  The dispatch loop now also
       checks g_stop itself, and a process checks it before taking the next
       survivor.  The parent's summary then says "interrupted (N
       workers)", not "done".
     - A hangup (SIGHUP: the terminal closed, an ssh connection lost) stops
       the run the same way, unless SIGHUP was ignored at the start
       (nohup): then it stays ignored.  It used to end the run at once.
     - To keep the wind-down in a log: "2>&1 | tee -i -a log" (tee -i
       ignores SIGINT and reads to the end).  quickstart.md says so.
  2. --workers auto: 4 per GPU if they leave 1 GB of it free, else 3 if
     they do, else 2, else 1 (and never more than there are survivors).
     The 4th only when the CPU has 8 threads or more per GPU, so that each
     gcd keeps 2 threads (--gcd-mt automatic: ceil(11/4) = 3 each on 12).
     On Gord's card the budget leaves ~600 MB with 4 at m = 44, so auto
     stays at 3 there and says "workers: 3 (automatic: 4 would leave less
     than 1 GB of the GPU's memory free; --workers N to choose)".
     --workers 4 there is his choice: 10% faster, ~1.2 GB really left.
  3. Versions 1.4; checkpoints unchanged (round-16 files resume).

THE SURVIVAL CONSTANT (analysis only; experiments in the round-17 report)
  - Random polynomials over GF(2): S_rand(k) = prod_{d<=k} (1 - 2^-d)^I_d
    = e^(-H_k) (1 + O(k 2^(-k/2))), from prod_P (1 - u^deg P)^-1 = 1/(1 -
    2u); so S_rand(k) = e^-gamma / (k + 1/2) (1 - 1/(24 (k + 1/2)^2) + ...)
    -- Mertens' theorem for polynomials (seven digits from k = 32).  Its
    hazard is 1 - e^(-1/d) to O(2^(-d/2)).  Round 16's law S(k) = C / (k +
    1/2) is this law, times R = C e^gamma = 3.1674 +- 0.0009.
  - R comes from small degrees.  An irreducible P whose root b has order e
    divides x^r + x^s + 1 exactly for s = t_P (mod e), b^t_P = 1 + b^r, if
    1 + b^r is a power of b, and never otherwise (x^4 + x^3 + x^2 + x + 1;
    12 of the 30 of degree 8; 22,885 of the 52,377 of degree 20).  Sieving
    every s < r/2 with these classes reproduces Gord's probdist counts for
    every degree <= 20 and all ten exponents exactly (170 million
    trinomials).  Exact shares over all s, the same for every r: k = 1..8:
    1, 2/3, 10/21, 8/21, 200/651, 520/1953, 56680/248031, 28340/136017; R(k)
    = 4, 32/9, 3.317, 3.221, 3.142, 3.138, 3.102, 3.180, then ~3.17 from k ~
    24 (data).
  - Degrees with 2^d - 1 prime give slightly more factors than random
    polynomials, composite ones mostly fewer (-29% at d = 4, -4% at d =
    20).  The expected number per degree is the same for every r (r only
    permutes the roots of each order), and the survival past k = 8 is
    consistent across the ten r (chi-squared p 0.16-0.93).
  - 16/9 means R = 3.1664, 1.2 standard errors away; nothing in the
    structure singles it out.  About 6 times the data, or the exact local
    product to d ~ 30, would tell.

PROPOSED SEPARATELY (check-ntl_1.04.patch, not in this round's patch)
  - check-ntl 1.03 read the factor with "while (fgetc(fp) != 'p');" and an
    unbounded "%s", as 1.01 did: a line with s and k but no factor took the
    next line's factor, and that line's s was never checked (rc 0); a
    truncated last line, or "P", made it loop for ever at the end of the
    file; a factor longer than its degree allows overflowed the buffer.
    1.04 reads "p" and exactly 1 + k/4 lowercase hex digits on the same
    line, else an error; the usage example "< (zcat ...)" corrected.  The
    same output as 1.03 on tsfactor results files (r = 4423, 9689).

VALIDATION (sandbox: tsfactor_cpu, and tsfactor_gpu as the emulation
build; logs in logs/round17/)
  - Before the fix, ts_lines' new tests reproduce tee.log on round 16's
    binary: status 141, the .lock left, "done" from the parent of workers
    whose output was closed.  After it: status 0, checkpoints written, the
    rerun equal to an uninterrupted run, on both builds, one process and
    workers.
  - SIGHUP: a run stops with its checkpoints; under nohup it finishes.
  - --workers auto with 4 (a build with the thread condition lowered: the
    sandbox has 2 threads): 8000 MB free 4, 2000 MB 3 ("4 would leave less
    than 1 GB"), 1500 MB 2, 500 MB 1, 3 survivors 3.  The suite itself
    expects 4 only where getconf _NPROCESSORS_ONLN >= 8.

NOT VERIFIED
  - Not on a real GPU: Ctrl-C under "| tee" with the CUDA build and real
    workers (TESTPLAN_R13 step 3).

NOT DONE / IDEAS
  - A .ckps resume costs ~2 minutes per million degrees (the rebuild from
    x).  Storing y = x^(2^k) in it as well (17 MB more) would cut that to
    the table's m(m-1)/2 products (~2-3 minutes at any depth), but the
    scan never holds y (the table holds the symmetric functions of the m
    conjugates), so keeping it current costs a squaring per degree (~1.2%).
    Not worth it for a fallback file.
  - After its last gcd a worker waits for the turn even when it only needs
    CanZass and the result line (from round 15).

