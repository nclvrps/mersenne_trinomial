#!/bin/bash
# ts_lines.sh -- survivor lists and result lines (rounds 12-14):
#   "s uD" result lines (the degree a give-up reached); lists whose lines
#   say what is known (s, s u, s uD, result lines); -u D for the lines
#   without a degree; several lists; --range; --intervals; stream mode
#   (--stdin-timeout); --workers (round 15: on the GPU build too, with
#   its turns, --device lists and the memory check; round 16: --workers
#   auto, the memory budget, the "(s = ...)" tag of -v); lines of any
#   length (round 14); round 17: Ctrl-C when the output is a pipe ("2>&1 |
#   tee log", whose tee dies first), and a reader that leaves ("| head").
#   See parse_sline and ts_main in ts_core.h.
#
#   ./ts_lines.sh TSFACTOR        (tsfactor_cpu or tsfactor_gpu)
#
# Run it from the tests/ directory (it needs surv4423.txt).  About a minute
# on a CPU (the stream tests wait a few seconds on purpose).

T=${1:?usage: ts_lines.sh TSFACTOR}
[ -x "$T" ] || { echo "not executable: $T"; exit 2; }
W=$(mktemp -d ts_lines.XXXXXX)
fail=0
note() { echo "$*"; }
bad()  { echo "  *** FAIL: $*"; fail=$((fail + 1)); }
first_iv() {   # first "Interval" line printed for s=$2 in the -v output $1
  awk -v s=$2 '$0 == "== s=" s " ==" {f = 1; next} f && /^Interval/ {print; exit}' $1
}

R=4423
S=surv$R.txt
[ -f "$S" ] || { echo "missing $S"; exit 2; }
C="$R --no-ckpt --gcd-threads 2 --workers 1"   # one process unless a test says otherwise (round 16)
D=60

# the reference: every survivor scanned to the end
"$T" $C $S -u 5 --out $W/ref > $W/ref.out 2> $W/ref.err || bad "reference run failed"
sort -n $W/ref.results.txt > $W/ref.sorted
note "reference: $(wc -l < $W/ref.sorted) results"

# stage 1: --maxd D.  Factors up to D, and "s uD'" lines with D' >= D
"$T" $C $S -u 5 --maxd $D --out $W/st1 > $W/st1.out 2> $W/st1.err
nu=$(grep -c ' u' $W/st1.results.txt)
nud=$(grep -c -E "^[0-9]+ u[0-9]+$" $W/st1.results.txt)
[ "$nu" -gt 0 ] && [ "$nu" = "$nud" ] || bad "stage 1: $nu u lines, $nud with a degree"
awk -v D=$D '/ u/ { if (substr($2, 2) + 0 < D) print }' $W/st1.results.txt > $W/low
[ -s $W/low ] && bad "stage 1: u lines below --maxd: $(head -3 $W/low)"
join <(awk '/ u/ {print $1, substr($2, 2)}' $W/st1.results.txt | sort -k1,1) \
     <(sort -k1,1 $W/ref.sorted) | awk '$3 ~ /^[0-9]+$/ && $3 <= $2' > $W/incons
[ -s $W/incons ] && bad "stage 1: a u line claims too much: $(head -3 $W/incons)"
grep -v ' u' $W/st1.results.txt | sort -n > $W/st1.found
grep -v -x -F -f $W/ref.sorted $W/st1.found > $W/st1.diff
[ -s $W/st1.diff ] && bad "stage 1 factors differ from the reference: $(head -3 $W/st1.diff)"
note "stage 1 (--maxd $D): $(wc -l < $W/st1.found) factors, $nu \"s uD\" lines, all consistent"

# stage 2: stage 1's results file as the list.  Every line has a degree or
# is resolved, so no -u is needed
"$T" $C $W/st1.results.txt -v --out $W/st2 > $W/st2.out 2> $W/st2.err
grep -q "resolved line(s) skipped" $W/st2.err || bad "stage 2: no note of resolved lines"
s1=$(awk '/ u/ {print $1; exit}' $W/st1.results.txt)
d1=$(awk '/ u/ {print substr($2, 2); exit}' $W/st1.results.txt)
first_iv $W/st2.out $s1 | grep -q "^Interval $((d1 + 1))\.\." \
  || bad "stage 2: s=$s1 (clear to $d1) began with '$(first_iv $W/st2.out $s1)'"
sort -n $W/st1.found $W/st2.results.txt > $W/st12.sorted
cmp -s $W/st12.sorted $W/ref.sorted || bad "stage 1 + stage 2 != the reference"
note "stage 2 (list = stage 1's results, no -u): s=$s1 began at $((d1 + 1)), stage 1 + 2 == reference"

# two lists: the survivors and stage 1's results, -u for the plain lines
"$T" $C $S $W/st1.results.txt -u 5 --out $W/two > /dev/null 2> $W/two.err
cmp -s <(sort -n $W/two.results.txt) <(sort -n $W/st2.results.txt) \
  || bad "two lists: results differ from stage 2's"
note "two lists (survivors + stage 1's results, -u 5): the same as stage 2"

# a line's own degree is not overridden by -u
echo "$s1 u30" > $W/own.txt
"$T" $C $W/own.txt -u 50 -v --out $W/own > $W/own.out 2>&1
first_iv $W/own.out $s1 | grep -q "^Interval 31\.\." \
  || bad "\"s u30\" with -u 50 began with '$(first_iv $W/own.out $s1)'"
note "\"s u30\" with -u 50: begins at 31 (the line's own degree)"

# lines without a degree need -u; "s u D" (old remnants form) is refused
"$T" $C $S --out $W/nou > /dev/null 2> $W/nou.err; rc=$?
[ $rc = 1 ] && grep -q 'gives no degree' $W/nou.err || bad "no -u: rc=$rc $(head -1 $W/nou.err)"
echo "$s1 u 30" > $W/old.txt
"$T" $C $W/old.txt -u 5 --out $W/old > /dev/null 2> $W/old.err; rc=$?
[ $rc = 1 ] && grep -q 'no space' $W/old.err || bad "\"s u D\": rc=$rc $(head -1 $W/old.err)"
note "refused: plain lines without -u, and the old \"s u D\" form"

# --range: A-B is [A, B), repeatable
"$T" $C $S -u 5 --range 100-400 --range 2000-2100 --out $W/rg > /dev/null 2> $W/rg.err
awk '($1 >= 100 && $1 < 400) || ($1 >= 2000 && $1 < 2100)' $W/ref.sorted > $W/rg.want
cmp -s <(sort -n $W/rg.results.txt) $W/rg.want || bad "--range: results differ"
note "--range 100-400 --range 2000-2100: $(wc -l < $W/rg.want) results, as in the reference"

# --intervals 1: one interval per survivor, then "s uD"; a rerun has nothing to do
"$T" $C $S -u 5 --intervals 1 --out $W/iv1 > /dev/null 2> $W/iv1.err
niu=$(grep -c ' u' $W/iv1.results.txt)
join <(awk '/ u/ {print $1, substr($2, 2)}' $W/iv1.results.txt | sort -k1,1) \
     <(sort -k1,1 $W/ref.sorted) | awk '$3 ~ /^[0-9]+$/ && $3 <= $2' > $W/iv1.incons
[ "$niu" -gt 0 ] && [ ! -s $W/iv1.incons ] || bad "--intervals 1: $niu u lines, inconsistent: $(head -2 $W/iv1.incons)"
grep -v ' u' $W/iv1.results.txt | grep -v -x -F -f $W/ref.sorted > $W/iv1.diff
[ -s $W/iv1.diff ] && bad "--intervals 1: factors differ: $(head -2 $W/iv1.diff)"
"$T" $C $S -u 5 --intervals 1 --out $W/iv1 > /dev/null 2> $W/iv1b.err
grep -q "done: nothing to do" $W/iv1b.err || bad "--intervals 1 rerun: $(tail -1 $W/iv1b.err)"
note "--intervals 1: $niu give-ups at the end of their first interval, consistent; the rerun has nothing to do"

# one prefix for both stages: the second run continues the "uD" lines
cp $W/st1.results.txt $W/one.results.txt
"$T" $C $S -u 5 --out $W/one > /dev/null 2> $W/one.err
grep -q "continue past the degree they reached" $W/one.err \
  || bad "same prefix: no continuation note"
awk '{last[$1] = $0} END {for (s in last) print last[s]}' $W/one.results.txt | sort -n > $W/one.last
cmp -s $W/one.last $W/ref.sorted || bad "same prefix: final lines != the reference"
note "one --out for both stages: continued from the degrees reached, final lines == reference"

# stage 1 again: nothing to do
"$T" $C $S -u 5 --maxd $D --out $W/st1 > /dev/null 2> $W/again.err
grep -q "done: nothing to do" $W/again.err || bad "stage 1 rerun: $(tail -1 $W/again.err)"
note "stage 1 rerun with the same --maxd: nothing to do"

# -z: the give-up lines carry the degree too (linear schedule, q = 3, 6, 9:
# two intervals of m = 6, then q > 8 gives up at 5 + 18 + 36 = 59)
"$T" $C $S -u 5 --sched linear --m 6 --q0 3 -z 8 --out $W/z > /dev/null 2> $W/z.err
nz=$(grep -c ' u' $W/z.results.txt); nzd=$(grep -c -E '^[0-9]+ u59$' $W/z.results.txt)
[ "$nz" -gt 0 ] && [ "$nz" = "$nzd" ] || bad "-z: $nz u lines, $nzd of them \"s u59\""
note "-z: $nz give-ups, each \"s u59\""

# stream mode, a pipe with a pause: input arrives in two parts
( head -40 $S; sleep 3; tail -n +41 $S ) |
  "$T" $C - -u 5 --stdin-timeout 30 --out $W/sp > /dev/null 2> $W/sp.err
cmp -s <(sort -n $W/sp.results.txt) $W/ref.sorted || bad "stream (pipe): results differ"
grep -q "standard input: end of input" $W/sp.err || bad "stream (pipe): no end-of-input note"
note "stream mode, pipe with a 3 s pause: all $(wc -l < $W/ref.sorted) results, ended by the writer closing"

# stream mode, the idle timeout: the writer stays open, silent
t0=$(date +%s)
( head -10 $S; sleep 9 ) |
  "$T" $C - -u 5 --stdin-timeout 3 --out $W/st > /dev/null 2> $W/st.err
t1=$(date +%s)
grep -q "no new line within --stdin-timeout" $W/st.err && [ $(wc -l < $W/st.results.txt) = 10 ] \
  || bad "stream (idle timeout): $(wc -l < $W/st.results.txt) results, $(grep 'standard input' $W/st.err)"
note "stream mode, idle writer: stopped after --stdin-timeout 3 with the first 10 results ($((t1 - t0)) s; the writer then sleeps on)"

# stream mode, a growing file followed like tail -F
head -30 $S > $W/grow.txt
( sleep 3; tail -n +31 $S >> $W/grow.txt ) &
"$T" $C - -u 5 --stdin-timeout 8 --out $W/gr < $W/grow.txt > /dev/null 2> $W/gr.err
wait
cmp -s <(sort -n $W/gr.results.txt) $W/ref.sorted || bad "stream (growing file): $(wc -l < $W/gr.results.txt) results"
note "stream mode, a file that grows after 3 s: all results"

# --workers: the same results, one results file (round 15: the GPU build
# too -- its workers take turns on the GPU; --no-gpu-turns; --device lists;
# the GPU memory check; an interrupted run resumed)
"$T" $C $S -u 5 --workers 3 --out $W/wk > /dev/null 2> $W/wk.err; rc=$?
cmp -s <(sort -n $W/wk.results.txt) $W/ref.sorted && [ $rc = 0 ] \
  && grep -q "done (3 workers)" $W/wk.err || bad "--workers 3: rc=$rc, $(tail -1 $W/wk.err)"
"$T" $C $S -u 5 --workers 3 --out $W/wk > /dev/null 2> $W/wk2.err
grep -q "done: nothing to do" $W/wk2.err || bad "--workers rerun: $(tail -1 $W/wk2.err)"
( head -50 $S; sleep 3; tail -n +51 $S ) |
  "$T" $C - -u 5 --workers 2 --stdin-timeout 30 --out $W/wks > /dev/null 2> $W/wks.err
cmp -s <(sort -n $W/wks.results.txt) $W/ref.sorted || bad "--workers 2 + stream: results differ"
note "--workers 3: results == reference, one results file, the rerun has nothing to do; --workers 2 in stream mode too"
if "$T" --version | grep -q "GPU build"; then
  # the turns: each worker reports its waits; without them, none
  grep -q "worker 1: GPU turns: waited" $W/wk.err || bad "--workers 3: no GPU turns line"
  "$T" $C $S -u 5 --workers 3 --no-gpu-turns --out $W/wn > /dev/null 2> $W/wn.err; rc=$?
  cmp -s <(sort -n $W/wn.results.txt) $W/ref.sorted && [ $rc = 0 ] &&
    ! grep -q "GPU turns" $W/wn.err || bad "--workers 3 --no-gpu-turns: rc=$rc"
  # one tuning, in a child; the workers' kernel is the tuner's (no lines)
  [ "$(grep -c '^GPU squaring kernel' $W/wk.err)" = 1 ] &&
    [ "$(grep -c '^tuning:' $W/wk.err)" = 1 ] || bad "--workers 3: not one tuning"
  note "GPU --workers: one tuning; turns on the GPU (and --no-gpu-turns): results == reference"
  "$T" $C $S -u 5 --device 0,1 --out $W/wd1 > /dev/null 2> $W/wd1.err; rc=$?
  [ $rc = 1 ] && grep -q "needs --workers 2" $W/wd1.err || bad "--device 0,1 without --workers: rc=$rc"
  "$T" $C $S -u 5 --workers 2 --device 63 --out $W/wd2 > /dev/null 2> $W/wd2.err; rc=$?
  [ $rc = 1 ] && grep -q "could not be set up" $W/wd2.err || bad "--device 63: rc=$rc"
  note "--device: a list longer than --workers, and a missing device, refused"
fi
if "$T" --version | grep -q "CUDA emulation"; then
  # the emulator's test hooks: two pretend devices, little free memory
  EMUL_NDEV=2 "$T" $C $S -u 5 --workers 3 --device 0,1 --out $W/wd > /dev/null 2> $W/wd.err; rc=$?
  cmp -s <(sort -n $W/wd.results.txt) $W/ref.sorted && [ $rc = 0 ] || bad "--device 0,1: rc=$rc"
  note "--device 0,1 (emulation, EMUL_NDEV=2): results == reference"
  # not enough GPU memory: refused, by one process and by every worker
  EMUL_FREE_MB=100 "$T" $C $S -u 5 --out $W/wm1 > /dev/null 2> $W/wm1.err; rc=$?
  [ $rc = 1 ] && grep -q "not enough GPU memory" $W/wm1.err || bad "memory check (one process): rc=$rc"
  EMUL_FREE_MB=100 "$T" $C $S -u 5 --workers 2 --out $W/wm2 > /dev/null 2> $W/wm2.err; rc=$?
  [ $rc = 1 ] && grep -q "do not fit in the GPU's memory" $W/wm2.err || bad "memory check (workers): rc=$rc"
  note "not enough GPU memory (EMUL_FREE_MB=100): refused, by one process and by --workers"
  # round 16: the workers' budget, decided once from the tuner's measure
  # (each worker ~384 MB of CUDA context here; 256 MB kept free): 1100 MB
  # hold 2 workers, not 4 -- refused, naming what fits
  EMUL_FREE_MB=1100 "$T" $C $S -u 5 --workers 4 --out $W/wb4 > /dev/null 2> $W/wb4.err; rc=$?
  [ $rc = 1 ] && grep -q "4 workers do not fit" $W/wb4.err && grep -q -- "--workers 2 fits" $W/wb4.err \
    || bad "--workers 4 in 1100 MB: rc=$rc $(head -c 300 $W/wb4.err)"
  # --workers auto: 4 if they leave 1 GB free (round 17; with 8 CPU threads
  # or more, else 3 at most), else 3 if they do, else 2, else 1 (at r = 4423
  # a worker is its context, ~384 MB), and no more than there are survivors
  aw=$([ "$(getconf _NPROCESSORS_ONLN)" -ge 8 ] && echo 4 || echo 3)
  EMUL_TOTAL_MB=8192 EMUL_FREE_MB=8000 "$T" $C $S -u 5 --workers auto --out $W/wa3 > /dev/null 2> $W/wa3.err; rc=$?
  cmp -s <(sort -n $W/wa3.results.txt) $W/ref.sorted && [ $rc = 0 ] &&
    grep -q "^workers: $aw (automatic; " $W/wa3.err &&
    grep -q "done ($aw workers)" $W/wa3.err || bad "--workers auto, 8000 MB free: rc=$rc $(grep '^workers' $W/wa3.err)"
  # 2000 MB free: 4 would leave less than 1 GB (2384 - 4 x 384), 3 do not
  EMUL_TOTAL_MB=8192 EMUL_FREE_MB=2000 "$T" $C $S -u 5 --workers auto --range 0-1000 --out $W/wa4 > /dev/null 2> $W/wa4.err
  if [ $aw = 4 ]; then w4="^workers: 3 (automatic: 4 would leave less than 1 GB"; else w4="^workers: 3 (automatic; "; fi
  grep -q "$w4" $W/wa4.err || bad "--workers auto, 2000 MB free: $(grep '^workers' $W/wa4.err)"
  EMUL_TOTAL_MB=16384 EMUL_FREE_MB=1500 "$T" $C $S -u 5 --workers auto --range 0-1000 --out $W/wa2 > /dev/null 2> $W/wa2.err
  grep -q "^workers: 2 (automatic: 3 would leave less than 1 GB" $W/wa2.err || bad "--workers auto, 1500 MB free: $(grep '^workers' $W/wa2.err)"
  EMUL_TOTAL_MB=16384 EMUL_FREE_MB=500 "$T" $C $S -u 5 --workers auto --range 0-1000 --out $W/wa1 > /dev/null 2> $W/wa1.err; rc=$?
  [ $rc = 0 ] && grep -q "^workers: 1 (automatic: 2 would not fit" $W/wa1.err || bad "--workers auto, 500 MB free: rc=$rc $(grep '^workers' $W/wa1.err)"
  awk 'NR == 1' $S > $W/one.txt
  EMUL_TOTAL_MB=8192 EMUL_FREE_MB=8000 "$T" $C $W/one.txt -u 5 --workers auto --out $W/wa0 > /dev/null 2> $W/wa0.err; rc=$?
  [ $rc = 0 ] && grep -q "^workers: 1 (automatic: 1 survivor to do)" $W/wa0.err && ! grep -q "^worker 1:" $W/wa0.err &&
    [ "$(cat $W/wa0.results.txt)" = "$(grep -E "^$(cat $W/one.txt) " $W/ref.sorted)" ] || bad "--workers auto, one survivor: rc=$rc"
  note "the workers' budget: 4 refused in 1100 MB (2 fit); auto: $aw with 1 GB to spare (2000 MB: 3), else 2, else 1 (in-process); 1 for one survivor"
fi
# round 16: -v with --workers tags each "Current q" line with its s (the
# workers' lines interleave); one process does not
"$T" $C $S -u 5 --range 0-300 --workers 2 -v --out $W/vt > $W/vt.out 2> /dev/null
"$T" $C $S -u 5 --range 0-300 -v --out $W/v1 > $W/v1.out 2> /dev/null
nq=$(grep -c '^Current q ' $W/vt.out); nqs=$(grep -c -E '^Current q [0-9]+     \(s = [0-9]+\)$' $W/vt.out)
[ "$nq" -gt 0 ] && [ "$nq" = "$nqs" ] && ! grep -q '(s = ' $W/v1.out || bad "-v tags: $nq Current q lines, $nqs tagged"
note "-v: with --workers every \"Current q\" line carries \"(s = ...)\" ($nq lines); without, none"
# tsfactor_cpu (and the emulation) without --workers: one process; --workers auto in tsfactor_cpu: one too
if "$T" --version | grep -q "CPU build"; then
  "$T" $C $S -u 5 --range 0-300 --workers auto --out $W/wcpu > /dev/null 2> $W/wcpu.err; rc=$?
  [ $rc = 0 ] && ! grep -q "^worker 1:" $W/wcpu.err || bad "tsfactor_cpu --workers auto: rc=$rc"
  note "tsfactor_cpu --workers auto: one process"
fi
# an interrupted --workers run (Ctrl-C to the process group), then the rest
R2=9689; S2=surv$R2.txt
C2="$R2 $S2 -u 5 --maxd 2500 --m 6 --ckpt-mins 0.001 --ckps-threshold 0 --sched linear --q0 3 --gcd-threads 2"
t0=$(date +%s.%N)
"$T" $C2 --out $W/ir_ref > /dev/null 2> $W/ir_ref.err
dly=$(echo "t = ($(date +%s.%N) - $t0) / 3; if (t < 0.05) t = 0.05; t" | bc -l)
set -m
"$T" $C2 --workers 2 --out $W/ir > /dev/null 2> $W/ir1.err & P=$!
sleep $dly; kill -INT -$P 2>/dev/null; wait $P; rc=$?
set +m
nck=$(ls $W/ir_r${R2}_s* 2>/dev/null | wc -l)
"$T" $C2 --workers 2 --out $W/ir > /dev/null 2> $W/ir2.err
cmp -s <(sort -n $W/ir.results.txt) <(sort -n $W/ir_ref.results.txt) && [ $rc = 0 ] &&
  [ -z "$(ls $W/ir_r${R2}_s* 2>/dev/null)" ] || bad "interrupted --workers: rc=$rc, results differ or files left"
if grep -q "^interrupted (2 workers)" $W/ir1.err; then
  note "--workers 2 interrupted ($nck checkpoint files), then finished: results == reference, no file left"
else
  note "--workers 2: finished before the interrupt (a fast machine): results == reference"
fi
# round 17: the same through a pipe, as "2>&1 | tee log" and Ctrl-C (Gord's
# R12 tee.log).  The SIGINT reaches tee too, which dies at once, and the next
# line written raised SIGPIPE, which used to end tsfactor in mid-block
# (status 141, no checkpoint, the .lock file left).  A closed output now
# stops the run as an interrupt does.
for wk in 1 2; do
  set -m
  ( "$T" $C2 --workers $wk -v --out $W/tp$wk; echo $? > $W/tp$wk.rc ) 2>&1 | tee $W/tp$wk.log > /dev/null &
  PG=$(ps -o pgid= $! | tr -d ' ')
  sleep $dly; kill -INT -$PG 2>/dev/null; { wait; } 2>/dev/null
  set +m
  rc=$(cat $W/tp$wk.rc 2>/dev/null)
  nck=$(ls $W/tp${wk}_r${R2}_s* 2>/dev/null | wc -l)
  lk=$([ -e $W/tp$wk.lock ] && echo " (.lock left)")
  "$T" $C2 --workers $wk --out $W/tp$wk > /dev/null 2> $W/tp$wk.2.err
  cmp -s <(sort -n $W/tp$wk.results.txt) <(sort -n $W/ir_ref.results.txt) && [ "$rc" = 0 ] && [ -z "$lk" ] &&
    [ -z "$(ls $W/tp${wk}_r${R2}_s* 2>/dev/null)" ] || bad "Ctrl-C to \"2>&1 | tee\", --workers $wk: status $rc$lk, or the results differ"
done
note "Ctrl-C to \"tsfactor ... 2>&1 | tee\": status 0 (not 141, SIGPIPE), no .lock left ($nck checkpoint files with --workers 2); the rerun == reference"
# ... and "| head": the reader leaves; every worker stops at its next line
( "$T" $C2 --workers 2 -v --out $W/hd 2> $W/hd.err; echo $? > $W/hd.rc ) | head -3 > /dev/null
rc=$(cat $W/hd.rc 2>/dev/null)
"$T" $C2 --workers 2 --out $W/hd > /dev/null 2> $W/hd2.err
[ "$rc" = 0 ] && grep -q "^\[output closed (SIGPIPE)" $W/hd.err && grep -q "^interrupted (2 workers)" $W/hd.err &&
  cmp -s <(sort -n $W/hd.results.txt) <(sort -n $W/ir_ref.results.txt) || bad "-v | head -3: status $rc, $(tail -1 $W/hd.err)"
note "-v | head -3: \"output closed (SIGPIPE)\", the workers stop with their checkpoints, status 0; the rerun == reference"
# a hangup (the terminal closed) stops the run as an interrupt does; under
# nohup it stays ignored and the run finishes
"$T" $C2 --workers 2 --out $W/hu > /dev/null 2> $W/hu.err & P=$!
sleep $dly; kill -HUP $P 2>/dev/null; wait $P; rc=$?
nck=$(ls $W/hu_r${R2}_s* 2>/dev/null | wc -l)
"$T" $C2 --workers 2 --out $W/hu > /dev/null 2> $W/hu2.err
[ $rc = 0 ] && cmp -s <(sort -n $W/hu.results.txt) <(sort -n $W/ir_ref.results.txt) &&
  [ -z "$(ls $W/hu_r${R2}_s* 2>/dev/null)" ] || bad "SIGHUP: status $rc, or the results differ"
nohup "$T" $C2 --workers 2 --out $W/nh > /dev/null 2> $W/nh.err & P=$!
sleep $dly; kill -HUP $P 2>/dev/null; wait $P; rc=$?
[ $rc = 0 ] && grep -q "^done (2 workers)" $W/nh.err &&
  cmp -s <(sort -n $W/nh.results.txt) <(sort -n $W/ir_ref.results.txt) || bad "SIGHUP under nohup: status $rc, $(tail -1 $W/nh.err)"
if grep -q "^interrupted (2 workers)" $W/hu.err; then
  note "SIGHUP: stopped as by an interrupt ($nck checkpoint files), the rerun == reference; under nohup it finished"
else
  note "SIGHUP: finished before the hangup (a fast machine); under nohup it finished"
fi

# bad lines are refused
printf '17\n19 foo\n' > $W/bad.txt
"$T" $C $W/bad.txt -u 5 --out $W/bad > /dev/null 2> $W/bad.err; rc=$?
[ $rc = 1 ] && grep -q 'line 2: "19 foo" is not a survivor line' $W/bad.err \
  || bad "a bad line: rc=$rc $(head -1 $W/bad.err)"
printf '17 u2300\n' > $W/past.txt
"$T" $C $W/past.txt --out $W/past > /dev/null 2> $W/past.err; rc=$?
[ $rc = 1 ] && grep -q 'suspect' $W/past.err || bad "a u line past the bound: rc=$rc"
note "refused: a line that is not a survivor line, and one clear past the scan's end"

# long lines (round 14): a factor line "s d p<hex>" holds d/4 hex digits --
# megabytes for the largest factors.  It is one line however long: in a
# list, in stream mode, and in the results file (rounds 12-13 read 512
# bytes at a time, and the rest of such a line was refused as a bad line).
s1=$(awk 'NR == 1 {print $1}' $W/ref.sorted)
s2=$(awk 'NR == 2 {print $1}' $W/ref.sorted)
{ printf '%s 9999999 p' $s1; head -c 3000000 /dev/zero | tr '\0' 'a'; printf '\n%s\n' $s2; } > $W/long.txt
"$T" $C $W/long.txt -u 5 --out $W/long1 > /dev/null 2> $W/long1.err; rc1=$?
cat $W/long.txt | "$T" $C - -u 5 --stdin-timeout 5 --out $W/long2 > /dev/null 2> $W/long2.err; rc2=$?
want=$(grep -E "^$s2 " $W/ref.sorted)
{ printf '%s 9999999 p' $s2; head -c 3000000 /dev/zero | tr '\0' 'b'; printf '\n'; } > $W/long3.results.txt
echo $s2 > $W/l3.txt
"$T" $C $W/l3.txt -u 5 --out $W/long3 > /dev/null 2> $W/long3.err; rc3=$?
if [ $rc1 = 0 ] && [ "$(cat $W/long1.results.txt)" = "$want" ] &&
   grep -q '1 resolved line(s) skipped' $W/long1.err &&
   [ $rc2 = 0 ] && [ "$(cat $W/long2.results.txt)" = "$want" ] &&
   [ $rc3 = 0 ] && grep -q 'nothing to do' $W/long3.err; then
  note "a 3 MB result line: one line in a list, in stream mode and in the results file"
else
  bad "long lines: rc $rc1/$rc2/$rc3 $(head -c 200 $W/long1.err)"
fi

rm -rf $W
if [ $fail -eq 0 ]; then echo "ts_lines: all PASS"; exit 0; fi
echo "ts_lines: $fail FAIL"; exit 1
