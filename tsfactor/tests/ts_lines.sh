#!/bin/bash
# ts_lines.sh -- round 12: "s uD" result lines (the degree a give-up reached)
# and survivor lists whose lines say what is already known about s, so that
# a results file or mersenne_trinomial.py's remnants file can be the next
# run's list (parse_sline in ts_core.h).
#
#   ./ts_lines.sh TSFACTOR        (tsfactor_cpu or tsfactor_gpu)
#
# Run it from the devkit's tests/ directory (it needs surv4423.txt).  A few
# seconds on a CPU.

T=${1:?usage: ts_lines.sh TSFACTOR}
[ -x "$T" ] || { echo "not executable: $T"; exit 2; }
W=$(mktemp -d ts_lines.XXXXXX)
fail=0
note() { echo "$*"; }
bad()  { echo "  *** FAIL: $*"; fail=$((fail + 1)); }

R=4423
S=surv$R.txt
[ -f "$S" ] || { echo "missing $S"; exit 2; }
C="$R --skip 5 --no-ckpt --gcd-threads 2"
D=60

# the reference: every survivor scanned to the end
"$T" $C $S --out $W/ref > $W/ref.out 2> $W/ref.err || bad "reference run failed"
sort -n $W/ref.results.txt > $W/ref.sorted
note "reference: $(wc -l < $W/ref.sorted) results"

# stage 1: --maxd D.  Factors up to D, and "s uD'" lines with D' >= D
"$T" $C $S --maxd $D --out $W/st1 > $W/st1.out 2> $W/st1.err
nu=$(grep -c ' u' $W/st1.results.txt)
nud=$(grep -c -E "^[0-9]+ u[0-9]+$" $W/st1.results.txt)
[ "$nu" -gt 0 ] && [ "$nu" = "$nud" ] || bad "stage 1: $nu u lines, $nud with a degree"
awk -v D=$D '/ u/ { if (substr($2, 2) + 0 < D) print }' $W/st1.results.txt > $W/low
[ -s $W/low ] && bad "stage 1: u lines below --maxd: $(head -3 $W/low)"
# each "s uD'" is consistent with the reference: no factor of degree <= D'
join <(awk '/ u/ {print $1, substr($2, 2)}' $W/st1.results.txt | sort -k1,1) \
     <(sort -k1,1 $W/ref.sorted) | awk '$3 ~ /^[0-9]+$/ && $3 <= $2' > $W/incons
[ -s $W/incons ] && bad "stage 1: a u line claims too much: $(head -3 $W/incons)"
grep -v ' u' $W/st1.results.txt | sort -n > $W/st1.found
grep -v -x -F -f $W/ref.sorted $W/st1.found > $W/st1.diff
[ -s $W/st1.diff ] && bad "stage 1 factors differ from the reference: $(head -3 $W/st1.diff)"
note "stage 1 (--maxd $D): $(wc -l < $W/st1.found) factors, $nu \"s uD\" lines, all consistent"

# stage 2: stage 1's results file as the list -- resolved lines skipped,
# the others start after their degree
"$T" $C $W/st1.results.txt -v --out $W/st2 > $W/st2.out 2> $W/st2.err
grep -q "resolved line(s) skipped" $W/st2.err && grep -q "known clear past --skip 5" $W/st2.err \
  || bad "stage 2: no note of resolved / known lines: $(grep survivors $W/st2.err)"
s1=$(awk '/ u/ {print $1; exit}' $W/st1.results.txt)
d1=$(awk '/ u/ {print substr($2, 2); exit}' $W/st1.results.txt)
awk -v s=$s1 '$0 == "== s=" s " ==" {f = 1; next} f && /^Interval/ {print; exit}' $W/st2.out > $W/iv
grep -q "^Interval $((d1 + 1))\.\." $W/iv || bad "stage 2: s=$s1 (clear to $d1) began with '$(cat $W/iv)'"
sort -n $W/st1.found $W/st2.results.txt > $W/st12.sorted
cmp -s $W/st12.sorted $W/ref.sorted || bad "stage 1 + stage 2 != the reference"
note "stage 2 (list = stage 1's results file): resolved lines skipped, s=$s1 began at $((d1 + 1)), stage 1 + 2 == reference"

# the old remnants format "s u D" is read the same way
awk '/ u/ {print $1, "u", substr($2, 2)}' $W/st1.results.txt > $W/rem.txt
"$T" $C $W/rem.txt --out $W/rem > /dev/null 2> $W/rem.err
cmp -s <(sort -n $W/rem.results.txt) <(sort -n $W/st2.results.txt) \
  || bad "\"s u D\" list: results differ from stage 2's"
note "a remnants list (\"s u D\"): the same results"

# one prefix for both stages: the second run continues the "uD" lines
cp $W/st1.results.txt $W/one.results.txt
"$T" $C $S --out $W/one > /dev/null 2> $W/one.err
grep -q "continue past the degree they reached" $W/one.err \
  || bad "same prefix: no continuation note"
awk '{last[$1] = $0} END {for (s in last) print last[s]}' $W/one.results.txt | sort -n > $W/one.last
cmp -s $W/one.last $W/ref.sorted || bad "same prefix: final lines != the reference"
note "one --out for both stages: continued from the degrees reached, final lines == reference"

# stage 1 again: nothing to do
"$T" $C $S --maxd $D --out $W/st1 > /dev/null 2> $W/again.err
grep -q "done: nothing to do" $W/again.err || bad "stage 1 rerun: $(tail -1 $W/again.err)"
note "stage 1 rerun with the same --maxd: nothing to do"

# -z: the give-up lines carry the degree too (linear schedule, q = 3, 6, 9:
# two intervals of m = 6, then q > 8 gives up at 5 + 18 + 36 = 59)
"$T" $C $S --sched linear --m 6 --q0 3 -z 8 --out $W/z > /dev/null 2> $W/z.err
nz=$(grep -c ' u' $W/z.results.txt); nzd=$(grep -c -E '^[0-9]+ u59$' $W/z.results.txt)
[ "$nz" -gt 0 ] && [ "$nz" = "$nzd" ] || bad "-z: $nz u lines, $nzd of them \"s u59\""
note "-z: $nz give-ups, each \"s u59\""

# bad lines are refused
printf '17\n19 foo\n' > $W/bad.txt
"$T" $C $W/bad.txt --out $W/bad > /dev/null 2> $W/bad.err; rc=$?
[ $rc = 1 ] && grep -q 'line 2: "19 foo" is not a survivor line' $W/bad.err \
  || bad "a bad line: rc=$rc $(head -1 $W/bad.err)"
printf '17 u2300\n' > $W/past.txt
"$T" $C $W/past.txt --out $W/past > /dev/null 2> $W/past.err; rc=$?
[ $rc = 1 ] && grep -q 'suspect' $W/past.err || bad "a u line past the bound: rc=$rc"
note "refused: a line that is not a survivor line, and one clear past the scan's end"

rm -rf $W
if [ $fail -eq 0 ]; then echo "ts_lines: all PASS"; exit 0; fi
echo "ts_lines: $fail FAIL"; exit 1
