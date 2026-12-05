#!/bin/bash
# ts_ckps.sh -- round 14: small checkpoints (.ckps), h-tables rebuilt from
# x^(2^k), and checkpoint files given as lists, end to end.
#
#   ./ts_ckps.sh TSFACTOR [OTHER_BUILD]
#
#   TSFACTOR     tsfactor_gpu or tsfactor_cpu (either build)
#   OTHER_BUILD  optional: the other build, which then resumes a small
#                checkpoint written by the first
#
# Run it from the devkit's tests/ directory (it needs surv9689.txt).
# About a minute under emulation.

T=${1:?usage: ts_ckps.sh TSFACTOR [OTHER_BUILD]}
T2=$2
[ -x "$T" ] || { echo "not executable: $T"; exit 2; }
[ -z "$T2" ] || [ -x "$T2" ] || { echo "not executable: $T2"; exit 2; }
W=$(mktemp -d ts_ckps.XXXXXX)
fail=0
note() { echo "$*"; }
bad()  { echo "  *** FAIL: $*"; fail=$((fail + 1)); }

R=9689
S=surv$R.txt
[ -f "$S" ] || { echo "missing $S"; exit 2; }
C="$R --skip 5 --maxd 2500 --ckpt-mins 0.002 --ckps-threshold 0 --workers 1"   # (one process: round 16)

# reference results for the whole list; the three survivors whose least
# factor is deepest (or none below maxd)
"$T" $C $S --m 6 --no-ckpt --out "$W/ref" > "$W/ref.out" 2> "$W/ref.err"
awk '{ d = ($2 ~ /^u/) ? 99999 : $2; print d, $1 }' "$W/ref.results.txt" |
    sort -k1,1nr -k2,2n | head -3 | awk '{ print $2 }' > "$W/L3.txt"
mapfile -t SV < "$W/L3.txt"
[ ${#SV[@]} -eq 3 ] || { echo "could not pick survivors"; exit 2; }
for i in 0 1 2; do printf "%s\n" "${SV[$i]}" > "$W/L$i.txt"; done
note "survivors used: ${SV[*]}"
refline() { grep -E "^$1 " "$W/ref.results.txt"; }
ck() { echo "$W/$1_r${R}_s$2.ckpt"; }
cs() { echo "$W/$1_r${R}_s$2.ckps"; }

# ---- 1. a small checkpoint next to the big one; resumed alone, other m
"$T" $C "$W/L0.txt" --m 6 --out "$W/a" --die-after-blocks 150 \
    > "$W/a1.out" 2> "$W/a1.err"
big=$(stat -c %s "$(ck a "${SV[0]}")" 2>/dev/null || echo 0)
small=$(stat -c %s "$(cs a "${SV[0]}")" 2>/dev/null || echo 0)
if [ "$small" -gt 0 ] && [ "$big" -gt "$small" ]; then
    note "interrupted s=${SV[0]}: $(basename "$(ck a "${SV[0]}")") $big bytes, $(basename "$(cs a "${SV[0]}")") $small bytes"
else
    bad "no small checkpoint next to the big one ($big / $small bytes)"
fi
rm -f "$(ck a "${SV[0]}")"*
"$T" $C "$W/L0.txt" --m 4 --out "$W/a" -v > "$W/a2.out" 2> "$W/a2.err"
if grep -q "resumes from .*\.ckps at degree" "$W/a2.err" &&
   grep -q "^Resumed s=${SV[0]} from its small checkpoint" "$W/a2.out" &&
   [ "$(cat "$W/a.results.txt")" = "$(refline "${SV[0]}")" ] &&
   [ -z "$(ls "$W"/a_r* 2>/dev/null)" ]; then
    note "resumed from the small checkpoint alone, at m=4 (written at m=6): result identical, no checkpoint left"
else
    bad "resume from the small checkpoint"
fi

# ---- 2. every table rebuilt from x^(2^k): the whole list, identical
"$T" $C $S --m 6 --no-ckpt --rebuild-from 1 --out "$W/rb" > "$W/rb.out" \
    2> "$W/rb.err"
if sort "$W/rb.results.txt" | cmp -s - <(sort "$W/ref.results.txt"); then
    note "--rebuild-from 1 (every table rebuilt): $(grep -c . "$W/rb.results.txt") results identical"
else
    bad "--rebuild-from 1 changed results"
fi

# ---- 3. a deep "s uD" start: the table rebuilt there
D=$(( $(refline "${SV[1]}" | awk '{ print ($2 ~ /^u/) ? 2400 : $2 }') - 40 ))
[ "$D" -gt 100 ] || D=100
echo "${SV[1]} u$D" > "$W/deep.txt"
"$T" $C "$W/deep.txt" --m 6 --no-ckpt --rebuild-from 50 --out "$W/dp" -v \
    > "$W/dp.out" 2> "$W/dp.err"
if grep -q "Exponentiation took .*rebuilt from x" "$W/dp.out" &&
   [ "$(cat "$W/dp.results.txt")" = "$(refline "${SV[1]}")" ]; then
    note "\"${SV[1]} u$D\": table rebuilt at degree $((D + 1)), result identical"
else
    bad "deep start with a rebuilt table"
fi

# ---- 4. a checkpoint file as a list (hand-over): copied, resumed; the
#         same command again resumes the receiver's own checkpoint, and
#         after the end copies nothing; an older checkpoint is not replaced
"$T" $C "$W/L1.txt" --m 6 --out "$W/alice" --die-after-blocks 150 \
    > /dev/null 2>&1
rm -f "$(ck alice "${SV[1]}")"*
"$T" $C "$(cs alice "${SV[1]}")" --m 5 --out "$W/bob" --die-after-blocks 60 \
    > "$W/bob1.out" 2> "$W/bob1.err"
"$T" $C "$(cs alice "${SV[1]}")" --m 5 --out "$W/bob" -v > "$W/bob.out" \
    2> "$W/bob.err"
if grep -q "small checkpoint of s=${SV[1]} at degree .* -> .*bob_r" "$W/bob1.err" &&
   grep -q "not copied: .*bob_r.* as far or further" "$W/bob.err" &&
   [ "$(cat "$W/bob.results.txt")" = "$(refline "${SV[1]}")" ] &&
   [ -f "$(cs alice "${SV[1]}")" ] && [ -z "$(ls "$W"/bob_r* 2>/dev/null)" ]; then
    note "alice's .ckps given to bob as a list: copied, resumed at m=5; bob interrupted and the same command again: his own checkpoint resumed, nothing copied; result identical; alice's file untouched"
else
    bad "hand-over of a small checkpoint"
fi
"$T" $C "$(cs alice "${SV[1]}")" --m 5 --out "$W/bob" > "$W/bob3.out" \
    2> "$W/bob3.err"
st=$?
if [ $st -eq 0 ] &&
   grep -q "already finished in .*bob.results.txt; not copied" "$W/bob3.err" &&
   [ -z "$(ls "$W"/bob_r* 2>/dev/null)" ]; then
    note "the same command once bob has finished: not copied, nothing left behind"
else
    bad "hand-over command rerun after the end (status $st)"
fi
"$T" $C "$W/L1.txt" --m 6 --out "$W/carol" --die-after-blocks 50 \
    > /dev/null 2>&1
"$T" $C "$(cs alice "${SV[1]}")" --out "$W/carol" > "$W/carol.out" 2> "$W/carol.err"
st=$?
if [ $st -eq 1 ] && grep -q "exists already, at degree .*(behind" "$W/carol.err"; then
    note "refused when the receiving --out has an older checkpoint of that s"
else
    bad "import over an older checkpoint (status $st)"
fi

# ---- 5. --ckps-threshold above the degree reached: none written
"$T" ${C/--ckps-threshold 0/--ckps-threshold 100000} "$W/L2.txt" --m 6 \
    --out "$W/t" --die-after-blocks 150 > /dev/null 2>&1
if [ -f "$(ck t "${SV[2]}")" ] && ! ls "$W"/t_r*.ckps* > /dev/null 2>&1; then
    note "--ckps-threshold 100000: no small checkpoint below that degree"
else
    bad "--ckps-threshold"
fi

# ---- 6. faults in the rebuild (of the deep start of 3.): caught,
#         results identical
for f in rby:1 rby:40 rbt:1; do
    "$T" $C "$W/deep.txt" --m 6 --no-ckpt --rebuild-from 50 --ec-fault $f \
        --out "$W/f$f" > "$W/f$f.out" 2> "$W/f$f.err"
    if grep -q "EC INJECT" "$W/f$f.err" && grep -q "EC FAIL" "$W/f$f.err" &&
       [ "$(cat "$W/f$f.results.txt")" = "$(refline "${SV[1]}")" ]; then
        note "--ec-fault $f: injected, caught ($(grep -m1 -o 'EC FAIL \[[^]]*\]' "$W/f$f.err")), result identical"
    else
        bad "--ec-fault $f"
    fi
done

# ---- 7. the other build resumes a small checkpoint of this one
if [ -n "$T2" ]; then
    "$T" $C "$W/L2.txt" --m 6 --out "$W/x" --die-after-blocks 150 \
        > /dev/null 2>&1
    rm -f "$(ck x "${SV[2]}")"*
    "$T2" $C "$W/L2.txt" --m 4 --out "$W/x" -v > "$W/x.out" 2> "$W/x.err"
    if grep -q "^Resumed s=${SV[2]} from its small checkpoint" "$W/x.out" &&
       [ "$(cat "$W/x.results.txt")" = "$(refline "${SV[2]}")" ]; then
        note "a small checkpoint of $(basename "$T") resumed by $(basename "$T2") at m=4: result identical"
    else
        bad "cross-build resume of a small checkpoint"
    fi
fi

if [ $fail -eq 0 ]; then
    rm -rf "$W"
    echo "ts_ckps: all PASS"
else
    echo "ts_ckps: $fail FAILURE(S) (files kept in $W)"
    exit 1
fi
