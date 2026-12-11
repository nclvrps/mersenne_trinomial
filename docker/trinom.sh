#!/bin/bash

# Parse the two known options
G_FLAG=0
L_FLAG=0
W_ARG=""

while getopts ":GLw:" opt; do
  case $opt in
    G) G_FLAG=1 ;;
    L) L_FLAG=1 ;;
    w) W_ARG="$OPTARG" ;;   # capture the argument here
    :) echo "Option -$OPTARG requires an argument" >&2; exit 1 ;;
    \?) echo "Invalid option: -$OPTARG" >&2; exit 1 ;;
  esac
done
shift $((OPTIND - 1))   # remove the options we just processed

# Require at least two positional arguments
if [ $# -lt 2 ]; then
  echo "Usage: $0 [-G] [-L] [-w N] prefix range [range ...]" >&2
  echo ""
  echo "    Appends factoring results"
  echo "    to <prefix>_CPU.results.txt"
  echo "    or <prefix>_GPU.results.txt if -G flag is set"
  echo ""
  echo "    (existing results in that file won't be redone)"
  echo ""
  echo "   -G    run the fast GPU version of the program instead of the CPU version"
  echo "   -L    create a logfile named <prefix>_CPU.log or ..._GPU.log"
  echo "   -w N  run N workers (CPU default = 1; GPU default = auto-selected)"
  exit 1
fi

out_prefix="$1"

if [[ "$G_FLAG" -eq 0 ]]; then
    program=tsfactor_cpu
    out_prefix=${out_prefix}_CPU
    if [[ $out_prefix == ${out_prefix%_CPU} ]]; then
        out_prefix=${out_prefix}_CPU
    fi
else
    program=tsfactor_gpu
    if [[ $out_prefix == ${out_prefix%_GPU} ]]; then
        out_prefix=${out_prefix}_GPU
    fi
fi

# Build the --range arguments
if [[ "$W_ARG" == "" ]]; then
    cmd=("$program" "136279841" "/app/unmerged_results.txt" "/app/out55.survivors.txt" "-u" "55" "-v" "-v" "-v" "--out" "$out_prefix")
else
    cmd=("$program" "136279841" "/app/unmerged_results.txt" "/app/out55.survivors.txt" "-u" "55" "-v" "-v" "-v" "--out" "$out_prefix" "--workers" "$W_ARG")
fi

if [[ "$G_FLAG" -eq 0 ]]; then
    cmd+=("--intervals" "1")
fi

shift                       # drop $1

for arg in "$@"; do
  cmd+=("--range" "$arg")
done

# (optional) do something with the flags
if [ "$L_FLAG" -eq 1 ]; then
    "${cmd[@]}" 2>&1 | tee -i -a ${out_prefix}.log
else
    "${cmd[@]}"
fi
