#!/usr/bin/env python3
import os
import sys
import argparse

# This illustrates how to use the undocumented "irred" mode of factor.cpp,
# which still exists in factor_ec

# This mode does not have checkpoint/resume functionality,
# and the irred_cpu and irred_gpu programs are much better choices now.

# For example:
#
# $ ./factor_irred.py 859433 170340
# ./tsfactor/factor_ec/factor_ec -m 1 -q 1 -f 0 -skip 859432 -s0 170340 -s1 170341 859433
# This is factor version 3.03
# based on NTL version 11.6.0
# Error checking ENABLED: Gerbicz window 8 block(s), fold modulus x^3904+1
# Using 1 thread(s)
# 170340 irreducible
# Error checking: 0 detection(s) / recovery(ies)

def positive_int(value):
    """Custom type checker for argparse to ensure a positive integer."""
    try:
        ivalue = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not a valid integer.")
    
    if ivalue <= 0:
        raise argparse.ArgumentTypeError(f"'{value}' must be a positive integer (greater than 0).")
    return ivalue

def main():
    parser = argparse.ArgumentParser(
        description="""
Wrapper for factor_ec to output 32-bit residues like irred.

[Bug in original factor.cpp (not the GNU utility), fixed in factor_ec:
if x^r + x^s + 1 is irreducible, then
factor 2.01 will crash with signal 11 (SIGSEGV, segmentation fault)
instead of correctly printing "irreducible".]
"""
    )

    parser.add_argument('r', type=positive_int, 
        help="r > 0"
    )

    parser.add_argument('s', type=positive_int, 
        help="r > s > 0"
    )

    parser.add_argument('--path', '-p', type=str, default="./factor_ec",
        help="path to the 'factor_ec' program"
    )

    args = parser.parse_args()

    r_value = args.r
    s_value = args.s

    if s_value >= r_value:
        parser.error(f"s ({s_value}) must be less than r ({r_value}).")
        
    path_to_factor = args.path

    hardcoded_args = [
        "-m", "1",
        "-q", "1",
        "-f", "0",
        "-skip", f"{r_value - 1}"
    ]

    # Reconstruct the exact string arguments to pass to 'foo'
    new_argv = [
        path_to_factor,
        *hardcoded_args,
        "-s0", str(s_value),
        "-s1", str(s_value + 1),
        str(r_value)
    ]

    try:
        os.execv(path_to_factor, new_argv)
    except OSError as e:
        print(f"Error executing {path_to_factor}: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
