# irred 1.0 — what to run on the real machine (round 6)

A very small round. Every program in the repository now has `--version`,
and irred is called 1.0, the first release. The change:
* `--version` prints the version and exits;
* `-?` is a third spelling of `--help`.

The squaring code, the checks and the checkpoint format are those of 0.24,
so a 0.24 checkpoint resumes.

Everything below runs in `irred/` of the repository.

## 1. Build, selftests, versions (a few minutes)

    cd irred
    make
    make selftest        # eight lines "selftest passed"
    build/irred_gpu --selftest | tail -1
    build/irred_cpu --version
    build/irred_gpu --version
    build/irred_cpu -? | head -2

Expect:

    irred_cpu 1.0 (20261130, CPU build)
    irred_gpu 1.0 (20261130, GPU build)

The last command prints the usage with no error.

No GPU tests and no long runs are needed this round.

## 2. What to send back

* The two version lines.
* Anything unexpected.
