#!/usr/bin/env bash
set -e

echo ""
echo "Programs are in /usr/local/bin"
echo "   check-ntl"
echo "   coarse_sieve"
echo "   irred_cpu, irred_gpu"
echo "   tsfactor_cpu, tsfactor_gpu"
echo ""
echo ""
echo "Make sure that you are running the container image"
echo "that is compiled for your microarchitecture:"
echo "  Zen 3, Zen 4, Zen 5, Haswell, Skylake"
echo ""
echo "This machine is:" $(/app/microarch)
echo ""
echo ""
echo "To add missing Linux packages, first do:"
echo "  sudo apt update"
echo "and then do:"
echo "  sudo apt install <package>"
echo ""

exec "$@"
