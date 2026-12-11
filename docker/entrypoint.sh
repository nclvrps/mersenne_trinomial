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
echo "Your machine has micro-architecture: " $(/app/microarch)
echo "This container was made for:         " $ARCH
echo ""
echo "If they don't match, programs might crash"
echo ""
echo ""
echo "To add missing Linux packages, first do:"
echo "  sudo apt update"
echo "and then do:"
echo "  sudo apt install <package>"
echo ""

exec "$@"
