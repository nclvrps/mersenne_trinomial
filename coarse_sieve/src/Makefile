# GF(2) trinomial factor search: CPU references + CUDA implementations
# CPU tools need only g++; CUDA tools need nvcc (CUDA 11+, sm_60+).
# Works both from the source tree (sieve/ cantor/ stage2/ common/) and
# from a flat directory containing all files.

CXX      ?= g++
NVCC     ?= nvcc
CXXFLAGS ?= -O2 -march=native -Wall -Wextra
# -Xcompiler -march=native: newer GCC (13+) hard-errors on the PCLMUL/
# SSE4.1 always_inline intrinsics in gf2_cantor_core.h unless host ISA
# flags are enabled (alternative: -Xcompiler -mpclmul,-msse4.1).
# Without them the code now compiles anyway via the slower portable
# carry-less-multiply fallback.
NVFLAGS  ?= -O3 -arch=native -Xcompiler -march=native
INC       = -I. -Icommon

NVFLAGS_FAT ?= -O3 -Xcompiler -march=native \
  -gencode arch=compute_75,code=sm_75 \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  -gencode arch=compute_100,code=sm_100 \
  -gencode arch=compute_103,code=sm_103 \
  -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_121,code=sm_121 \
  -gencode arch=compute_120,code=compute_120

vpath %.cpp . sieve cantor
vpath %.cu  . sieve cantor stage2 scan
vpath %.h   . common

CPU  = gf2_dlog_selftest
CUDA = coarse_sieve

all: cpu cuda
cpu: $(CPU)
cuda: $(CUDA)

# host self-test of the discrete-log engines used by coarse_sieve
# (gf2_dlog.h needs C++17: the bit-sliced arithmetic is expanded by folds)
gf2_dlog_selftest: gf2_dlog_selftest.cpp gf2_dlog.h gf2_wide_field.h gf2_wide_setup.h
	$(CXX) $(CXXFLAGS) -std=c++17 $(INC) -o $@ $<

# (116 kernel instantiations: expect ~6 minutes; -pthread for the
# watchdog thread, round 8)
coarse_sieve: coarse_sieve.cu gf2_wide_field.h gf2_wide_setup.h gf2_dlog.h
	$(NVCC) $(NVFLAGS) -std=c++17 $(INC) -o $@ $< -Xcompiler -pthread

# Compile for all modern GPUs (takes longer)
coarse_sieve_fat: coarse_sieve.cu gf2_wide_field.h gf2_wide_setup.h gf2_dlog.h
	$(NVCC) $(NVFLAGS_FAT) -std=c++17 $(INC) -o $@ $< -Xcompiler -pthread

# the diagnostic build of round 8: per-phase timing of the batched kernel
coarse_sieve_prof: coarse_sieve.cu gf2_wide_field.h gf2_wide_setup.h gf2_dlog.h
	$(NVCC) $(NVFLAGS) -std=c++17 -DCOARSE_PHASE_TIMING $(INC) -o $@ $< -Xcompiler -pthread

# Functional single-threaded CPU emulation of the CUDA programs (no GPU
# needed): kernel launches become sequential loops via cuda_emul.h
# (round 12: in the top-level include/, shared with tsfactor and irred).
# Useful for validating changes before spending GPU time.
SHARED = ../../include
SEDLAUNCH = sed -E 's/([A-Za-z_][A-Za-z0-9_]*)<<<([^>]*)>>>/EMUL_LAUNCH(\1, \2)/g; s/__device__ __forceinline__/static inline/'

emul-%:
	mkdir -p build_emul
	for h in gf2_small_field.h gf2_field_setup.h gf2_cantor_core.h gf2_cantor_engine.h cuda_emul.h; do \
	  cp $$(ls common/$$h 2>/dev/null || ls $$h 2>/dev/null || ls $(SHARED)/$$h) build_emul/; done
	$(SEDLAUNCH) $$(ls common/gf2_cantor_cuda.h 2>/dev/null || ls gf2_cantor_cuda.h) > build_emul/gf2_cantor_cuda.h
	$(SEDLAUNCH) $$(ls common/gf2_trinomial_cuda.h 2>/dev/null || ls gf2_trinomial_cuda.h) > build_emul/gf2_trinomial_cuda.h
	printf '#pragma once\n#include "cuda_emul.h"\n' > build_emul/cuda_runtime.h
	$(SEDLAUNCH) $$(find . sieve cantor stage2 -maxdepth 1 -name '$*.cu' 2>/dev/null | head -1) > build_emul/$*.cpp
	$(CXX) $(CXXFLAGS) -x c++ -Ibuild_emul -o build_emul/$* build_emul/$*.cpp

# coarse_sieve.cu (C++17, the u64 field headers and gf2_dlog.h)
emul-coarse_sieve:
	mkdir -p build_emul
	for h in gf2_wide_field.h gf2_wide_setup.h gf2_dlog.h cuda_emul.h; do \
	  cp $$(ls common/$$h 2>/dev/null || ls $$h 2>/dev/null || ls $(SHARED)/$$h) build_emul/; done
	printf '#pragma once\n#include "cuda_emul.h"\n' > build_emul/cuda_runtime.h
	$(SEDLAUNCH) $$(find . sieve -maxdepth 1 -name 'coarse_sieve.cu' 2>/dev/null | head -1) > build_emul/coarse_sieve.cpp
	$(CXX) $(CXXFLAGS) -std=c++17 -x c++ -Ibuild_emul -pthread -o build_emul/coarse_sieve build_emul/coarse_sieve.cpp

emultest: emul-coarse_sieve
	./build_emul/coarse_sieve --selftest

clean:
	rm -rf $(CPU) $(CUDA) build_emul
.PHONY: all cpu cuda clean emultest
