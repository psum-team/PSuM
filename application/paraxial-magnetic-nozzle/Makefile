-include ../../config.mk

# Host (CPU-only) build. The executable runs kernels on the OpenMP host
# backend (select with ACPP_VISIBILITY_MASK=omp at runtime).
nozzle: nozzle.cpp $(FIELD_SOLVER_BIN)/registry.o $(FIELD_SOLVER_BIN)/impls.o $(USE_COMPRESSION)
	$(ACPP) $(COMMON_FLAGS) $(CPPFLAGS) $(CXXFLAGS) -I ../../include $< \
		$(USE_BACKENDS) $(LIBS) $(LDFLAGS) -o $@

# GPU-capable build (`make nozzle-gpu` or `make gpu`). One binary covers
# every visible backend; pick the device at runtime, e.g.
#   ACPP_VISIBILITY_MASK=cuda ./nozzle-gpu collision 100 smoke_gpu 200
#   ACPP_VISIBILITY_MASK=omp  ./nozzle-gpu collision 100 smoke_cpu 200
# The AdaptiveCpp single-pass "generic" target is used by default. To
# compile device code directly for a specific CUDA architecture instead,
# override ACPP_GPU_FLAGS, e.g.:
#   make nozzle-gpu ACPP_GPU_FLAGS="--acpp-targets=cuda:sm_89" \
#        COMMON_FLAGS="-O3 -std=c++20 -fopenmp=libomp"
ACPP_GPU_FLAGS ?= --acpp-targets=generic

nozzle-gpu: nozzle.cpp $(FIELD_SOLVER_BIN)/registry.o $(FIELD_SOLVER_BIN)/impls.o $(USE_COMPRESSION)
	$(ACPP) $(COMMON_FLAGS) $(CPPFLAGS) $(CXXFLAGS) $(ACPP_GPU_FLAGS) -I ../../include $< \
		$(USE_BACKENDS) $(LIBS) $(LDFLAGS) -o $@

.PHONY: clean gpu
gpu: nozzle-gpu

clean:
	rm -f nozzle nozzle-gpu
