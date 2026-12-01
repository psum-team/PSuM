# PSuM C runtime library: builds bin/psumrt.so from src/psum_runtime.cpp.
#   make            - build bin/psumrt.so
#   make UNIVERSE_FLAGS='-DPSUM_DIM_MASK=1 -DPSUM_E_ORDER=2' - custom universe
# The library links three objects build.sh makes first, src/field_solver/bin/impls.o and registry.o
# and src/serialization/bin/lzma_vendor.o: run build.sh, in either mode, before make here.
-include ../config.mk

INCLUDES = -I ../include -I ../src -I src -I include

ACPP ?= acpp

UNIVERSE_FLAGS ?=

bin/psumrt.so: src/psum_runtime.cpp
	mkdir -p bin
	$(ACPP) $(COMMON_FLAGS) -fPIC $(INCLUDES) -shared -Wl,-Bsymbolic -Wl,-soname,psumrt.so -o bin/psumrt.so src/psum_runtime.cpp \
		$(USE_BACKENDS) $(LIBS) $(LDFLAGS) $(UNIVERSE_FLAGS)

.PHONY: all
all: bin/psumrt.so

# make 'USE_RUNTIME' visible outside of makefile
.PHONY: print-use-runtime
print-use-runtime:
	@echo $(USE_RUNTIME)
