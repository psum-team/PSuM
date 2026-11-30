-include ../../config.mk
PYPSUM_VENV ?= ${PROJECT_ROOT}/.pypsum_venv

INCLUDES = -I ../../include -I ../../src -I ../../third_party -I ../../../

py_test: test_mas.py
	. $(PYPSUM_VENV)/bin/activate && python3 test_mas.py
	rm *.mas

py_interop: test_interop_cpp_py.cpp
	. $(PYPSUM_VENV)/bin/activate && $(ACPP) $(COMMON_FLAGS) -o test_interop test_interop_cpp_py.cpp $(INCLUDES) $(LIBS) $(LDFLAGS) && ./test_interop
	rm test_interop

# Verify the installed package actually imports and exposes the extension.
# Requires the extension to have been built (pypsum/build.sh) and
# the package installed into the venv.
py_import:
	. $(PYPSUM_VENV)/bin/activate && python3 -c "import pypsum; assert pypsum.MasFile is not None; print('pypsum import OK:', pypsum.MasFile)"

test: py_import py_test py_interop py_capi

# capi.py's declarations against the C header, through the compiler. Nothing is loaded and the
# switch is not asked: the declarations are compared with the header whether or not the part of
# pypsum built on the runtime is switched on.
py_capi:
	. $(PYPSUM_VENV)/bin/activate && python3 check_capi.py

# make 'USE_RUNTIME_PYTHON' visible outside of makefile, as runtime/makefile does for USE_RUNTIME:
# pypsum/build.sh reads the switch this way
print-use-runtime-python:
	@echo $(USE_RUNTIME_PYTHON)

.PHONY: py_test py_interop py_import py_capi print-use-runtime-python test
