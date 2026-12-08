-include ../../config.mk

INCLUDES = -I ../../include -I ../../src -I ../src -I ../include

UNIVERSE_FLAGS ?=

# ---------- direct-header tests (no engine, acpp compile) ----------
test_push: test_push_variant.cpp
	$(ACPP) $(COMMON_FLAGS) $(INCLUDES) -o test_push test_push_variant.cpp $(LIBS) $(LDFLAGS)
	./test_push
	rm test_push

test_poisson: test_poisson_variant.cpp
	$(ACPP) $(COMMON_FLAGS) $(INCLUDES) -o test_poisson test_poisson_variant.cpp $(USE_BACKENDS) $(LIBS) $(LDFLAGS)
	./test_poisson
	rm test_poisson

test_body: test_body.cpp
	$(ACPP) $(COMMON_FLAGS) $(INCLUDES) -o test_body test_body.cpp $(LIBS) $(LDFLAGS)
	./test_body
	rm test_body

# ---------- physics cases (C interface + psumrt.so) ----------

tsi: tsi.cpp ../bin/psumrt.so
	$(CXX) -o tsi tsi.cpp ../bin/psumrt.so -Wl,-rpath,$(abspath ../bin) -std=c++20 -O2 $(INCLUDES)

sheath: sheath.cpp ../bin/psumrt.so
	$(CXX) -o sheath sheath.cpp ../bin/psumrt.so -Wl,-rpath,$(abspath ../bin) -std=c++20 -O2 $(INCLUDES)

sphere_rz: sphere_rz.cpp ../bin/psumrt.so
	$(CXX) -o sphere_rz sphere_rz.cpp ../bin/psumrt.so -Wl,-rpath,$(abspath ../bin) -std=c++20 -O2 $(INCLUDES)

# ---------- the C interface, checked against psumrt.so ----------

test_errors: test_errors.cpp ../bin/psumrt.so
	$(CXX) -o test_errors test_errors.cpp ../bin/psumrt.so -Wl,-rpath,$(abspath ../bin) -std=c++20 -O2 $(INCLUDES)

test_particle_boundary: test_particle_boundary.cpp ../bin/psumrt.so
	$(CXX) -o test_particle_boundary test_particle_boundary.cpp ../bin/psumrt.so -Wl,-rpath,$(abspath ../bin) -std=c++20 -O2 $(INCLUDES)

test_boundary_charge: test_boundary_charge.cpp ../bin/psumrt.so
	$(CXX) -o test_boundary_charge test_boundary_charge.cpp ../bin/psumrt.so -Wl,-rpath,$(abspath ../bin) -std=c++20 -O2 $(INCLUDES)

# ---------- aggregate ----------
AGGREGATE_TARGETS = check

check: tsi sheath sphere_rz test_push test_poisson test_body test_errors test_particle_boundary test_boundary_charge
	./tsi && ./sheath 2000 && ./sphere_rz && ./test_errors && ./test_particle_boundary && ./test_boundary_charge

.PHONY: check test_push test_poisson test_body
