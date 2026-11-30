-include ../../config.mk

nozzle: nozzle.cpp $(FIELD_SOLVER_BIN)/registry.o $(FIELD_SOLVER_BIN)/impls.o $(USE_COMPRESSION)
	$(ACPP) $(COMMON_FLAGS) $(CPPFLAGS) $(CXXFLAGS) -I ../../include $< \
		$(USE_BACKENDS) $(LIBS) $(LDFLAGS) -o $@

clean:
	rm -f nozzle

.PHONY: clean
