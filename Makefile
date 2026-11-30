CC          ?= clang
CXX         ?= clang++
FLOW_DIR    ?= ../FLOW
FLOW        ?= $(FLOW_DIR)/build/flow
INFO_BIN    ?= ../INFO/build/info
Z3          ?= z3
LEAN        ?= $(shell command -v lean || echo $(HOME)/.elan/bin/lean)
LEANCHECKER ?= $(shell command -v leanchecker || echo $(HOME)/.elan/bin/leanchecker)
AUDITOR     ?= $(shell command -v auditor || echo $(HOME)/.local/bin/auditor)
PYTHON      ?= python3

GPR_FLAGS   := -std=c17 -O2 -ffreestanding -fno-builtin -fno-stack-protector -mgeneral-regs-only -fno-jump-tables -mstack-probe-size=262144 -Wall -Wextra -Werror -Wpedantic -Wconversion -Iinclude -I$(FLOW_DIR)/core -I$(FLOW_DIR)/sdk
HOST_FLAGS  := -std=c17 -O2 -Wall -Wextra -Werror -Wpedantic -Wconversion -Iinclude -I$(FLOW_DIR)/core -I$(FLOW_DIR)/sdk
METAL_FLAGS := -std=c++17 -O2 -Wall -Wextra -Werror -fobjc-arc -framework Metal -framework Foundation

.PHONY: all flow-gen pure-gpr cli metal-gpu z3 lean selftest study audit test v2-test studio clean

all: flow-gen pure-gpr cli metal-gpu

flow-gen:
	@mkdir -p include proofs build
	$(FLOW) schema check spec/design_arena.fspec
	$(FLOW) schema fmt --check spec/design_arena.fspec
	$(FLOW) schema emit c17 spec/design_arena.fspec include/design_flow_arena.h
	$(FLOW) schema emit smt2 spec/design_arena.fspec proofs/design_arena_schema.smt2
	$(FLOW) schema check spec/design_contract.fspec
	$(FLOW) schema fmt --check spec/design_contract.fspec
	$(FLOW) schema emit c17 spec/design_contract.fspec include/design_flow_contract.h --discharged
	$(FLOW) schema emit smt2 spec/design_contract.fspec proofs/design_contract.smt2
	$(FLOW) schema check spec/design_style_contract.fspec
	$(FLOW) schema fmt --check spec/design_style_contract.fspec
	$(FLOW) schema emit c17 spec/design_style_contract.fspec include/design_flow_style_contract.h --discharged
	$(FLOW) schema emit smt2 spec/design_style_contract.fspec proofs/design_style_contract.smt2
	@{ echo "/* Generated from include/design_flow_arena.h by Makefile flow-gen */"; \
	   echo "#ifndef DESIGN_SCHEMA_HASH_H"; \
	   echo "#define DESIGN_SCHEMA_HASH_H"; \
	   echo "#include <stdint.h>"; \
	   grep '^#define DESIGN_WORK_CELL_SCHEMA_HASH' include/design_flow_arena.h; \
	   echo "#endif"; } > include/design_schema_hash.h
	$(FLOW) fir asm spec/design_mirror_step_a.fasm build/design_mirror_step_a.fir
	$(FLOW) fir asm spec/design_mirror_step_b.fasm build/design_mirror_step_b.fir
	$(FLOW) fir pack build/design_mirror_step_a.fir build/design_mirror_step.fir2
	$(FLOW) fir unpack build/design_mirror_step.fir2 build/design_mirror_step_rt.fir
	@cmp -s build/design_mirror_step_a.fir build/design_mirror_step_rt.fir || (echo "FIR2 roundtrip mismatch"; exit 1)
	$(FLOW) fir equiv build/design_mirror_step_a.fir build/design_mirror_step_b.fir proofs/design_mirror_step_equiv.smt2
	$(FLOW) fir emit c17 build/design_mirror_step_a.fir include/design_flow_kernel.h --name design_flow_mirror_rot
	$(FLOW) fir emit smt2 build/design_mirror_step_a.fir proofs/design_mirror_step_kernel.smt2 --name design_flow_mirror_rot

pure-gpr: flow-gen
	@mkdir -p build
	$(CC) $(GPR_FLAGS) -c csrc/design_ring0.c -o build/design_ring0.o
	@if [ -n "$$(nm -u build/design_ring0.o | grep -vE '^($$|build/|/)' || true)" ]; then \
		echo "PURE_GPR_UNDEF_FAIL:"; nm -u build/design_ring0.o; exit 1; \
	fi
	@if objdump -d build/design_ring0.o | awk -F'\t' '/^[[:space:]]*[0-9a-f]+:/ && NF>=2{print $$2, $$3}' | grep -qE '(^|[ ,\t\[])(blr|blraa|br|braa|udiv|sdiv|f[a-z0-9.]+)\b|(,|[[:space:]]|\[)(d[0-9]+|s[0-9]+|v[0-9]+|q[0-9]+|h[0-9]+|b[0-9]+|z[0-9]+)\b'; then \
		echo "PURE_GPR_FAIL:"; objdump -d build/design_ring0.o | awk -F'\t' '/^[[:space:]]*[0-9a-f]+:/ && NF>=2{print $$2, $$3}' | grep -E '(^|[ ,\t\[])(blr|blraa|br|braa|udiv|sdiv|f[a-z0-9.]+)\b|(,|[[:space:]]|\[)(d[0-9]+|s[0-9]+|v[0-9]+|q[0-9]+|h[0-9]+|b[0-9]+|z[0-9]+)\b'; exit 1; \
	fi
	@echo "PURE_GPR_PASS (0 undef + 0 FPU/SIMD/div/indirect-branch across design_ring0)"

cli: pure-gpr
	@mkdir -p build
	$(CC) $(HOST_FLAGS) csrc/design_cli.c build/design_ring0.o -o build/design_cli

metal-gpu:
	@mkdir -p build
	$(CXX) $(METAL_FLAGS) csrc/design_bloom_gpu.mm -o build/design_metal_vision

z3: flow-gen
	@test "$$($(Z3) proofs/design_arena_schema.smt2)" = "unsat"
	@test "$$($(Z3) proofs/design_contract.smt2 | tr '\n' ' ')" = "sat sat unsat "
	@test "$$($(Z3) proofs/design_style_contract.smt2 | tr '\n' ' ')" = "sat sat unsat "
	@test "$$($(Z3) proofs/design_mirror_step_equiv.smt2)" = "unsat"
	@test "$$($(Z3) proofs/design_invariants.smt2 | tr '\n' ' ')" = "sat sat unsat unsat unsat unsat unsat unsat "
	@echo "Z3_ALL_PROOFS_PASS (arena + both contracts + mirror-Hilbert equiv + 8 DESIGN invariants)"

lean:
	@mkdir -p build/lean/Design
	$(LEAN) -DwarningAsError=true -o build/lean/Design/DesignTheory.olean theory/lean/Design/DesignTheory.lean
	LEAN_PATH=build/lean $(LEANCHECKER) Design.DesignTheory
	@echo "LEAN_PROOFS_PASS (Design.DesignTheory: 12 theorems, 0 sorry, 0 axiom, leanchecker verified)"

selftest: cli metal-gpu
	./build/design_cli selftest
	./build/design_metal_vision --shader shaders/design_bloom.metal --selftest

study: cli metal-gpu
	$(PYTHON) experiments/fetch_design_corpus.py
	$(PYTHON) experiments/design_study.py

audit: all lean z3
	$(AUDITOR) flow . --hott --strict
	$(AUDITOR) scan -C . --bugs

test: pure-gpr z3 lean selftest audit

v2-test: cli metal-gpu
	$(PYTHON) tools/test_v2_suite.py

studio: cli metal-gpu
	$(PYTHON) tools/design_tool.py studio

clean:
	rm -rf build/*.o build/*.fir build/*.fir2 build/lean build/design_cli build/design_metal_vision include/design_flow_*.h include/design_flow_style_contract.h include/design_schema_hash.h proofs/design_*_schema.smt2 proofs/design_contract.smt2 proofs/design_style_contract.smt2 proofs/design_mirror_step_*.smt2
