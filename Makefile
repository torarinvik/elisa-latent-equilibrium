ELISAC ?= elisac-stage1
PYTHON ?= python3

src/elisa_latent_equilibrium/_cpu.so: src/dense.elisa
	PYTHON_BIN="$(PYTHON)" "$(ELISAC)" -Wnever-leak=strict -O2 -emit pymodule-so -o "$@" "$<"

.PHONY: test
test: src/elisa_latent_equilibrium/_cpu.so
	PYTHONPATH="src$${PYTHONPATH:+:$$PYTHONPATH}" $(PYTHON) -m unittest discover -s tests -v
