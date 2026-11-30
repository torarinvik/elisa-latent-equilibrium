ELISAC ?= elisac-stage1
PYTHON ?= python3

elisa_latent_equilibrium/_cpu.so: elisa_latent_equilibrium/dense.elisa
	PYTHON_BIN="$(PYTHON)" "$(ELISAC)" -Wnever-leak=strict -O2 -emit pymodule-so -o "$@" "$<"

.PHONY: test
test: elisa_latent_equilibrium/_cpu.so
	$(PYTHON) -m unittest discover -s tests -v
