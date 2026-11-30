ELISAC ?= elisac-stage1
PYTHON ?= python3

src/elisa_latent_equilibrium/_cpu.so: src/dense.elisa
	PYTHON_BIN="$(PYTHON)" "$(ELISAC)" -Wnever-leak=strict -O2 -emit pymodule-so -o "$@" "$<"

.PHONY: test
test: src/elisa_latent_equilibrium/_cpu.so
	PYTHONPATH="src$${PYTHONPATH:+:$$PYTHONPATH}" $(PYTHON) -m unittest discover -s tests -v

.PHONY: metal
metal: src/elisa_latent_equilibrium/_metal.dylib

src/elisa_latent_equilibrium/_metal.dylib: src/gpu/metal.mm src/gpu/layout.h src/gpu/training.h
	xcrun clang++ -fobjc-arc -std=c++17 -O2 -dynamiclib -framework Foundation -framework Metal $< -o $@
	mkdir -p src/elisa_latent_equilibrium/_metal_sources
	cp src/gpu/layout.h src/gpu/training.h src/elisa_latent_equilibrium/_metal_sources/

NVCC ?= nvcc
CUDA_ARCH ?= native

.PHONY: cuda
cuda: src/elisa_latent_equilibrium/_cuda.so

src/elisa_latent_equilibrium/_cuda.so: src/gpu/cuda.cu src/gpu/layout.h src/gpu/training.h
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) --shared -Xcompiler=-fPIC $< -o $@
