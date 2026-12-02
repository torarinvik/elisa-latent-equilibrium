ELISAC ?= elisac-stage1
PYTHON ?= python3

CPU_SOURCES := src/dense.elisa src/noise.elisa src/dense_types.elisa src/dense_activation.elisa src/dense_general.elisa src/dense_alignment.elisa src/dense_blocked.elisa src/dense_transposed.elisa src/dense_bands.elisa src/dense_population.elisa src/dense_descent.elisa src/adam.elisa

# Python loads extension modules named .pyd on Windows and .so elsewhere.
CPU_MODULE := src/elisa_latent_equilibrium/_cpu$(if $(filter Windows_NT,$(OS)),.pyd,.so)

$(CPU_MODULE): $(CPU_SOURCES)
	PYTHON_BIN="$(PYTHON)" "$(ELISAC)" -Wnever-leak=strict -O2 -emit pymodule-so -o "$@" "$<"

.PHONY: test
test: $(CPU_MODULE)
	PYTHONPATH="src$${PYTHONPATH:+:$$PYTHONPATH}" $(PYTHON) -m unittest discover -s tests -v

.PHONY: metal
metal: src/elisa_latent_equilibrium/_metal.dylib

METAL_HOST_SOURCES := src/gpu/metal.elisa src/gpu/metal_host.elisa src/gpu/metal_schedule.elisa src/gpu/objc_runtime.elisa src/gpu/layout.elisa src/noise.elisa src/adam.elisa

build/metal_host.o: $(METAL_HOST_SOURCES)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

# The kernels stay in Metal Shading Language and are compiled on the device from these files.
src/elisa_latent_equilibrium/_metal.dylib: build/metal_host.o src/gpu/layout.h src/gpu/training.h src/gpu/kernels.h
	$(CC) -dynamiclib -o "$@" "$<" -framework Foundation -framework Metal
	mkdir -p src/elisa_latent_equilibrium/_metal_sources
	cp src/gpu/layout.h src/gpu/training.h src/gpu/kernels.h src/elisa_latent_equilibrium/_metal_sources/

# Where the CUDA toolkit keeps cuBLAS.
CUDA_LIBRARIES ?= /usr/local/cuda/lib64
# The oldest GPU generation the kernels must run on.
CUDA_KERNEL_TARGET ?= sm_70
CUDA_HOST_SOURCES := src/gpu/cuda.elisa src/gpu/cuda_host.elisa src/gpu/cuda_driver.elisa src/gpu/layout.elisa src/noise.elisa src/adam.elisa

.PHONY: cuda
cuda: src/elisa_latent_equilibrium/_cuda.so src/elisa_latent_equilibrium/_cuda_kernels.ptx

build/cuda_host.o: $(CUDA_HOST_SOURCES)
	mkdir -p build
	ELISA_STAGE1_PIC=1 "$(ELISAC)" -Wnever-leak=strict -O2 -emit obj -o "$@" "$<"

src/elisa_latent_equilibrium/_cuda.so: build/cuda_host.o
	$(CC) -shared -o "$@" "$<" -L"$(CUDA_LIBRARIES)" -Wl,-rpath,"$(CUDA_LIBRARIES)" -lcublas -lcuda

# Kernel indices are unsigned and bounded by the 32-bit state size the host checks,
# so wrapping arithmetic drops overflow traps the GPU has no use for.
src/elisa_latent_equilibrium/_cuda_kernels.ptx: src/gpu/cuda_kernels.elisa src/gpu/layout.elisa src/noise.elisa src/adam.elisa
	"$(ELISAC)" -Wnever-leak=strict -O2 -foverflow=wrap -mcpu=$(CUDA_KERNEL_TARGET) -emit ptx -o "$@" "$<"
