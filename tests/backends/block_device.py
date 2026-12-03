"""The GPU the block-learning tests train on: the device under test where it is CUDA or ROCm, else Metal."""
import os
from pathlib import Path
import sys

import elisa_latent_equilibrium

_PACKAGE = Path(elisa_latent_equilibrium.__file__).parent
_TESTED = os.environ.get("ELISA_TEST_DEVICE", "cpu")
BLOCK_DEVICE = _TESTED if _TESTED in ("cuda", "rocm") else "metal"
# What each backend needs built to learn in blocks: its host, and the block kernels its device compiles.
_BUILT = {"metal": ("_metal.dylib", "_metal_sources/block_kernels.metal"),
          "cuda": ("_cuda.so", "_cuda_block_kernels.ptx"), "rocm": ("_rocm.so", "_rocm_block_kernels.hsaco")}
_PLATFORM = {"metal": "darwin", "cuda": "linux", "rocm": "linux"}
BLOCKS_BUILT = (sys.platform.startswith(_PLATFORM[BLOCK_DEVICE])
                and all((_PACKAGE / name).exists() for name in _BUILT[BLOCK_DEVICE]))
NOT_BUILT = f"needs the {BLOCK_DEVICE} host and its block kernels; build them with `make {BLOCK_DEVICE}`"
