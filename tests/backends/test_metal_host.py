"""The Metal host reports why a trainer could not be created, and trainers share the compiled kernels safely."""
from ctypes import CDLL, c_char_p, c_float, c_uint, c_void_p, create_string_buffer
from pathlib import Path
import sys
import unittest

import elisa_latent_equilibrium
from elisa_latent_equilibrium import MultilayerGLE, _gpu

HOST = Path(elisa_latent_equilibrium.__file__).with_name("_metal.dylib")


@unittest.skipUnless(sys.platform == "darwin" and HOST.exists(), "needs the Metal host; build it with `make metal`")
class MetalHostFailures(unittest.TestCase):
    def create(self, source):
        host = CDLL(str(HOST))
        host.elisa_gpu_create.argtypes = [c_char_p, c_void_p, c_uint, c_void_p]
        host.elisa_gpu_create.restype = c_void_p
        message = create_string_buffer(1024)
        handle = host.elisa_gpu_create(source, (c_float * 4)(), 4, message)
        return handle, message.value.decode(errors="replace")

    def test_source_that_does_not_compile_reports_the_compiler(self):
        handle, message = self.create(b"this is not a shader")
        self.assertIsNone(handle)
        self.assertIn("error", message)

    def test_source_without_the_kernels_is_refused(self):
        handle, message = self.create(b"kernel void unrelated() {}")
        self.assertIsNone(handle)
        self.assertTrue(message)

    def test_kernels_that_do_not_compile_report_the_compiler(self):
        host = CDLL(str(HOST))
        host.elisa_gpu_compile.argtypes = [c_char_p, c_void_p]
        host.elisa_gpu_compile.restype = c_void_p
        message = create_string_buffer(1024)
        self.assertIsNone(host.elisa_gpu_compile(b"this is not a shader", message))
        self.assertIn("error", message.value.decode(errors="replace"))


SETTINGS = dict(dt=.1, tau_m=.4, tau_r=.3, eta=.05)
INPUTS = [[[.5, -.25, 1.]] * 2] * 3
TARGETS = [[[.25, -.5]] * 2] * 3


@unittest.skipUnless(sys.platform == "darwin" and HOST.exists(), "needs the Metal host; build it with `make metal`")
class SharedKernels(unittest.TestCase):
    def test_every_trainer_of_the_process_shares_one_compiled_set(self):
        first = MultilayerGLE.from_widths(2, (3, 4, 2), device="metal")
        _, _, compiled = _gpu._backend("metal")
        self.assertIsNotNone(compiled)
        first.copy()
        self.assertIs(_gpu._backend("metal")[2], compiled)

    def test_a_trainer_outlives_the_compiled_set_it_was_made_from(self):
        native, library, shared = _gpu._backend("metal")
        message = create_string_buffer(1024)
        own = native.elisa_gpu_compile(_gpu._kernel_source("metal", library), message)
        self.assertTrue(own, message.value)
        _gpu._BACKENDS["metal"] = (native, library, own)
        try:
            kept = MultilayerGLE.from_widths(2, (3, 4, 2), device="metal")
        finally:
            _gpu._BACKENDS["metal"] = (native, library, shared)
        # The trainer holds its own references, so it trains on after the set is released.
        native.elisa_gpu_release_compiled(own)
        reference = MultilayerGLE.from_widths(2, (3, 4, 2), device="metal")
        self.assertEqual(kept.train(INPUTS, TARGETS, **SETTINGS), reference.train(INPUTS, TARGETS, **SETTINGS))
        self.assertEqual(kept.state_dict(), reference.state_dict())


if __name__ == "__main__":
    unittest.main()
