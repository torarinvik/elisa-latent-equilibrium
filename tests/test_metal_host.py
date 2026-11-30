"""The Metal host reports why a trainer could not be created instead of stopping the process."""
from ctypes import CDLL, c_char_p, c_float, c_uint, c_void_p, create_string_buffer
from pathlib import Path
import sys
import unittest

import elisa_latent_equilibrium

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


if __name__ == "__main__":
    unittest.main()
