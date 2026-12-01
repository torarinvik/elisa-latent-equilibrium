"""The classification example learns its clusters, and the devices agree on the result."""
import contextlib
import io
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from examples import classification  # noqa: E402  (needs the repository root on the path)

DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")


class ClassificationExampleTests(unittest.TestCase):
    def accuracy(self, device):
        with contextlib.redirect_stdout(io.StringIO()):
            return classification.main(device)

    def test_the_example_learns_and_the_devices_agree(self):
        on_cpu = self.accuracy("cpu")
        self.assertGreater(on_cpu, .7)
        if DEVICE != "cpu":
            self.assertAlmostEqual(self.accuracy(DEVICE), on_cpu, delta=.02)


if __name__ == "__main__":
    unittest.main()
