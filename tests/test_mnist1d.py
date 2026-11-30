"""MNIST-1D, when its data file is at hand: the sequence example learns it and the devices agree."""
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from examples import sequence_classification  # noqa: E402  (needs the repository root on the path)

DATA = os.environ.get("ELISA_MNIST1D_DATA")
DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
# Ten classes, so a network that has learned nothing is right one time in ten.
CHANCE = .1


@unittest.skipUnless(DATA, "set ELISA_MNIST1D_DATA to the MNIST-1D pickle to run this")
class MNIST1DTests(unittest.TestCase):
    def accuracy(self, device):
        arguments = sequence_classification.parser().parse_args(
            ["--data", DATA, "--epochs", "4", "--device", device])
        return sequence_classification.main(arguments)

    def test_the_example_learns_and_the_devices_agree(self):
        on_cpu = self.accuracy("cpu")
        self.assertGreater(on_cpu, CHANCE + .05)
        if DEVICE != "cpu":
            self.assertAlmostEqual(self.accuracy(DEVICE), on_cpu, delta=.03)


if __name__ == "__main__":
    unittest.main()
