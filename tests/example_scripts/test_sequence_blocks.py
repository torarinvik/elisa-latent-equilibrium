"""The sequence example learns its synthetic shapes from exact credit over blocks, where Metal can train in blocks."""
import contextlib
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples import sequence_classification  # noqa: E402  (needs the repository root on the path)
from elisa_latent_equilibrium import available_devices  # noqa: E402

# Ten classes, so a network that has learned nothing is right one time in ten.
CHANCE = .1


@unittest.skipUnless("metal" in available_devices(), "block learning runs on Metal")
class SequenceBlocksTests(unittest.TestCase):
    def test_the_example_learns_in_blocks(self):
        arguments = sequence_classification.parser().parse_args(
            ["--blocks", "30", "--device", "metal", "--epochs", "3", "--samples", "800"])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertGreater(sequence_classification.main(arguments), CHANCE + .5)


if __name__ == "__main__":
    unittest.main()
