from array import array
from math import isclose
import os
from random import Random
import unittest

from elisa_latent_equilibrium import DenseGLE, GLEPopulation, MultilayerGLE


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
WIDTHS = (3, 5, 4, 2)
BATCH, STEPS, NETWORKS = 4, 6, 5
OPTIONS = dict(dt=.25, tau_m=2., tau_r=1., eta=.05)


def network(seed):
    random = Random(seed)
    return MultilayerGLE(DenseGLE(BATCH, inputs, outputs,
                                  [random.uniform(-.5, .5) for _ in range(inputs * outputs)])
                         for inputs, outputs in zip(WIDTHS, WIDTHS[1:]))


def chunks(seed, width):
    random = Random(seed)
    return [[[[random.uniform(-1., 1.) for _ in range(width)] for _ in range(BATCH)]
             for _ in range(STEPS)] for _ in range(NETWORKS)]


class PopulationTests(unittest.TestCase):
    def test_each_network_trains_as_it_would_alone(self):
        for options in (OPTIONS, dict(OPTIONS, weight_decay=.3)):
            with self.subTest(options=options):
                self.check_each_network_trains_as_it_would_alone(options)

    def check_each_network_trains_as_it_would_alone(self, options):
        inputs, targets = chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1])
        population = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        alone = [network(seed) for seed in range(NETWORKS)]
        for _ in range(3):
            together = population.train(inputs, targets, **options)
            apart = [member.train(chunk, target, **options)
                     for member, chunk, target in zip(alone, inputs, targets)]
            self.assertEqual(len(together), NETWORKS)
            for actual, expected in zip(together, apart):
                self.assertTrue(isclose(actual, expected, rel_tol=1e-5, abs_tol=1e-7), (actual, expected))
        for checkpoint, member in zip(population.state_dicts(), alone):
            for actual, expected in zip(checkpoint["layers"], member.state_dict()["layers"]):
                for field in ("weights", "bias", "rates", "errors", "feedback"):
                    for x, y in zip(actual[field], expected[field]):
                        self.assertTrue(isclose(x, y, rel_tol=1e-4, abs_tol=1e-6), (field, x, y))

    def test_packed_buffers_and_checkpoints(self):
        inputs, targets = chunks(3, WIDTHS[0]), chunks(4, WIDTHS[-1])
        def packed(values, width):
            flat = array("f", (x for chunk in values for frame in chunk for row in frame for x in row))
            return memoryview(flat.tobytes()).cast("f", (NETWORKS, STEPS, BATCH, width))
        first = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        second = GLEPopulation((network(seed) for seed in range(NETWORKS)), device=DEVICE)
        nested = first.train(inputs, targets, **OPTIONS)
        buffered = second.train(packed(inputs, WIDTHS[0]), packed(targets, WIDTHS[-1]), **OPTIONS)
        self.assertEqual(nested, buffered)
        resumed = GLEPopulation.from_state_dicts(first.state_dicts(), device=DEVICE)
        for actual, expected in zip(resumed.train(inputs, targets, **OPTIONS),
                                    second.train(inputs, targets, **OPTIONS)):
            self.assertTrue(isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8))

    def test_rejects_mismatched_networks_and_chunks(self):
        other = MultilayerGLE([DenseGLE(BATCH, 3, 2, [0.] * 6)])
        with self.assertRaisesRegex(ValueError, "share one shape"):
            GLEPopulation([network(0), other], device=DEVICE)
        with self.assertRaisesRegex(ValueError, "at least one"):
            GLEPopulation([], device=DEVICE)
        population = GLEPopulation([network(0), network(1)], device=DEVICE)
        with self.assertRaisesRegex(ValueError, "expects 2 networks"):
            population.train(chunks(1, WIDTHS[0]), chunks(2, WIDTHS[-1]), **OPTIONS)


if __name__ == "__main__":
    unittest.main()
