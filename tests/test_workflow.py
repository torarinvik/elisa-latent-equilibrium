"""Starting weights drawn from a seed."""
from math import sqrt
import unittest

from elisa_latent_equilibrium import DenseGLE


class InitializationTests(unittest.TestCase):
    def test_glorot_weights_stay_within_their_limit_and_repeat_with_the_seed(self):
        layer = DenseGLE.initialized(1, 30, 20, seed=4)
        limit = sqrt(6 / 50)
        self.assertTrue(all(abs(weight) <= limit for weight in layer.weights))
        self.assertEqual(list(layer.weights), list(DenseGLE.initialized(1, 30, 20, seed=4).weights))
        self.assertNotEqual(list(layer.weights), list(DenseGLE.initialized(1, 30, 20, seed=5).weights))

    def test_he_weights_have_the_rectifier_deviation(self):
        layer = DenseGLE.initialized(1, 200, 100, initialization="he", seed=2)
        deviation = sqrt(sum(weight * weight for weight in layer.weights) / len(layer.weights))
        self.assertAlmostEqual(deviation, sqrt(2 / 200), delta=.005)

    def test_uniform_weights_need_a_scale_and_backward_weights_can_be_drawn(self):
        with self.assertRaises(ValueError):
            DenseGLE.initialized(1, 3, 2, initialization="uniform")
        layer = DenseGLE.initialized(1, 3, 2, initialization="uniform", scale=.1, seed=0,
                                     backward_initialization="uniform", activation="relu")
        self.assertTrue(all(abs(weight) <= .1 for weight in layer.weights))
        self.assertEqual(len(layer.backward_weights), 6)
        self.assertEqual(layer.activation, "relu")
        with self.assertRaises(ValueError):
            DenseGLE.initialized(1, 3, 2, initialization="orthogonal")


if __name__ == "__main__":
    unittest.main()
