"""The Gauss-Newton step of block learning: the damped Kronecker-factored step, its floor and its bound."""
import unittest

try:
    import numpy
except ImportError:
    numpy = None

from elisa_latent_equilibrium._gpu_training._curvature import Curvature, Preconditioner

# Two layers, as (outputs, inputs): each gradient holds a layer's weights, then its biases.
SHAPES = [(3, 2), (2, 3)]
SIZE = sum(outputs * (inputs + 1) for outputs, inputs in SHAPES)


def gradient(seed):
    return numpy.random.default_rng(seed).standard_normal(SIZE).astype(numpy.float32)


def layer_steps(values):
    """Each layer's part of a step, as a matrix of outputs by inputs and one: the weights', then the biases'."""
    first, values = 0, numpy.asarray(values, dtype=numpy.float64)
    for outputs, inputs in SHAPES:
        weights = values[first:first + outputs * inputs].reshape(outputs, inputs)
        bias = values[first + outputs * inputs:first + outputs * (inputs + 1)]
        yield numpy.concatenate([weights, bias[:, None]], axis=1)
        first += outputs * (inputs + 1)


def probed(**options):
    """A curvature that has taken three probes."""
    curvature = Curvature(SHAPES, damping=.5, decay=.9, **options)
    for seed in range(3):
        curvature.probe(gradient(seed))
    return curvature


@unittest.skipUnless(numpy is not None, "the Gauss-Newton step needs NumPy")
class CurvatureTests(unittest.TestCase):
    def test_the_step_is_the_damped_kronecker_step(self):
        curvature = probed()
        step = curvature.precondition(gradient(7))
        correction = 1 - .9 ** 3
        for layer, (got, matrix) in enumerate(zip(layer_steps(step), layer_steps(gradient(7)))):
            left, right = curvature.left[layer] / correction, curvature.right[layer] / correction
            scale = numpy.trace(left)
            left = left + .5 * scale / len(left) * numpy.eye(len(left))
            right = right + .5 * scale / len(right) * numpy.eye(len(right))
            want = scale * numpy.linalg.inv(left) @ matrix @ numpy.linalg.inv(right)
            self.assertLess(numpy.abs(got - want).max(), 1e-5 * numpy.abs(want).max())

    def test_the_step_follows_each_new_probe_and_damping(self):
        """A curvature that has stepped before takes the step a fresh one with the same probes and damping takes."""
        used = probed()
        used.precondition(gradient(7))
        used.probe(gradient(5))
        fresh = probed()
        fresh.probe(gradient(5))
        self.assertEqual(list(used.precondition(gradient(8))), list(fresh.precondition(gradient(8))))
        used.kept()
        fresh = probed()
        fresh.probe(gradient(5))
        fresh.damping = used.damping
        self.assertEqual(list(used.precondition(gradient(8))), list(fresh.precondition(gradient(8))))

    def test_networks_stepped_together_step_as_each_would_alone(self):
        """Each network's step from the products taken for all networks is the step its own curvature gives."""
        curvatures = [probed(step_bound=.3) for _ in range(3)]
        curvatures[1].probe(gradient(4))
        curvatures[2].kept()
        together = Preconditioner(curvatures).steps([gradient(seed) for seed in (7, 8, 9)])
        for curvature, seed, step in zip(curvatures, (7, 8, 9), together):
            alone = numpy.asarray(curvature.precondition(gradient(seed)))
            self.assertLess(numpy.abs(numpy.asarray(step) - alone).max(), 1e-6 * numpy.abs(alone).max())

    def test_a_layer_step_above_the_bound_is_scaled_down_to_it(self):
        free = list(layer_steps(probed().precondition(gradient(7))))
        sizes = [float(numpy.sqrt(numpy.mean(step ** 2))) for step in free]
        bound = (min(sizes) + max(sizes)) / 2
        bounded = list(layer_steps(probed(step_bound=bound).precondition(gradient(7))))
        for size, one, other in zip(sizes, free, bounded):
            if size > bound:
                self.assertAlmostEqual(float(numpy.sqrt(numpy.mean(other ** 2))), bound, places=6)
                self.assertLess(numpy.abs(other * size / bound - one).max(), 1e-5 * numpy.abs(one).max())
            else:
                self.assertTrue(numpy.array_equal(one, other))

    def test_kept_steps_lower_the_damping_only_to_the_floor(self):
        curvature = probed(damping_floor=.1)
        for _ in range(10):
            curvature.kept()
        self.assertAlmostEqual(curvature.damping, .1)
        curvature.refused()
        self.assertAlmostEqual(curvature.damping, .4)
        self.assertEqual(Curvature(SHAPES, damping=.01, decay=.9, damping_floor=.1).damping, .1)
        unfloored = probed()
        for _ in range(100):
            unfloored.kept()
        self.assertLess(unfloored.damping, 1e-6)


if __name__ == "__main__":
    unittest.main()
