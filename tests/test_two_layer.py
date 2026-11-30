"""Double-precision matrix reference for the staggered two-layer schedule."""
from math import isclose
import unittest

from elisa_latent_equilibrium import TwoLayerGLE


def zeros(rows, columns):
    return [[0.] * columns for _ in range(rows)]


def initial(weights, batch):
    width = len(weights)
    return dict(weights=[row[:] for row in weights], bias=[[0.] * width],
                soma=zeros(batch, width), error_state=zeros(batch, width),
                feedback=zeros(batch, len(weights[0])))


def project(state, target, decay, prediction):
    slopes = [[(b - a) / decay for a, b in zip(row, goal)]
              for row, goal in zip(state, target)]
    def projected(time):
        return [[a + time * d for a, d in zip(row, slope)]
                for row, slope in zip(state, slopes)]
    return projected(.25), projected(prediction)


def reference_step(layer, inputs, signals, eta):
    weights = layer["weights"]
    bias, = layer["bias"]
    drives = [[sum(x * w for x, w in zip(sample, row)) + b
               for row, b in zip(weights, bias)] for sample in inputs]
    layer["soma"], layer["rates"] = project(layer["soma"], drives, 2., 1.)
    layer["error_state"], errors = project(layer["error_state"], signals, 1., 2.)
    layer["errors"] = errors
    layer["feedback"] = [[sum(e * w for e, w in zip(sample, column))
                          for column in zip(*weights)] for sample in errors]
    for row, error_column in enumerate(zip(*errors)):
        bias[row] += eta * sum(error_column) / len(inputs)
        for col, features in enumerate(zip(*inputs)):
            weights[row][col] += eta * sum(x * e for x, e in zip(features, error_column)) / len(inputs)


class CoupledDynamics(unittest.TestCase):
    def test_trajectory(self):
        first = [[1., 0.], [0., 1.], [.5, -.5]]
        second = [[.5, -1., .25]]
        for batch in (1, 2):
            inputs, signals = [[1., 2.], [-1., 1.]][:batch], [[.5], [-.25]][:batch]
            for eta in (0., .125):
                network = TwoLayerGLE(batch, 2, 3, 1, first, second)
                hidden, output = initial(first, batch), initial(second, batch)
                for step in range(6):
                    reference_step(hidden, inputs, output["feedback"], eta)
                    reference_step(output, hidden["rates"], signals, eta)
                    network.advance(inputs, signals, dt=.25, tau_m=2, tau_r=1, eta=eta)
                    for name, native, reference in (("hidden", network.hidden, hidden),
                                                     ("output", network.output, output)):
                        for field, matrix in reference.items():
                            expected = [x for row in matrix for x in row]
                            actual = list(getattr(native, field))
                            with self.subTest(batch=batch, eta=eta, step=step, layer=name, field=field):
                                self.assertEqual(len(actual), len(expected))
                                for x, y in zip(actual, expected):
                                    self.assertTrue(isclose(x, y, rel_tol=2e-6, abs_tol=2e-6), (x, y))
                network.reset_state()
                for native, reference in ((network.hidden, hidden), (network.output, output)):
                    for field in ("soma", "error_state", "rates", "errors", "feedback"):
                        self.assertFalse(any(getattr(native, field)))
                    for field in ("weights", "bias"):
                        for x, y in zip(getattr(native, field), sum(reference[field], [])):
                            self.assertAlmostEqual(x, y, places=5)
