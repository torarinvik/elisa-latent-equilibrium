import json
from math import isclose
import unittest

from elisa_latent_equilibrium import DenseGLE, MultilayerGLE
from test_multilayer import INPUTS, OPTIONS, SIGNALS, WEIGHTS, model
from test_two_layer import initial, project, reference_step


class RegressionTests(unittest.TestCase):
    def test_scalar_update_uses_new_rate_and_old_weight(self):
        layer = DenseGLE(1, 1, 1, [2])
        network = MultilayerGLE([layer])
        loss, trajectory = network.train([[[3]]], [[[5]]], record_layer=0, **OPTIONS)
        self.assertEqual(loss, 4)
        self.assertEqual(trajectory.tolist(), [[[3]]])
        self.assertEqual(layer.soma.tolist(), [.75])
        self.assertEqual(layer.error_state.tolist(), [.5])
        self.assertEqual(layer.errors.tolist(), [4])
        self.assertEqual(layer.feedback.tolist(), [8])
        self.assertEqual(layer.weights.tolist(), [2.75])
        self.assertEqual(layer.bias.tolist(), [.25])

    def test_multilayer_reference_and_resume(self):
        network, split = model(), model()
        loss, prediction = network.train(INPUTS, SIGNALS, record_layer=-1, **OPTIONS)

        reference = [initial(weights, 2) for weights in WEIGHTS]
        squared_errors = []
        for frame, targets, observed in zip(INPUTS, SIGNALS, prediction.tolist()):
            for index, layer in enumerate(reference[:-1]):
                reference_step(layer, frame, reference[index + 1]["feedback"], OPTIONS["eta"])
                frame = layer["rates"]
            output = reference[-1]
            drives = [[sum(x * w for x, w in zip(sample, row)) + bias
                       for row, bias in zip(output["weights"], output["bias"][0])]
                      for sample in frame]
            _, rates = project(output["soma"], drives, 2., 1.)
            errors = [[target - rate for target, rate in zip(row, forecast)]
                      for row, forecast in zip(targets, rates)]
            squared_errors.extend(error * error for row in errors for error in row)
            reference_step(output, frame, errors, OPTIONS["eta"])
            self.assert_close(sum(observed, []), sum(rates, []))

        self.assert_close([loss], [sum(squared_errors) / len(squared_errors)])
        for actual, expected in zip(network.layers, reference):
            for field, matrix in expected.items():
                self.assert_close(getattr(actual, field), sum(matrix, []))

        first = split.train(INPUTS[:3], SIGNALS[:3], **OPTIONS)
        resumed = MultilayerGLE.from_state_dict(json.loads(json.dumps(split.state_dict())))
        tail = resumed.train(INPUTS[3:], SIGNALS[3:], **OPTIONS)
        self.assert_close([loss], [(3 * first + 5 * tail) / 8])
        self.assertEqual(resumed.state_dict(), network.state_dict())

    def assert_close(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for value, reference in zip(actual, expected):
            self.assertTrue(isclose(value, reference, rel_tol=2e-6, abs_tol=2e-6),
                            (value, reference))
