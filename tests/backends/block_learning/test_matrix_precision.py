"""Half-precision matrix products in block learning: they learn as single-precision ones do, to half precision, and
the forward pass's products, which split each layer's inputs in two halves, keep the inputs to single precision; in
plain half precision they read the inputs rounded alone."""
from math import frexp, ldexp, sin
import unittest
from unittest import mock

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_latent_equilibrium import GLEPopulation, MultilayerGLE
from elisa_latent_equilibrium._gpu_training import _blocks

# Eighty steps make a whole-sequence block long enough to run as a span where the host has spans.
BATCH, WIDTHS, STEPS = 4, (3, 48, 32, 5), 80
INTEGRATION = dict(dt=.1, tau_m=.4, tau_r=.3)
# A half-precision operand keeps eleven significant bits, so sums of products agree to about one part in a thousand.
RELATIVE = 5e-3
# Split inputs' two halves keep twenty-two, so where the weights fit in one half, the forward pass's products differ
# from single-precision ones by little more than the order in which their terms are summed.
SPLIT_RELATIVE = 2e-6
# The significant bits of a half.
HALF_BITS = 11
# Whether the device takes half-precision products; Metal takes every precision as single.
HALF_PRODUCTS = BLOCK_DEVICE in ("cuda", "rocm")


# Operands this small are subnormal in half precision, where only a few bits remain, unless scaled up first.
TINY = 1e-6


def inputs_of(network=0, size=1.):
    return [[[size * sin(.7 * step + sample + feature + network) for feature in range(WIDTHS[0])]
             for sample in range(BATCH)] for step in range(STEPS)]


def targets_of(network=0, size=1.):
    return [[[size * .5 * sin(.3 * step + 2 * sample + output - network) for output in range(WIDTHS[-1])]
             for sample in range(BATCH)] for step in range(STEPS)]


def parameters(checkpoint):
    """Every weight and bias of one network's checkpoint, in order."""
    return [value for layer in checkpoint["layers"] for name in ("weights", "bias") for value in layer[name]]


def held_by_halves(checkpoint):
    """The checkpoint with every weight rounded to the significant bits of a half, so that half precision, scaled
    by a power of two, holds each one exactly."""
    def rounded(value):
        fraction, exponent = frexp(value)
        return ldexp(round(ldexp(fraction, HALF_BITS)), exponent - HALF_BITS)
    return {**checkpoint, "layers": [{**layer, "weights": [rounded(value) for value in layer["weights"]]}
                                     for layer in checkpoint["layers"]]}


def trained(matrix_precision, size=1., **choice):
    """A network's losses and parameters after three whole-sequence updates with products in `matrix_precision`,
    on inputs and targets `size` times the usual."""
    model, losses = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE), []
    for _ in range(3):
        model.reset_state()
        losses.append(model.train_blocks(inputs_of(size=size), targets_of(size=size), block=STEPS, boundary="zero",
                                         matrix_precision=matrix_precision, **choice, **INTEGRATION))
    return losses, parameters(model.state_dict())


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class MatrixPrecision(unittest.TestCase):
    def assert_close(self, one, other, message, relative=RELATIVE):
        """Each pair of values within `relative` of the larger of the pair's values and the largest value."""
        self.assertEqual(len(one), len(other), msg=message)
        largest = max(abs(value) for value in one + other)
        for left, right in zip(one, other):
            self.assertLessEqual(abs(left - right), relative * max(abs(left), abs(right), largest), msg=message)

    def test_half_products_learn_as_single_products(self):
        """Plain descent and Adam, whose steps follow the gradient's size and its direction, in half precision and in
        plain half precision."""
        for precision, choice in [(precision, choice) for precision in ("half", "plain_half")
                                  for choice in (dict(optimizer="sgd", eta=.02), dict(optimizer="adam", eta=.01))]:
            with self.subTest(precision=precision, **choice):
                losses, weights = trained(precision, **choice)
                expected_losses, expected_weights = trained("single", **choice)
                self.assert_close(losses, expected_losses, "losses")
                self.assert_close(weights, expected_weights, "parameters")

    def test_tiny_operands_keep_their_digits(self):
        """Each operand is scaled by a power of two before it is narrowed, so tiny rates and credits keep as many
        bits as larger ones. The gradients are products of two tiny factors, so the learning rate grows by the
        inverse of their size to take steps of the usual length, each in proportion to its gradient."""
        choice = dict(optimizer="sgd", eta=.02 / TINY ** 2)
        losses, weights = trained("half", TINY, **choice)
        expected_losses, expected_weights = trained("single", TINY, **choice)
        self.assert_close(losses, expected_losses, "losses")
        self.assert_close(weights, expected_weights, "parameters")

    def test_a_forward_pass_with_half_products_records_the_rates_of_single_products(self):
        """Every product of a forward pass splits its inputs, so with weights that halves hold exactly, the rates
        agree far more closely than the eleven bits of one half would allow, for tiny inputs as for usual ones."""
        checkpoint = held_by_halves(MultilayerGLE.from_widths(BATCH, WIDTHS, seed=1).state_dict())
        for size, layer in ((1., 1), (1., 2), (TINY, 2)):
            recorded = []
            for matrix_precision in ("half", "single"):
                model = MultilayerGLE.from_state_dict(checkpoint, device=BLOCK_DEVICE)
                rates = model.run_blocks(inputs_of(size=size), block=STEPS, record_layer=layer,
                                         matrix_precision=matrix_precision, **INTEGRATION)
                recorded.append([value for step in rates.tolist() for sample in step for value in sample])
            with self.subTest(size=size, layer=layer):
                self.assert_close(*recorded, "rates", SPLIT_RELATIVE)

    @unittest.skipUnless(HALF_PRODUCTS, "only CUDA and ROCm take half-precision products")
    def test_a_forward_pass_in_plain_half_precision_records_rates_rounded_to_half_precision(self):
        """Plain half precision reads each layer's inputs rounded to one half, so the rates agree with single
        precision's to half precision, but not to the split inputs' twenty-two bits."""
        checkpoint = held_by_halves(MultilayerGLE.from_widths(BATCH, WIDTHS, seed=1).state_dict())
        recorded = []
        for matrix_precision in ("plain_half", "single"):
            model = MultilayerGLE.from_state_dict(checkpoint, device=BLOCK_DEVICE)
            rates = model.run_blocks(inputs_of(), block=STEPS, record_layer=2, matrix_precision=matrix_precision,
                                     **INTEGRATION)
            recorded.append([value for step in rates.tolist() for sample in step for value in sample])
        self.assert_close(*recorded, "rates")
        largest = max(abs(value) for value in recorded[0] + recorded[1])
        self.assertGreater(max(abs(left - right) for left, right in zip(*recorded)), SPLIT_RELATIVE * largest)

    def test_each_network_of_a_population_takes_the_precision_it_is_given(self):
        results = []
        for matrix_precision in ("half", "single"):
            population = GLEPopulation.from_widths(2, BATCH, WIDTHS, seed=2, device=BLOCK_DEVICE)
            losses = population.train_blocks([inputs_of(0), inputs_of(1)], [targets_of(0), targets_of(1)], block=STEPS,
                                             boundary="zero", optimizer="sgd", eta=.02,
                                             matrix_precision=matrix_precision, **INTEGRATION)
            results.append(list(losses))
        self.assert_close(*results, "losses")

    @unittest.skipUnless(BLOCK_DEVICE == "metal", "only Metal takes every precision as single")
    def test_metal_spans_take_every_precision_as_single(self):
        """Spans on Metal take their products in single precision, so half and plain half precision learn exactly as
        single precision does."""
        with mock.patch.object(_blocks, "_PASSES", _blocks._SPAN_PASSES):
            expected = trained("single", optimizer="sgd", eta=.02)
            for precision in ("half", "plain_half"):
                with self.subTest(precision=precision):
                    self.assertEqual(trained(precision, optimizer="sgd", eta=.02), expected)

    def test_an_unknown_precision_is_refused(self):
        model = MultilayerGLE.from_widths(BATCH, WIDTHS, seed=0, device=BLOCK_DEVICE)
        with self.assertRaisesRegex(ValueError, "matrix_precision"):
            model.train_blocks(inputs_of(), targets_of(), block=STEPS, eta=.02, matrix_precision="double",
                               **INTEGRATION)


if __name__ == "__main__":
    unittest.main()
