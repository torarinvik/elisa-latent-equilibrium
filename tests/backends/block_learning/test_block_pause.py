"""`before_step`: a block's gradient waits on the device between its sum and its step, for code of the caller's."""
from ctypes import c_float
from math import sin
import unittest

from backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT
from elisa_latent_equilibrium import BlockPause, GLEPopulation, MultilayerGLE

BATCH, WIDTHS, STEPS, BLOCK = 3, (2, 7, 3), 12, 5
INTEGRATION = dict(dt=.1, tau_m=.4, tau_r=.3)
INPUTS = [[[sin(.7 * step + sample + feature) for feature in range(WIDTHS[0])] for sample in range(BATCH)]
          for step in range(STEPS)]
TARGETS = [[[.5 * sin(.3 * step + 2 * sample + output) for output in range(WIDTHS[-1])] for sample in range(BATCH)]
           for step in range(STEPS)]


def network(**options):
    return MultilayerGLE.from_widths(BATCH, WIDTHS, seed=3, device=BLOCK_DEVICE, **options)


def trained(before_step=None, eta=.05, **settings):
    """A fresh network's loss over the chunk, trained in blocks, and its checkpoint after."""
    model = network()
    loss = model.train_blocks(INPUTS, TARGETS, block=BLOCK, eta=eta, before_step=before_step, **INTEGRATION,
                              **settings)
    return loss, model.state_dict()


def weights_of(checkpoint):
    return [list(layer[name]) for layer in checkpoint["layers"] for name in ("weights", "bias")]


@unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
class BlockPauses(unittest.TestCase):
    def test_a_pause_that_changes_nothing_trains_as_one_submission_does(self):
        for settings in ({}, {"optimizer": "adam"}, {"boundary": "zero", "momentum": .5}, {"whiten": 1.0}):
            with self.subTest(**settings):
                alone, paused = trained(**settings), trained(lambda pause: None, **settings)
                # The parameters and state end bit for bit the same; the chunk's loss, which the paused call
                # recombines from its blocks' rounded losses, to rounding.
                self.assertEqual(paused[1], alone[1])
                self.assertAlmostEqual(paused[0], alone[0], places=6)

    def test_each_block_pauses_once_with_its_place_and_length(self):
        seen = []
        trained(lambda pause: seen.append((pause.kind, pause.block, pause.steps, pause.batch, pause.networks)))
        self.assertEqual(seen, [("gradient", 0, 5, BATCH, 1), ("gradient", 1, 5, BATCH, 1),
                                ("gradient", 2, 2, BATCH, 1)])

    def test_the_step_follows_the_gradient_the_pause_leaves(self):
        model = network()
        start = weights_of(model.state_dict())
        sizes = []

        def silence(pause):
            sizes.append(len(pause.gradient()))
            pause.set_gradient([0.0] * len(pause.gradient()))

        model.train_blocks(INPUTS, TARGETS, block=BLOCK, eta=.05, boundary="zero", before_step=silence, **INTEGRATION)
        self.assertEqual(weights_of(model.state_dict()), start)
        self.assertEqual(sizes, [sum(inputs * outputs + outputs for inputs, outputs in zip(WIDTHS, WIDTHS[1:]))] * 3)

    def test_a_doubled_gradient_steps_as_a_doubled_learning_rate(self):
        def doubled(pause):
            pause.set_gradient([2 * value for value in pause.gradient()])

        twice = trained(doubled, boundary="zero")
        self.assertEqual(weights_of(twice[1]), weights_of(trained(eta=.1, boundary="zero")[1]))

    def test_the_losses_a_pause_leaves_are_what_the_call_reports(self):
        def constant(pause):
            pause.losses = [0.25]

        self.assertAlmostEqual(trained(constant)[0], .25, places=7)

    def test_what_the_calibrated_boundary_keeps_can_be_read_and_replaced(self):
        neurons = sum(WIDTHS[1:])
        kept = []

        def keep(pause):
            calibration = pause.calibration()
            kept.append(list(calibration))
            pause.set_calibration(calibration)

        loss = trained(keep)
        self.assertEqual([len(values) for values in kept], [3 * neurons] * 3)
        self.assertNotEqual(kept[-1][2 * neurons:], [0.0] * neurons, "the gains were fitted")
        self.assertAlmostEqual(loss[0], trained()[0], places=6)

    @unittest.skipUnless(BLOCK_DEVICE == "metal", "only Metal's block buffer is memory the host can read")
    def test_the_block_buffer_holds_the_gradient_where_the_pause_says(self):
        found = []

        def read(pause):
            memory = pause.memory
            values = (c_float * memory.gradient_values).from_address(memory.address)
            found.append((list(values), list(pause.gradient()), memory.stream != 0, memory.values))

        trained(read)
        for there, given, ordered, values in found:
            self.assertEqual(there, given)
            self.assertTrue(ordered)
            self.assertGreaterEqual(values, len(given))

    def test_a_population_pauses_with_every_network_at_once(self):
        population = GLEPopulation.from_widths(2, BATCH, WIDTHS, seed=1, device=BLOCK_DEVICE)
        seen = []

        def look(pause):
            seen.append((pause.networks, pause.gradient(0) != pause.gradient(1), len(pause.losses)))

        losses = population.train_blocks([INPUTS] * 2, [TARGETS] * 2, block=BLOCK, eta=.05, before_step=look,
                                         **INTEGRATION)
        self.assertEqual(seen, [(2, True, 2)] * 3)
        self.assertEqual(len(losses), 2)
        with self.assertRaises(IndexError):
            population.train_blocks([INPUTS] * 2, [TARGETS] * 2, block=BLOCK, eta=.05,
                                    before_step=lambda pause: pause.gradient(2), **INTEGRATION)

    def test_gauss_newton_pauses_after_the_gradient_the_probe_and_the_replay(self):
        kinds = []
        trained(lambda pause: kinds.append(pause.kind), eta=1.0, optimizer="gauss_newton", probe_every=1, trust=True)
        self.assertEqual(kinds, ["gradient", "probe", "replay"] * 3)

    def test_the_empirical_fisher_pauses_after_the_gradient_and_the_replay_alone(self):
        """It draws no probe: it folds the gradient the first pause saw."""
        kinds = []
        trained(lambda pause: kinds.append(pause.kind), eta=1.0, optimizer="empirical_fisher", probe_every=1,
                trust=True)
        self.assertEqual(kinds, ["gradient", "replay"] * 3)

    def test_a_pause_is_checked(self):
        with self.assertRaises(TypeError):
            trained("not a function")
        with self.assertRaisesRegex(ValueError, "losses"):
            trained(lambda pause: setattr(pause, "losses", []))
        with self.assertRaisesRegex(ValueError, "gradient expects"):
            trained(lambda pause: pause.set_gradient([0.0]))
        self.assertIsInstance(BlockPause, type)


if __name__ == "__main__":
    unittest.main()
