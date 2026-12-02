"""Adam: every forward weight and bias moves by its averaged gradient over the root of its averaged square."""
from math import isclose
import os
from pathlib import Path
from random import Random
import tempfile
import unittest

from elisa_latent_equilibrium import DenseGLE, GLEPopulation, MultilayerGLE

import reference_model
from training.test_momentum import BATCH, DT, OPTIONS, STEPS, WIDTHS, build, flat, frames, matrix


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
BETAS = (.8, .99)
ADAM = dict(optimizer="adam", betas=BETAS, epsilon=1e-6)
LEARNING = dict(OPTIONS, eta=.01)


class AdamTests(unittest.TestCase):
    def assert_close(self, actual, expected, label):
        self.assertEqual(len(actual), len(expected), label)
        for position, (x, y) in enumerate(zip(actual, expected)):
            self.assertTrue(isclose(x, y, rel_tol=2e-3, abs_tol=2e-5), (label, position, x, y))

    def test_adam_matches_the_reference(self):
        network, reference = build(71)
        for step, (frame, target) in enumerate(zip(frames(72, WIDTHS[0]), frames(73, WIDTHS[-1], .5))):
            network.train([frame], [target], eta_backward=.001, weight_decay=.1, **ADAM, **LEARNING)
            reference_model.step_network(reference, frame, target, True, DT, LEARNING["eta"], .001,
                                         weight_decay=.1, adam=dict(betas=BETAS, epsilon=1e-6, step=step + 1))
        for position, (layer, wanted) in enumerate(zip(network.state_dict()["layers"], reference)):
            self.assert_close(layer["weights"], flat(wanted["weights"]), (position, "weights"))
            self.assert_close(layer["bias"], wanted["bias"], (position, "bias"))
            self.assert_close(layer["velocity"], flat(wanted["velocity"]) + wanted["bias_velocity"],
                              (position, "velocity"))
            self.assert_close(layer["second_moment"], flat(wanted["second_moment"]) + wanted["bias_second_moment"],
                              (position, "second_moment"))

    def test_the_first_step_moves_every_parameter_by_eta(self):
        # Corrected, the first averages are the gradient and its square, so each step is eta long.
        random = Random(74)
        network = MultilayerGLE([DenseGLE(BATCH, 5, 3, matrix(random, 3, 5, .5), activation="tanh")], device=DEVICE)
        before = network.state_dict()["layers"][0]
        network.train(frames(75, 5)[:1], frames(76, 3)[:1], dt=1., tau_m=1., tau_r=1., eta=.01, optimizer="adam")
        after = network.state_dict()["layers"][0]
        for field in ("weights", "bias"):
            for old, new in zip(before[field], after[field]):
                self.assertTrue(isclose(abs(new - old), .01, rel_tol=1e-3), (field, old, new))

    def test_checkpoints_count_adam_steps_and_resume_them(self):
        inputs, targets = frames(77, WIDTHS[0]), frames(78, WIDTHS[-1], .5)
        half = STEPS // 2
        whole, _ = build(79)
        whole.train(inputs, targets, **ADAM, **LEARNING)
        self.assertEqual(whole.state_dict()["adam_steps"], STEPS)
        stepped, _ = build(79)
        stepped.train(inputs[:half], targets[:half], **ADAM, **LEARNING)
        with tempfile.TemporaryDirectory() as folder:
            stepped.save(Path(folder) / "network.json")
            loaded = MultilayerGLE.load(Path(folder) / "network.json", device=DEVICE)
        resumed = [MultilayerGLE.from_state_dict(stepped.state_dict(), device=DEVICE), stepped.copy(), loaded]
        for position, network in enumerate(resumed):
            network.train(inputs[half:], targets[half:], **ADAM, **LEARNING)
            self.assertEqual(network.state_dict(), whole.state_dict(), position)
        moved = stepped.with_batch(BATCH)
        self.assertEqual(moved.state_dict()["adam_steps"], half)
        self.assertEqual([layer["second_moment"] for layer in moved.state_dict()["layers"]],
                         [layer["second_moment"] for layer in stepped.state_dict()["layers"]])

    def test_plain_steps_neither_count_nor_keep_adam_moments(self):
        network, _ = build(80)
        inputs, targets = frames(81, WIDTHS[0]), frames(82, WIDTHS[-1], .5)
        network.train(inputs, targets, momentum=.5, **LEARNING)
        checkpoint = network.state_dict()
        self.assertNotIn("adam_steps", checkpoint)
        self.assertTrue(all("second_moment" not in layer for layer in checkpoint["layers"]))
        network.train(inputs[:3], targets[:3], **ADAM, **LEARNING)
        network.train(inputs[3:], targets[3:], **LEARNING)
        self.assertEqual(network.state_dict()["adam_steps"], 3)

    def test_a_frozen_layer_keeps_its_weights_and_moments(self):
        network, _ = build(83)
        inputs, targets = frames(84, WIDTHS[0]), frames(85, WIDTHS[-1], .5)
        network.train(inputs[:2], targets[:2], **ADAM, **LEARNING)
        network.set_eta_scale(1, 0.)
        before = network.state_dict()["layers"][1]
        network.train(inputs[2:], targets[2:], **ADAM, **LEARNING)
        after = network.state_dict()["layers"][1]
        self.assertEqual((after["weights"], after["bias"]), (before["weights"], before["bias"]))

    def test_population_networks_with_adam_train_as_they_would_alone(self):
        alone = [build(86 + network, device="cpu", backward=False)[0] for network in range(3)]
        population = GLEPopulation([network.copy() for network in alone], device=DEVICE)
        inputs = [frames(89 + network, WIDTHS[0]) for network in range(3)]
        targets = [frames(92 + network, WIDTHS[-1], .5) for network in range(3)]
        halves = (slice(0, STEPS // 2), slice(STEPS // 2, STEPS))
        for half in halves:
            losses = population.train([chunk[half] for chunk in inputs], [chunk[half] for chunk in targets],
                                      **ADAM, **LEARNING)
        moved = [network.copy(device=DEVICE) for network in alone]
        for network, chunk, wanted in zip(moved, inputs, targets):
            for half in halves:
                loss = network.train(chunk[half], wanted[half], **ADAM, **LEARNING)
        self.assertEqual(losses[-1], loss)
        self.assertEqual(population.state_dicts(), [network.state_dict() for network in moved])

    def test_adam_gives_the_same_bits_on_any_number_of_threads(self):
        # A network of small layers is swept by the threads together; a wide one is shared layer by layer.
        for batch, widths in ((40, (3, 24, 20, 5)), (64, (70, 160, 48, 10))):
            with self.subTest(widths=widths):
                random = Random(sum(widths))
                inputs = [matrix(random, batch, widths[0], 1.) for _ in range(4)]
                targets = [matrix(random, batch, widths[-1], .5) for _ in range(4)]
                states = []
                for threads in (1, 3, 10):
                    network = MultilayerGLE.from_widths(batch, widths, seed=61, device=DEVICE)
                    network.train(inputs, targets, threads=threads, **ADAM, **LEARNING)
                    network.run(inputs, targets, threads=threads, **ADAM, **LEARNING)
                    states.append(network.state_dict())
                self.assertEqual(states[1], states[0])
                self.assertEqual(states[2], states[0])

    def test_adam_learns_a_linear_teacher(self):
        random = Random(95)
        teacher = [random.uniform(-1., 1.) for _ in range(4)]
        samples = [[random.uniform(-1., 1.) for _ in range(4)] for _ in range(BATCH * 300)]
        inputs = [samples[step * BATCH:(step + 1) * BATCH] for step in range(300)]
        targets = [[[sum(w * x for w, x in zip(teacher, row))] for row in frame] for frame in inputs]
        network = MultilayerGLE([DenseGLE(BATCH, 4, 1, [0.] * 4)], device=DEVICE)
        timing = dict(dt=1., tau_m=1., tau_r=1.)
        before = network.evaluate(inputs[250:], targets[250:], **timing)
        network.train(inputs[:250], targets[:250], eta=.02, optimizer="adam", **timing)
        self.assertLess(network.evaluate(inputs[250:], targets[250:], **timing), before / 20)

    def test_settings_outside_their_ranges_are_refused(self):
        network, _ = build(96)
        inputs, targets = frames(97, WIDTHS[0])[:1], frames(98, WIDTHS[-1])[:1]
        refused = (dict(optimizer="rmsprop"), dict(optimizer="adam", betas=(1., .9)),
                   dict(optimizer="adam", betas=(.9, -.1)), dict(optimizer="adam", betas=(.9,)),
                   dict(optimizer="adam", epsilon=0.), dict(optimizer="adam", momentum=.9),
                   dict(betas=(.9, .999)), dict(epsilon=1e-8))
        for settings in refused:
            with self.subTest(**settings), self.assertRaises(ValueError):
                network.train(inputs, targets, **settings, **OPTIONS)
        self.assertNotIn("adam_steps", network.state_dict())


if __name__ == "__main__":
    unittest.main()
