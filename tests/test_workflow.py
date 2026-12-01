"""Initialization, saving, copying, inference and epoch loops."""
import contextlib
import io
from math import isfinite, log, sqrt
import os
from pathlib import Path
from random import Random
import tempfile
import unittest

from elisa_latent_equilibrium import (DenseGLE, GLEPopulation, MultilayerGLE, accuracy, available_devices,
                                      class_scores, confusion_matrix, cosine_decay, cosine_restarts, cross_entropy,
                                      exponential_decay, final_rates, folds, linear_decay, mean_absolute_error,
                                      mean_rates,
                                      mean_squared_error, one_hot, predicted_labels, present, r2_score,
                                      reduce_on_plateau, sequence_batches, spirals, split, standardize, step_decay,
                                      top_k_accuracy, two_moons, warmup)


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
SETTINGS = dict(dt=.1, tau_m=.4, tau_r=.3)
BATCH, WIDTHS, STEPS = 2, (3, 5, 2), 10


def frames(seed, width, steps=STEPS):
    random = Random(seed)
    return [[[random.uniform(-1, 1) for _ in range(width)] for _ in range(BATCH)] for _ in range(steps)]


def network(seed=1):
    return MultilayerGLE([
        DenseGLE.initialized(BATCH, WIDTHS[0], WIDTHS[1], activation="tanh", seed=seed),
        DenseGLE.initialized(BATCH, WIDTHS[1], WIDTHS[2], initialization="he", seed=seed + 1),
    ], device=DEVICE)


class DeviceTests(unittest.TestCase):
    def test_available_devices_list_the_cpu_first_and_the_device_under_test(self):
        devices = available_devices()
        self.assertEqual(devices[0], "cpu")
        self.assertIn(DEVICE, devices)
        self.assertTrue(set(devices) <= {"cpu", "metal", "cuda"})
        self.assertIs(available_devices(), devices)


class DescriptionTests(unittest.TestCase):
    def test_the_public_names_are_exported_and_typed(self):
        import elisa_latent_equilibrium as package
        stub = (Path(package.__file__).with_name("__init__.pyi")).read_text()
        for name in package.__all__:
            self.assertTrue(hasattr(package, name), name)
            self.assertRegex(stub, rf"(?m)^(class|def) {name}\b", name)

    def test_repr_names_the_shape_and_device(self):
        self.assertEqual(repr(DenseGLE.initialized(BATCH, 3, 5, activation="tanh", seed=0)),
                         "DenseGLE(batch=2, inputs=3, outputs=5, activation='tanh')")
        self.assertEqual(repr(network()), f"MultilayerGLE(batch=2, widths=(3, 5, 2), "
                                          f"activations=('tanh', 'linear'), device={DEVICE!r})")
        population = GLEPopulation([network(seed).copy(device="cpu") for seed in (1, 2)], device=DEVICE)
        self.assertEqual(repr(population), f"GLEPopulation(networks=2, batch=2, widths=(3, 5, 2), device={DEVICE!r})")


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


class WorkflowTests(unittest.TestCase):
    def test_from_widths_builds_each_layer_from_its_seed(self):
        built = MultilayerGLE.from_widths(BATCH, WIDTHS, initialization="he", seed=4, device=DEVICE)
        expected = MultilayerGLE([
            DenseGLE.initialized(BATCH, WIDTHS[0], WIDTHS[1], activation="tanh", initialization="he", seed=4),
            DenseGLE.initialized(BATCH, WIDTHS[1], WIDTHS[2], activation="linear", initialization="he", seed=5),
        ], device=DEVICE)
        self.assertEqual(built.state_dict(), expected.state_dict())
        self.assertEqual(built.device, DEVICE)
        softmax = MultilayerGLE.from_widths(BATCH, (3, 2), output_activation="softmax", eta_scale=.5)
        self.assertEqual((softmax.layers[0].activation, softmax.layers[0].eta_scale), ("softmax", .5))
        with self.assertRaises(ValueError):
            MultilayerGLE.from_widths(BATCH, (3,))

    def test_save_and_load_restore_the_same_network(self):
        original = network()
        original.train(frames(1, WIDTHS[0]), frames(2, WIDTHS[-1]), eta=.05, **SETTINGS)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "network.json"
            original.save(path)
            restored = MultilayerGLE.load(path, device=DEVICE)
            self.assertFalse((Path(directory) / "network.json.partial").exists())
        self.assertEqual(restored.state_dict(), original.state_dict())

    def test_copy_carries_every_part_a_checkpoint_does(self):
        layers = [DenseGLE.initialized(BATCH, WIDTHS[0], WIDTHS[1], activation="elu", tau_m=[.3, .4, .5, .6, .7],
                                       backward_initialization="glorot", eta_scale=.5, seed=40),
                  DenseGLE.initialized(BATCH, WIDTHS[1], WIDTHS[2], activation="softmax", seed=41)]
        original = MultilayerGLE(layers, device=DEVICE)
        original.train(frames(42, WIDTHS[0]), frames(43, WIDTHS[-1]), eta=.05, eta_backward=.01, **SETTINGS)
        self.assertEqual(original.copy().state_dict(), original.state_dict())
        self.assertEqual(original.copy().state_dict(),
                         MultilayerGLE.from_state_dict(original.state_dict(), device=DEVICE).state_dict())
        self.assertEqual(original.with_batch(BATCH).state_dict()["layers"][0]["backward_weights"],
                         original.state_dict()["layers"][0]["backward_weights"])

    def test_copies_are_independent(self):
        original = network()
        duplicate = original.copy()
        before = original.state_dict()
        duplicate.train(frames(3, WIDTHS[0]), frames(4, WIDTHS[-1]), eta=.05, **SETTINGS)
        self.assertEqual(original.state_dict(), before)
        self.assertNotEqual(duplicate.state_dict(), before)

    def test_predict_and_evaluate_leave_the_network_unchanged(self):
        trained = network()
        inputs, targets = frames(5, WIDTHS[0]), frames(6, WIDTHS[-1])
        before = trained.state_dict()
        rates = trained.predict(inputs, **SETTINGS)
        self.assertEqual(rates.shape, (STEPS, BATCH, WIDTHS[-1]))
        loss = trained.evaluate(inputs, targets, **SETTINGS)
        self.assertEqual(trained.state_dict(), before)
        # Evaluation is training with learning off, run on a copy.
        self.assertEqual(loss, trained.copy().train(inputs, targets, eta=0., **SETTINGS))
        # Prediction is the forward pass with no error signals.
        silence = [[[0.] * WIDTHS[-1] for _ in range(BATCH)] for _ in range(STEPS)]
        expected = trained.copy().run(inputs, silence, eta=0., record_layer=-1, **SETTINGS)
        self.assertEqual(rates.tolist(), expected.tolist())

    def test_with_batch_predicts_each_row_as_the_wider_batch_does(self):
        trained = network()
        trained.train(frames(30, WIDTHS[0]), frames(31, WIDTHS[-1]), eta=.05, **SETTINGS)
        inputs = frames(32, WIDTHS[0], 4)
        together = trained.predict(inputs, from_rest=True, **SETTINGS).tolist()
        single = trained.with_batch(1)
        self.assertEqual(single.layers[0].batch, 1)
        self.assertEqual(single.device, DEVICE)
        for row in range(BATCH):
            alone = single.predict([[frame[row]] for frame in inputs], **SETTINGS).tolist()
            self.assertEqual([frame[0] for frame in alone], [frame[row] for frame in together])
        wider = trained.with_batch(3).state_dict()
        self.assertEqual([layer["weights"] for layer in wider["layers"]],
                         [layer["weights"] for layer in trained.state_dict()["layers"]])
        self.assertTrue(all(value == 0. for layer in wider["layers"] for value in layer["rates"]))

    def test_prediction_from_rest_ignores_the_current_traces(self):
        trained = network()
        trained.train(frames(7, WIDTHS[0]), frames(8, WIDTHS[-1]), eta=0., **SETTINGS)
        rested = trained.copy()
        rested.reset_state()
        inputs = frames(9, WIDTHS[0], 3)
        self.assertEqual(trained.predict(inputs, from_rest=True, **SETTINGS).tolist(),
                         rested.predict(inputs, **SETTINGS).tolist())

    def test_fit_matches_chunked_training_and_follows_the_schedule(self):
        inputs, targets = frames(10, WIDTHS[0]), frames(11, WIDTHS[-1])
        fitted, manual = network(), network()
        seen = []
        history = fitted.fit(inputs, targets, epochs=3, eta=.05, chunk_steps=4,
                             schedule=lambda epoch: .05 / (epoch + 1),
                             callback=lambda epoch, loss: seen.append((epoch, loss)), **SETTINGS)
        expected = []
        for epoch in range(3):
            manual.reset_state()
            total = 0.
            for start in range(0, STEPS, 4):
                stop = min(start + 4, STEPS)
                total += manual.train(inputs[start:stop], targets[start:stop], eta=.05 / (epoch + 1),
                                      **SETTINGS) * (stop - start)
            expected.append(total / STEPS)
        self.assertEqual(history, expected)
        self.assertEqual(seen, list(enumerate(history)))
        self.assertEqual(fitted.state_dict(), manual.state_dict())
        self.assertTrue(all(map(isfinite, history)))

    def test_verbose_fit_prints_each_pass(self):
        printed = io.StringIO()
        inputs, targets = frames(33, WIDTHS[0]), frames(34, WIDTHS[-1])
        with contextlib.redirect_stdout(printed):
            history = network().fit(inputs, targets, epochs=2, eta=.05, validation=(inputs, targets), verbose=True,
                                    **SETTINGS)
        lines = printed.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[1], f"epoch 2/2: loss {history[1]:.6g}, validation {history.validation[1]:.6g}, "
                                   f"{history.seconds[1]:.3g} s")
        self.assertEqual(len(history.seconds), 2)
        self.assertTrue(all(seconds > 0 for seconds in history.seconds))

    def test_fit_stops_when_the_callback_says_so(self):
        history = network().fit(frames(12, WIDTHS[0]), frames(13, WIDTHS[-1]), epochs=5, eta=.01,
                                callback=lambda epoch, loss: epoch < 1, **SETTINGS)
        self.assertEqual(len(history), 2)

    def test_fit_learns_a_fixed_mapping(self):
        random = Random(14)
        inputs = [[[random.uniform(-1, 1) for _ in range(WIDTHS[0])] for _ in range(BATCH)] for _ in range(40)]
        targets = [[[.5 * row[0] - .3 * row[1], .2 * row[2]] for row in frame] for frame in inputs]
        history = network(15).fit(inputs, targets, epochs=15, eta=.05, dt=.1, tau_m=.1, tau_r=.1)
        self.assertLess(history[-1], history[0] * .5)

    def test_shuffled_fit_trains_on_each_pass_held_blocks_in_a_seeded_order(self):
        inputs, targets = frames(16, WIDTHS[0]), frames(17, WIDTHS[-1])
        fitted, manual = network(), network()
        history = fitted.fit(inputs, targets, epochs=2, eta=.05, chunk_steps=3, shuffle=True, hold=2, seed=7,
                             **SETTINGS)
        expected = []
        for epoch in range(2):
            order = list(range(STEPS // 2))
            Random(7 + epoch).shuffle(order)
            shuffled_inputs = [frame for block in order for frame in inputs[2 * block:2 * block + 2]]
            shuffled_targets = [frame for block in order for frame in targets[2 * block:2 * block + 2]]
            manual.reset_state()
            total = 0.
            for start in range(0, STEPS, 3):
                stop = min(start + 3, STEPS)
                total += manual.train(shuffled_inputs[start:stop], shuffled_targets[start:stop], eta=.05,
                                      **SETTINGS) * (stop - start)
            expected.append(total / STEPS)
        self.assertEqual(history, expected)
        self.assertEqual(fitted.state_dict(), manual.state_dict())
        unshuffled = network().fit(inputs, targets, epochs=2, eta=.05, chunk_steps=3, **SETTINGS)
        self.assertNotEqual(history, unshuffled)
        with self.assertRaises(ValueError):
            network().fit(inputs, targets, epochs=1, eta=.05, shuffle=True, hold=3, **SETTINGS)


    def test_fit_stops_after_patience_and_restores_the_best_pass(self):
        trained = network()
        # The validation losses fall to pass 1 and then rise.
        scripted = iter([.5, .2, .3, .4, .1])
        trained.evaluate = lambda inputs, targets, **settings: next(scripted)
        states = []
        history = trained.fit(frames(17, WIDTHS[0]), frames(18, WIDTHS[-1]), epochs=5, eta=.05,
                              validation=(frames(19, WIDTHS[0]), frames(20, WIDTHS[-1])), patience=2,
                              restore_best=True, callback=lambda epoch, loss: states.append(trained.state_dict()),
                              **SETTINGS)
        self.assertEqual(len(history), 4)
        self.assertEqual(history.validation, [.5, .2, .3, .4])
        self.assertEqual(history.best_epoch, 1)
        self.assertEqual(trained.state_dict(), states[1])
        self.assertNotEqual(states[1], states[3])

    def test_fit_lowers_eta_on_a_plateau_and_saves_each_best_pass(self):
        trained, manual = network(), network()
        # The validation loss improves until pass 1, so pass 3 runs at half the rate.
        scripted = iter([.5, .2, .3, .4])
        trained.evaluate = lambda inputs, targets, **settings: next(scripted)
        inputs, targets = frames(40, WIDTHS[0]), frames(41, WIDTHS[-1])
        schedule = reduce_on_plateau(.08, factor=.5, patience=1)
        states = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.json"
            trained.fit(inputs, targets, epochs=4, eta=1., schedule=schedule, checkpoint=path,
                        validation=(frames(42, WIDTHS[0]), frames(43, WIDTHS[-1])),
                        callback=lambda epoch, loss: states.append(trained.state_dict()), **SETTINGS)
            saved = MultilayerGLE.load(path, device=DEVICE).state_dict()
        manual.fit(inputs, targets, epochs=4, eta=1., schedule=[.08, .08, .08, .08 * .5].__getitem__, **SETTINGS)
        self.assertEqual(trained.state_dict(), manual.state_dict())
        self.assertEqual(schedule.eta, .08 * .25)
        self.assertEqual(saved, states[1])
        self.assertNotEqual(states[1], states[3])

    def test_repeat_trains_predicts_and_evaluates_as_the_expanded_frames_do(self):
        random = Random(50)
        samples = [[random.uniform(-1, 1) for _ in range(WIDTHS[0])] for _ in range(6)]
        answers = [[random.uniform(-1, 1) for _ in range(WIDTHS[-1])] for _ in range(6)]
        compact = {"inputs": present(samples, BATCH, 1), "targets": present(answers, BATCH, 1)}
        expanded = {"inputs": present(samples, BATCH, 3), "targets": present(answers, BATCH, 3)}
        compact_network, expanded_network = network(), network()
        # Chunks of four steps split a held sample between two calls.
        compact_history = compact_network.fit(
            **compact, epochs=2, eta=.05, chunk_steps=4, shuffle=True, seed=3, repeat=3,
            validation=(present(samples[:2], BATCH, 1), present(answers[:2], BATCH, 1)), **SETTINGS)
        expanded_history = expanded_network.fit(
            **expanded, epochs=2, eta=.05, chunk_steps=4, shuffle=True, hold=3, seed=3,
            validation=(present(samples[:2], BATCH, 3), present(answers[:2], BATCH, 3)), **SETTINGS)
        self.assertEqual(compact_history, expanded_history)
        self.assertEqual(compact_history.validation, expanded_history.validation)
        self.assertEqual(compact_network.state_dict(), expanded_network.state_dict())
        self.assertEqual(compact_network.predict(compact["inputs"], repeat=3, **SETTINGS).tolist(),
                         expanded_network.predict(expanded["inputs"], **SETTINGS).tolist())
        self.assertEqual(compact_network.evaluate(**compact, repeat=3, **SETTINGS),
                         expanded_network.evaluate(**expanded, **SETTINGS))
        with self.assertRaises(ValueError):
            compact_network.fit(**compact, epochs=1, eta=.05, repeat=0, **SETTINGS)
        with self.assertRaises(ValueError):
            compact_network.evaluate(**compact, repeat=0, **SETTINGS)

    def test_fit_saves_every_pass_without_validation(self):
        trained = network()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "last.json"
            trained.fit(frames(44, WIDTHS[0]), frames(45, WIDTHS[-1]), epochs=2, eta=.05, checkpoint=path,
                        **SETTINGS)
            self.assertEqual(MultilayerGLE.load(path, device=DEVICE).state_dict(), trained.state_dict())

    def test_fit_reports_validation_from_rest_and_needs_it_for_patience(self):
        trained, reference = network(), network()
        validation = (frames(21, WIDTHS[0]), frames(22, WIDTHS[-1]))
        history = trained.fit(frames(23, WIDTHS[0]), frames(24, WIDTHS[-1]), epochs=1, eta=.05,
                              validation=validation, **SETTINGS)
        reference.fit(frames(23, WIDTHS[0]), frames(24, WIDTHS[-1]), epochs=1, eta=.05, **SETTINGS)
        self.assertEqual(history.validation, [reference.evaluate(*validation, from_rest=True, **SETTINGS)])
        self.assertEqual(history.best_epoch, 0)
        for wrong in (dict(patience=2), dict(restore_best=True)):
            with self.assertRaises(ValueError):
                network().fit(frames(23, WIDTHS[0]), frames(24, WIDTHS[-1]), epochs=1, eta=.05, **wrong, **SETTINGS)

    def test_load_state_dict_takes_a_checkpoint_of_the_same_shape(self):
        source, target = network(25), network(26)
        source.train(frames(27, WIDTHS[0]), frames(28, WIDTHS[-1]), eta=.05, **SETTINGS)
        target.load_state_dict(source.state_dict())
        self.assertEqual(target.state_dict(), source.state_dict())
        self.assertEqual(target.device, DEVICE)
        other = MultilayerGLE([DenseGLE.initialized(BATCH, WIDTHS[0], WIDTHS[-1], seed=0)], device=DEVICE)
        with self.assertRaises(ValueError):
            target.load_state_dict(other.state_dict())

    def test_summary_counts_each_layers_parameters(self):
        lines = network().summary().splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[1].split() == ["0", "3", "5", "tanh", "20"])
        self.assertTrue(lines[-1].split() == ["total", str(3 * 5 + 5 + 5 * 2 + 2)])


class ScheduleTests(unittest.TestCase):
    def test_schedules_give_each_pass_its_rate(self):
        self.assertEqual([step_decay(1., .5, 2)(epoch) for epoch in range(5)], [1., 1., .5, .5, .25])
        self.assertEqual([exponential_decay(2., .5)(epoch) for epoch in range(3)], [2., 1., .5])
        cosine = cosine_decay(1., 4, floor=.2)
        self.assertEqual(cosine(0), 1.)
        self.assertAlmostEqual(cosine(2), .6)
        self.assertEqual([cosine(4), cosine(9)], [.2, .2])
        self.assertEqual([warmup(lambda epoch: 3., 3)(epoch) for epoch in range(4)], [1., 2., 3., 3.])
        for wrong in (lambda: step_decay(1., .5, 0), lambda: cosine_decay(1., 0), lambda: warmup(lambda e: 1., 0)):
            with self.assertRaises(ValueError):
                wrong()

    def test_linear_decay_and_cosine_restarts_follow_their_cycles(self):
        decay = linear_decay(1., 4, floor=.2)
        self.assertEqual([decay(0), decay(4), decay(7)], [1., .2, .2])
        self.assertAlmostEqual(decay(2), .6)
        restarts = cosine_restarts(1., 2, growth=2)
        # Cycles of 2, 4 and 8 passes start at passes 0, 2 and 6.
        self.assertEqual([restarts(epoch) for epoch in (0, 2, 6)], [1., 1., 1.])
        self.assertAlmostEqual(restarts(1), .5)
        self.assertAlmostEqual(restarts(4), .5)
        self.assertAlmostEqual(restarts(10), .5)
        same = cosine_restarts(1., 3)
        self.assertEqual([same(epoch) for epoch in range(3)], [same(epoch + 3) for epoch in range(3)])
        for wrong in (lambda: linear_decay(1., 0), lambda: cosine_restarts(1., 0),
                      lambda: cosine_restarts(1., 2, growth=0)):
            with self.assertRaises(ValueError):
                wrong()

    def test_reduce_on_plateau_waits_for_patience_and_keeps_the_floor(self):
        schedule = reduce_on_plateau(1., factor=.5, patience=2, floor=.3, min_delta=.01)
        rates = []
        for loss in (1., .995, .99, .5, .6, .7, .8, .9, 1.):
            rates.append(schedule(len(rates)))
            schedule.observe(loss)
        self.assertEqual(rates, [1., 1., 1., .5, .5, .5, .3, .3, .3])
        self.assertEqual(schedule.best, .5)
        for wrong in (dict(factor=1.), dict(factor=0.), dict(patience=0), dict(floor=-1.), dict(min_delta=-.1)):
            with self.assertRaises(ValueError):
                reduce_on_plateau(1., **wrong)


class DatasetTests(unittest.TestCase):
    def test_present_holds_each_batch_and_fills_the_last(self):
        held = present([[1., 2.], [3., 4.], [5., 6.]], batch=2, steps=3)
        self.assertEqual(held.shape, (6, 2, 2))
        self.assertEqual(held.tolist(), [[[1., 2.], [3., 4.]]] * 3 + [[[5., 6.], [1., 2.]]] * 3)
        self.assertEqual(present([[1.], [2.], [3.]], 2, 1, drop_last=True).tolist(), [[[1.], [2.]]])
        for wrong in (lambda: present([], 2, 1), lambda: present([[1.], [2., 3.]], 2, 1),
                      lambda: present([[1.]], 2, 1, drop_last=True), lambda: present([[1.]], 1, 0)):
            with self.assertRaises(ValueError):
                wrong()

    def test_final_rates_read_each_sample_at_its_last_held_step(self):
        rates = [[[step, row] for row in range(2)] for step in range(6)]
        self.assertEqual(final_rates(rates, 3), [[2, 0], [2, 1], [5, 0], [5, 1]])
        self.assertEqual(final_rates(rates, 3, count=3), [[2, 0], [2, 1], [5, 0]])
        with self.assertRaises(ValueError):
            final_rates(rates, 4)

    def test_sequence_batches_carry_each_sequence_through_every_step(self):
        sequences = [[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]]
        batches = sequence_batches(sequences, 2)
        self.assertEqual([view.shape for view in batches], [(3, 2, 1), (3, 2, 1)])
        self.assertEqual(batches[0].tolist(), [[[1.], [4.]], [[2.], [5.]], [[3.], [6.]]])
        self.assertEqual(batches[1].tolist(), [[[7.], [1.]], [[8.], [2.]], [[9.], [3.]]])
        self.assertEqual(len(sequence_batches(sequences, 2, drop_last=True)), 1)
        wide = sequence_batches([[[1., 2.], [3., 4.]]], 1)
        self.assertEqual(wide[0].tolist(), [[[1., 2.]], [[3., 4.]]])
        for wrong in (lambda: sequence_batches([], 1), lambda: sequence_batches([[1.], [1., 2.]], 1),
                      lambda: sequence_batches([[1.]], 2, drop_last=True), lambda: sequence_batches([[1.]], 0)):
            with self.assertRaises(ValueError):
                wrong()

    def test_mean_rates_average_each_row_over_the_steps(self):
        rates = [[[1., 0.], [0., 2.]], [[3., 0.], [0., 4.]]]
        self.assertEqual(mean_rates(rates), [[2., 0.], [0., 3.]])
        network_rates = network().predict(frames(17, WIDTHS[0], 4), **SETTINGS)
        self.assertEqual(len(mean_rates(network_rates)), BATCH)
        with self.assertRaises(ValueError):
            mean_rates([])

    def test_split_holds_out_a_seeded_fraction(self):
        samples, labels = [[float(value)] for value in range(10)], list(range(10))
        kept, kept_labels, held, held_labels = split(samples, labels, .3, seed=5)
        self.assertEqual((len(kept), len(held)), (7, 3))
        self.assertEqual(sorted(kept_labels + held_labels), labels)
        self.assertEqual([[float(label)] for label in kept_labels], kept)
        self.assertEqual([[float(label)] for label in held_labels], held)
        self.assertEqual(split(samples, labels, .3, seed=5), (kept, kept_labels, held, held_labels))
        self.assertNotEqual(split(samples, labels, .3, seed=6)[3], held_labels)
        self.assertEqual(len(split(samples[:2], labels[:2], .01)[2]), 1)
        for wrong in (lambda: split(samples, labels[:-1], .3), lambda: split(samples, labels, 1.),
                      lambda: split(samples[:1], labels[:1], .5)):
            with self.assertRaises(ValueError):
                wrong()

    def test_folds_hold_out_every_sample_once(self):
        samples, labels = [[float(value)] for value in range(10)], list(range(10))
        splits = folds(samples, labels, 3, seed=2)
        self.assertEqual(sorted(len(held) for _, _, held, _ in splits), [3, 3, 4])
        self.assertEqual(sorted(label for _, _, _, held_labels in splits for label in held_labels), labels)
        for kept, kept_labels, held, held_labels in splits:
            self.assertEqual(sorted(kept_labels + held_labels), labels)
            self.assertEqual([[float(label)] for label in kept_labels], kept)
            self.assertEqual([[float(label)] for label in held_labels], held)
        self.assertEqual(folds(samples, labels, 3, seed=2), splits)
        for wrong in (lambda: folds(samples, labels, 1), lambda: folds(samples, labels, 11),
                      lambda: folds(samples, labels[:-1], 2)):
            with self.assertRaises(ValueError):
                wrong()

    def test_standardize_scales_each_feature_by_the_reference(self):
        samples = [[1., 5., 2.], [3., 5., 4.], [5., 5., 9.]]
        scaled = standardize(samples)
        for column in zip(*scaled):
            self.assertAlmostEqual(sum(column), 0.)
        for column in (0, 2):
            self.assertAlmostEqual(sum(row[column] ** 2 for row in scaled) / 3, 1.)
        self.assertEqual([row[1] for row in scaled], [0., 0., 0.])
        held = standardize([[3., 7., 8.]], reference=samples)
        self.assertEqual(held[0][0], 0.)
        self.assertEqual(held[0][1], 2.)
        self.assertAlmostEqual(held[0][2], (8. - 5.) / (26 / 3) ** .5)
        with self.assertRaises(ValueError):
            standardize([[1., 2.]], reference=samples)
        with self.assertRaises(ValueError):
            standardize([])

    def test_a_held_dataset_trains_and_scores(self):
        random = Random(29)
        samples = [[random.uniform(-1, 1) for _ in range(3)] for _ in range(5)]
        labels = [int(sample[0] > 0) for sample in samples]
        classifier = MultilayerGLE([DenseGLE.initialized(BATCH, 3, 2, activation="softmax", seed=4)], device=DEVICE)
        classifier.fit(present(samples, BATCH, 4), present(one_hot(labels, 2), BATCH, 4), epochs=2, eta=.1,
                       **SETTINGS)
        rows = final_rates(classifier.predict(present(samples, BATCH, 4), **SETTINGS), 4, count=len(samples))
        self.assertEqual(len(rows), len(samples))
        self.assertTrue(0. <= accuracy(rows, labels) <= 1.)


    def test_toy_point_sets_take_turns_and_repeat_for_a_seed(self):
        samples, labels = two_moons(7, noise=0., seed=1)
        self.assertEqual(labels, [0, 1, 0, 1, 0, 1, 0])
        for (x, y), label in zip(samples, labels):
            # Without noise each point lies on its half circle.
            centre = (0., 0.) if label == 0 else (1., .5)
            self.assertAlmostEqual((x - centre[0]) ** 2 + (y - centre[1]) ** 2, 1.)
            self.assertTrue(y >= 0. if label == 0 else y <= .5)
        self.assertEqual(two_moons(5, seed=2), two_moons(5, seed=2))
        self.assertNotEqual(two_moons(5, seed=2), two_moons(5, seed=3))
        arms, arm_labels = spirals(8, 4, noise=0., seed=1)
        self.assertEqual(arm_labels, [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertTrue(all(x * x + y * y <= 1. + 1e-12 for x, y in arms))
        self.assertEqual(spirals(6, seed=4), spirals(6, seed=4))
        for wrong in (lambda: two_moons(0), lambda: two_moons(3, noise=-1.), lambda: spirals(3, 1),
                      lambda: spirals(3, turns=0.)):
            with self.assertRaises(ValueError):
                wrong()


class MetricTests(unittest.TestCase):
    def test_one_hot_marks_each_label(self):
        self.assertEqual(one_hot([2, 0], 3), [[0., 0., 1.], [1., 0., 0.]])
        with self.assertRaises(ValueError):
            one_hot([3], 3)

    def test_predicted_labels_take_each_rows_largest_rate(self):
        rates = [[.7, .2, .1], [.1, .3, .6], [.4, .4, .2]]
        self.assertEqual(predicted_labels(rates), [0, 2, 0])
        self.assertEqual(predicted_labels([[[0., 1.]], [[1., 0.]]]), [0])

    def test_accuracy_and_cross_entropy_read_the_last_step(self):
        rates = [[.7, .2, .1], [.1, .3, .6]]
        self.assertEqual(accuracy(rates, [0, 1]), .5)
        self.assertAlmostEqual(cross_entropy(rates, [0, 2]), -(log(.7) + log(.6)) / 2)
        network = MultilayerGLE([DenseGLE.initialized(2, 3, 3, activation="softmax", seed=3)], device=DEVICE)
        predicted = network.predict(frames(16, 3, 4), **SETTINGS)
        last = predicted.tolist()[-1]
        labels = [max(range(3), key=row.__getitem__) for row in last]
        self.assertEqual(accuracy(predicted, labels), 1.)
        self.assertAlmostEqual(cross_entropy(predicted, labels), cross_entropy(last, labels))

    def test_top_k_accuracy_counts_labels_among_the_largest_rates(self):
        rates = [[.7, .2, .1], [.1, .3, .6], [.2, .5, .3], [.5, .5, 0.]]
        labels = [1, 1, 0, 1]
        self.assertEqual(top_k_accuracy(rates, labels, 1), accuracy(rates, labels))
        self.assertEqual(top_k_accuracy(rates, labels, 2), 3 / 4)
        self.assertEqual(top_k_accuracy(rates, labels, 3), 1.)
        for wrong in (lambda: top_k_accuracy(rates, labels, 0), lambda: top_k_accuracy(rates, labels, 4),
                      lambda: top_k_accuracy(rates, labels[:2], 1)):
            with self.assertRaises(ValueError):
                wrong()

    def test_confusion_matrix_counts_labels_against_predictions(self):
        rates = [[.7, .2, .1], [.1, .3, .6], [.2, .5, .3], [.6, .3, .1]]
        self.assertEqual(confusion_matrix(rates, [0, 1, 1, 2]), [[1, 0, 0], [0, 1, 1], [1, 0, 0]])
        matrix = confusion_matrix(rates, [0, 2, 1, 0])
        self.assertEqual(sum(matrix[row][row] for row in range(3)) / len(rates), accuracy(rates, [0, 2, 1, 0]))
        with self.assertRaises(ValueError):
            confusion_matrix(rates, [0, 1, 3, 0])
        with self.assertRaises(ValueError):
            confusion_matrix(rates, [0, 1])

    def test_class_scores_read_precision_recall_and_f1(self):
        scores = class_scores([[3, 1, 0], [2, 2, 0], [0, 0, 0]])
        self.assertEqual([score["support"] for score in scores], [4, 4, 0])
        self.assertEqual((scores[0]["precision"], scores[0]["recall"]), (3 / 5, 3 / 4))
        self.assertAlmostEqual(scores[0]["f1"], 2 * (3 / 5) * (3 / 4) / (3 / 5 + 3 / 4))
        self.assertEqual((scores[1]["precision"], scores[1]["recall"]), (2 / 3, 1 / 2))
        self.assertEqual(scores[2], {"precision": 0., "recall": 0., "f1": 0., "support": 0})
        with self.assertRaises(ValueError):
            class_scores([[1, 0]])

    def test_regression_scores_compare_every_value(self):
        predicted, expected = [[1., 2.], [3., 5.]], [[1., 4.], [2., 5.]]
        self.assertEqual(mean_squared_error(predicted, expected), (0 + 4 + 1 + 0) / 4)
        self.assertEqual(mean_absolute_error(predicted, expected), (0 + 2 + 1 + 0) / 4)
        self.assertEqual(r2_score(expected, expected), 1.)
        first = 1 - 1 / ((1 - 1.5) ** 2 + (2 - 1.5) ** 2)
        second = 1 - 4 / ((4 - 4.5) ** 2 + (5 - 4.5) ** 2)
        self.assertAlmostEqual(r2_score(predicted, expected), (first + second) / 2)
        self.assertEqual(r2_score([[2.], [2.]], [[2.], [2.]]), 1.)
        self.assertEqual(r2_score([[1.], [3.]], [[2.], [2.]]), 0.)
        self.assertEqual(mean_squared_error([1., 3.], [[1.], [1.]]), 2.)
        for wrong in (lambda: mean_squared_error(predicted, expected[:1]),
                      lambda: mean_absolute_error([[1., 2.]], [[1.]]), lambda: r2_score(1., 1.)):
            with self.assertRaises(ValueError):
                wrong()

    def test_regression_scores_read_predictions_as_accuracy_does(self):
        network = MultilayerGLE([DenseGLE.initialized(BATCH, 3, 2, seed=4)], device=DEVICE)
        inputs, targets = frames(17, 3, 4), frames(18, 2, 4)
        predicted = network.predict(inputs, **SETTINGS)
        last = predicted.tolist()[-1]
        for score in (mean_squared_error, mean_absolute_error, r2_score):
            self.assertEqual(score(predicted, targets[-1]), score(last, targets[-1]))
        flat = [value for frame in predicted.tolist() for row in frame for value in row]
        expected = [value for frame in targets for row in frame for value in row]
        self.assertAlmostEqual(mean_squared_error(predicted, targets),
                               sum((guess - truth) ** 2 for guess, truth in zip(flat, expected)) / len(flat))


if __name__ == "__main__":
    unittest.main()
