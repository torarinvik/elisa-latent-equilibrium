"""CPU threads must change how fast a chunk trains, never what it computes."""
from array import array
from random import Random
import unittest

from elisa_latent_equilibrium import DenseGLE, GLEPopulation, MultilayerGLE


OPTIONS = dict(dt=.25, tau_m=2., tau_r=1., eta=.05)
STATE = ("weights", "bias", "soma", "error_state", "rates", "errors", "feedback")


def network(seed, batch, widths):
    random = Random(seed)
    return MultilayerGLE(DenseGLE(batch, inputs, outputs,
                                  [random.uniform(-.2, .2) for _ in range(inputs * outputs)])
                         for inputs, outputs in zip(widths, widths[1:]))


def packed(seed, shape):
    random = Random(seed)
    size = 1
    for extent in shape:
        size *= extent
    data = array("f", (random.uniform(-1., 1.) for _ in range(size)))
    return memoryview(data.tobytes()).cast("f", shape)


def chunk_of(chunks, position):
    """One network's (steps, batch, width) chunk of a packed population buffer."""
    flat = chunks.cast("B").cast("f")
    size = len(flat) // chunks.shape[0]
    return flat[position * size:(position + 1) * size].cast("B").cast("f", chunks.shape[1:])


def state(model):
    return [layer[field] for layer in model.state_dict()["layers"] for field in STATE]


class ThreadTests(unittest.TestCase):
    # Wide enough that the layers spread over the threads they are offered.
    BATCH, WIDTHS, STEPS = 64, (40, 160, 128, 6), 4

    def trained(self, method, threads, vectorized=False):
        model = network(7, self.BATCH, self.WIDTHS)
        inputs = packed(1, (self.STEPS, self.BATCH, self.WIDTHS[0]))
        signals = packed(2, (self.STEPS, self.BATCH, self.WIDTHS[-1]))
        options = dict(OPTIONS, threads=threads, record_layer=1)
        if method == "train":
            options["vectorized"] = vectorized
        result = getattr(model, method)(inputs, signals, **options)
        loss, trajectory = result if method == "train" else (None, result)
        return loss, trajectory.tolist(), state(model)

    def test_training_is_identical_on_any_number_of_threads(self):
        for method, vectorized in (("train", False), ("train", True), ("run", False)):
            alone = self.trained(method, 1, vectorized)
            for threads in (2, 3, 7):
                with self.subTest(method=method, vectorized=vectorized, threads=threads):
                    self.assertEqual(self.trained(method, threads, vectorized), alone)

    def test_layers_stepped_alone_between_shared_layers_change_nothing(self):
        """Layers too small to share alternate with shared ones, and some workers find no run to take."""
        widths = (40, 128, 8, 256, 6)

        def trained(method, threads):
            model = network(11, self.BATCH, widths)
            inputs = packed(5, (self.STEPS, self.BATCH, widths[0]))
            signals = packed(6, (self.STEPS, self.BATCH, widths[-1]))
            result = getattr(model, method)(inputs, signals, threads=threads, record_layer=2, **OPTIONS)
            loss, trajectory = result if method == "train" else (None, result)
            # As bytes, which compare quickly even where they differ.
            return loss, trajectory.tobytes(), b"".join(array("f", values).tobytes() for values in state(model))

        for method in ("train", "run"):
            alone = trained(method, 1)
            for threads in (2, 3, 7, 16):
                for part, shared, lone in zip(("loss", "trajectory", "state"), trained(method, threads), alone):
                    with self.subTest(method=method, threads=threads, part=part):
                        self.assertEqual(shared, lone)

    def test_extended_layers_are_identical_on_any_number_of_threads(self):
        random = Random(9)

        def layer(inputs, outputs, activation):
            return DenseGLE(self.BATCH, inputs, outputs,
                            [random.uniform(-.2, .2) for _ in range(inputs * outputs)], activation=activation,
                            tau_m=[random.uniform(.5, 2.) for _ in range(outputs)],
                            backward_weights=[random.uniform(-.2, .2) for _ in range(inputs * outputs)])

        def trained(threads, **learning):
            random.seed(9)
            model = MultilayerGLE(layer(inputs, outputs, activation) for (inputs, outputs), activation
                                  in zip(zip(self.WIDTHS, self.WIDTHS[1:]), ("tanh", "logistic", "softmax")))
            loss = model.train(packed(1, (self.STEPS, self.BATCH, self.WIDTHS[0])),
                               packed(2, (self.STEPS, self.BATCH, self.WIDTHS[-1])),
                               threads=threads, eta_backward=.001, **learning, **OPTIONS)
            return loss, model.state_dict()

        # The second setting adds Phaseless Alignment Learning, whose noise must not depend on threads either.
        for learning in ({}, dict(pal_noise=.05, pal_rate=.5)):
            alone = trained(1, **learning)
            for threads in (2, 5):
                with self.subTest(threads=threads, **learning):
                    self.assertEqual(trained(threads, **learning), alone)

    def test_thread_count_is_validated(self):
        model = network(7, 2, (3, 2))
        for threads in (0, -1):
            with self.assertRaises(ValueError):
                model.train(packed(1, (1, 2, 3)), packed(2, (1, 2, 2)), threads=threads, **OPTIONS)

    def test_population_is_identical_on_any_number_of_threads(self):
        networks, batch, widths, steps = 9, 4, (3, 17, 5, 2), 6
        inputs = packed(3, (networks, steps, batch, widths[0]))
        targets = packed(4, (networks, steps, batch, widths[-1]))

        def trained(threads):
            members = [network(seed, batch, widths) for seed in range(networks)]
            population = GLEPopulation(members, device="cpu")
            losses = [population.train(inputs, targets, threads=threads, **OPTIONS) for _ in range(2)]
            return losses, [state(member) for member in members]

        alone = trained(1)
        apart = [network(seed, batch, widths) for seed in range(networks)]
        for _ in range(2):
            losses = tuple(member.train(chunk_of(inputs, position), chunk_of(targets, position), **OPTIONS)
                           for position, member in enumerate(apart))
        self.assertEqual(alone[0][-1], losses)
        self.assertEqual(alone[1], [state(member) for member in apart])
        for threads in (2, 4, 16):
            with self.subTest(threads=threads):
                self.assertEqual(trained(threads), alone)


if __name__ == "__main__":
    unittest.main()
