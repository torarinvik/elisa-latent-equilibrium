"""Classify one-dimensional sequences that arrive one value per step.

The network sees a single input stream, so it must hold what it has seen
in neurons with slow membranes. Hidden layers are hyperbolic-tangent
neurons whose membrane time constants come in three groups, the output
layer is a softmax trained on the class at every step, and the errors
travel through backward weights that are learned alongside the forward
ones unless --transposed-feedback is given.

By default the sequences are synthetic: ten fixed smooth shapes, each
sample a shifted, scaled and noisy copy. --data reads MNIST-1D instead,
from the pickle its authors publish, and needs NumPy to do so.
"""
import argparse
from array import array
from math import cos, pi, sqrt
import pickle
from random import Random

from elisa_latent_equilibrium import DenseGLE, MultilayerGLE


CLASSES = 10
SHAPE_POINTS = 40


def synthetic_shapes(random):
    """Ten smooth shapes, each a sum of a few random cosines."""
    waves = [[(random.uniform(-1., 1.), random.uniform(.5, 4.), random.uniform(0., 2. * pi)) for _ in range(4)]
             for _ in range(CLASSES)]
    return [[sum(height * cos(2. * pi * cycles * point / SHAPE_POINTS + phase) for height, cycles, phase in wave)
             for point in range(SHAPE_POINTS)] for wave in waves]


def synthetic_samples(random, shapes, count):
    """Shifted, scaled, noisy copies of the shapes, with their classes."""
    samples, labels = [], []
    for _ in range(count):
        label = random.randrange(CLASSES)
        shift, scale = random.randrange(8), random.uniform(.8, 1.2)
        samples.append([scale * shapes[label][(point + shift) % SHAPE_POINTS] + random.gauss(0., .1)
                        for point in range(SHAPE_POINTS)])
        labels.append(label)
    return samples, labels


def stretched(sample, points):
    """A sample resampled to `points` values by linear interpolation."""
    last = len(sample) - 1
    values = []
    for point in range(points):
        place = point * last / max(points - 1, 1)
        left = min(int(place), last - 1)
        values.append(sample[left] + (place - left) * (sample[left + 1] - sample[left]))
    return values


def normal_matrix(random, rows, columns, scale=1.):
    """Xavier-normal weights, flat with `rows` rows."""
    deviation = scale * sqrt(2. / (rows + columns))
    return [random.gauss(0., deviation) for _ in range(rows * columns)]


def build(random, batch, hidden, depth, dt, slow, learn_backward, device):
    """One input, `depth` hidden layers of `hidden` neurons, ten softmax outputs."""
    layers = []
    widths = (1, *(hidden,) * depth, CLASSES)
    for position, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        is_output = position == depth
        # A third of each hidden layer follows its drive at once; the rest hold it for longer.
        tau_m = [dt] * outputs if is_output else [(dt, slow / 2., slow)[3 * neuron // outputs]
                                                   for neuron in range(outputs)]
        backward = None
        if learn_backward:
            backward = [weight * (dt / tau_m[place % outputs]) ** 2
                        for place, weight in enumerate(normal_matrix(random, inputs, outputs))]
        layers.append(DenseGLE(batch, inputs, outputs, normal_matrix(random, outputs, inputs),
                               activation="softmax" if is_output else "tanh",
                               tau_m=tau_m, tau_r=[dt] * outputs, backward_weights=backward))
    return MultilayerGLE(layers, device=device)


def batches(samples, labels, batch, points):
    """Per batch: the inputs and one-hot targets as (steps, batch, width) buffers, and the labels."""
    for first in range(0, len(samples) - batch + 1, batch):
        rows = [stretched(sample, points) for sample in samples[first:first + batch]]
        chosen = labels[first:first + batch]
        inputs = array("f", (rows[row][step] for step in range(points) for row in range(batch)))
        targets = array("f", (1. if column == chosen[row] else 0.
                              for _ in range(points) for row in range(batch) for column in range(CLASSES)))
        yield (memoryview(inputs).cast("B").cast("f", (points, batch, 1)),
               memoryview(targets).cast("B").cast("f", (points, batch, CLASSES)), chosen)


def accuracy(model, samples, labels, batch, points, settings):
    """The share of samples whose strongest output, averaged over the last quarter, is their class."""
    correct = total = 0
    for inputs, targets, chosen in batches(samples, labels, batch, points):
        model.reset_state()
        _, rates = model.train(inputs, targets, eta=0., record_layer=-1, **settings)
        for row, label in enumerate(chosen):
            votes = [sum(rates[step, row, column] for step in range(3 * points // 4, points))
                     for column in range(CLASSES)]
            correct += votes.index(max(votes)) == label
            total += 1
    return correct / total


class ArraysOnly(pickle.Unpickler):
    """Reads a pickle of NumPy arrays and refuses anything else it would have to import."""

    ALLOWED = {("numpy", "dtype"), ("numpy", "ndarray"), ("numpy.core.multiarray", "_reconstruct"),
               ("numpy._core.multiarray", "_reconstruct")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"the data file asks for {module}.{name}, which is not array data")
        return super().find_class(module, name)


def load(path, random, train_count, test_count):
    if path is None:
        shapes = synthetic_shapes(random)
        return (*synthetic_samples(random, shapes, train_count), *synthetic_samples(random, shapes, test_count))
    with open(path, "rb") as file:
        data = ArraysOnly(file).load()
    return ([list(map(float, row)) for row in data["x"]], [int(label) for label in data["y"]],
            [list(map(float, row)) for row in data["x_test"]], [int(label) for label in data["y_test"]])


def main(arguments):
    random = Random(arguments.seed)
    samples, labels, held_out, held_out_labels = load(arguments.data, random, arguments.samples,
                                                      arguments.samples // 4)
    if min(len(samples), len(held_out)) < arguments.batch:
        raise ValueError("the training and held-out sets must each fill at least one batch")
    model = build(random, arguments.batch, arguments.hidden, arguments.depth, arguments.dt, arguments.slow,
                  not arguments.transposed_feedback, arguments.device)
    settings = dict(dt=arguments.dt, tau_m=arguments.dt, tau_r=arguments.dt, threads=arguments.threads)
    result = 0.
    for epoch in range(arguments.epochs):
        order = list(range(len(samples)))
        random.shuffle(order)
        # A cosine schedule takes the learning rate from its start to zero.
        share = .5 * (1. + cos(pi * epoch / arguments.epochs))
        losses = []
        for inputs, targets, _ in batches([samples[place] for place in order], [labels[place] for place in order],
                                          arguments.batch, arguments.points):
            model.reset_state()
            losses.append(model.train(inputs, targets, eta=arguments.eta * share,
                                      eta_backward=0. if arguments.transposed_feedback
                                      else arguments.eta_backward * share, **settings))
        result = accuracy(model, held_out, held_out_labels, arguments.batch, arguments.points, settings)
        print(f"epoch {epoch + 1:3d}: loss {sum(losses) / len(losses):.5f}, held-out accuracy {result:.3f}",
              flush=True)
    return result


def parser():
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--data", help="an MNIST-1D pickle with x, y, x_test and y_test; synthetic shapes without it")
    options.add_argument("--samples", type=int, default=2000, help="synthetic training samples")
    options.add_argument("--epochs", type=int, default=10)
    options.add_argument("--batch", type=int, default=100)
    options.add_argument("--points", type=int, default=360, help="steps each sample is stretched over")
    options.add_argument("--hidden", type=int, default=53)
    options.add_argument("--depth", type=int, default=6)
    options.add_argument("--dt", type=float, default=.05)
    options.add_argument("--slow", type=float, default=1.2, help="the longest membrane time constant")
    options.add_argument("--eta", type=float, default=.01)
    options.add_argument("--eta-backward", type=float, default=1e-5)
    options.add_argument("--transposed-feedback", action="store_true",
                         help="send errors through the transposed forward weights instead of learned ones")
    options.add_argument("--device", default="cpu", choices=("cpu", "metal", "cuda"))
    options.add_argument("--threads", type=int)
    options.add_argument("--seed", type=int, default=7)
    return options


if __name__ == "__main__":
    main(parser().parse_args())
