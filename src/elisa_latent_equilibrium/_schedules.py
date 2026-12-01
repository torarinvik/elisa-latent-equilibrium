"""Learning-rate schedules for `fit`: each maps the pass number, from zero, to that pass's eta."""
from math import cos, pi
from operator import index


def _positive(value, name):
    if not value > 0:
        raise ValueError(f"{name} must be positive")
    return value


def step_decay(eta, factor, every):
    """eta, multiplied by factor after every `every` passes."""
    every = index(every)
    _positive(every, "every")
    return lambda epoch: eta * factor ** (epoch // every)


def exponential_decay(eta, factor):
    """eta, multiplied by factor after each pass."""
    return lambda epoch: eta * factor ** epoch


def cosine_decay(eta, epochs, floor=0.0):
    """eta falling along half a cosine to floor at pass `epochs`, and floor after it."""
    epochs = index(epochs)
    _positive(epochs, "epochs")
    return lambda epoch: floor + (eta - floor) * (1 + cos(pi * min(epoch, epochs) / epochs)) / 2


def warmup(schedule, epochs):
    """schedule, scaled up in even steps over the first `epochs` passes."""
    epochs = index(epochs)
    _positive(epochs, "epochs")
    return lambda epoch: schedule(epoch) * min(1.0, (epoch + 1) / epochs)
