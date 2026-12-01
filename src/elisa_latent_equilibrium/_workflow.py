"""Saving, copying, inference and epoch loops for a network, on any device."""
from array import array
import json
from math import isfinite
from operator import index
import os
from pathlib import Path


def _frames(values, batch, width, name):
    """A sequence of frames as one flat FP32 buffer and its step count."""
    from . import _sequence_buffer
    packed = _sequence_buffer(values, batch, width, name)
    return packed, len(packed) // (batch * width)


def _chunk(packed, first, last, batch, width):
    """Frames first to last of a flat sequence, shaped as `train` takes them."""
    frame = batch * width
    return memoryview(packed)[first * frame:last * frame].cast("B").cast("f", (last - first, batch, width))


def _edges(network):
    """The batch, the input width and the output width of a network."""
    first, last = network._layers[0], network._layers[-1]
    return first.batch, first.inputs, last.outputs


class NetworkWorkflow:
    """Adds whole-network conveniences to `MultilayerGLE`.

    Each one builds on `state_dict`, `from_state_dict`, `run` and `train`,
    so it behaves the same on every device.
    """

    def copy(self, *, device=None):
        """An independent network with the same parameters and state, on `device` or this one's."""
        return type(self).from_state_dict(self.state_dict(), device=self.device if device is None else device)

    def save(self, path):
        """Write a checkpoint to `path` as JSON, replacing the file only once it is complete."""
        target = Path(path)
        partial = target.with_name(target.name + ".partial")
        partial.write_text(json.dumps(self.state_dict(), allow_nan=False))
        os.replace(partial, target)

    @classmethod
    def load(cls, path, *, device="cpu"):
        """A network restored from a checkpoint that `save` wrote."""
        return cls.from_state_dict(json.loads(Path(path).read_text()), device=device)

    def predict(self, inputs, *, dt, tau_m, tau_r, from_rest=False, threads=None):
        """The output layer's rates for `inputs`, of shape (steps, batch, outputs).

        The network runs forward on a copy with no error signals and no
        learning, so this network's weights and traces stay as they are.
        With from_rest=True the copy starts from rest instead of from this
        network's current traces.
        """
        batch, input_width, output_width = _edges(self)
        packed, steps = _frames(inputs, batch, input_width, "inputs")
        trial = self.copy()
        if from_rest:
            trial.reset_state()
        silence = memoryview(array("f", [0]) * (steps * batch * output_width)).cast("B").cast(
            "f", (steps, batch, output_width))
        return trial.run(_chunk(packed, 0, steps, batch, input_width), silence, dt=dt, tau_m=tau_m, tau_r=tau_r,
                         eta=0.0, record_layer=-1, threads=threads)

    def evaluate(self, inputs, targets, *, dt, tau_m, tau_r, from_rest=False, threads=None):
        """Mean squared error on targets with learning off, leaving this network unchanged.

        As in training, the errors reach the hidden layers, so this is the
        loss `train` would report with eta=0. It runs on a copy, which
        starts from rest with from_rest=True.
        """
        trial = self.copy()
        if from_rest:
            trial.reset_state()
        return trial.train(inputs, targets, dt=dt, tau_m=tau_m, tau_r=tau_r, eta=0.0, threads=threads)

    def fit(self, inputs, targets, *, epochs, dt, tau_m, tau_r, eta, chunk_steps=None, schedule=None,
            reset_each_epoch=True, callback=None, **settings):
        """Train for `epochs` passes over a sequence and return each pass's mean loss.

        Each pass trains on chunks of chunk_steps frames, all of them by
        default. schedule, when given, maps the pass number from zero to
        that pass's eta, for example `lambda epoch: 0.05 * 0.9 ** epoch`.
        With reset_each_epoch the traces start from rest at every pass and
        the weights carry over. callback(epoch, loss) runs after each pass
        and stops training by returning False. Other keywords reach `train`.
        """
        epochs = index(epochs)
        if epochs < 0:
            raise ValueError("epochs must not be negative")
        batch, input_width, output_width = _edges(self)
        packed_inputs, steps = _frames(inputs, batch, input_width, "inputs")
        packed_targets, target_steps = _frames(targets, batch, output_width, "targets")
        if steps != target_steps:
            raise ValueError("inputs and targets must contain the same number of frames")
        if steps == 0:
            raise ValueError("targets must contain at least one frame")
        length = steps if chunk_steps is None else index(chunk_steps)
        if length < 1:
            raise ValueError("chunk_steps must be at least 1")
        history = []
        for epoch in range(epochs):
            rate = eta if schedule is None else schedule(epoch)
            if reset_each_epoch:
                self.reset_state()
            total = 0.0
            for start in range(0, steps, length):
                stop = min(start + length, steps)
                loss = self.train(_chunk(packed_inputs, start, stop, batch, input_width),
                                  _chunk(packed_targets, start, stop, batch, output_width),
                                  dt=dt, tau_m=tau_m, tau_r=tau_r, eta=rate, **settings)
                total += loss * (stop - start)
            history.append(total / steps)
            if not isfinite(history[-1]):
                raise FloatingPointError(f"the loss became {history[-1]} at epoch {epoch}; lower eta")
            if callback is not None and callback(epoch, history[-1]) is False:
                break
        return history
