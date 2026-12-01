"""Networks of one shape trained side by side."""
from array import array
import json
from math import isfinite
from operator import index
import os
from pathlib import Path
from types import SimpleNamespace

from . import (MultilayerGLE, _ACTIVATIONS, _MODEL_PARTS, _alignment, _record, _weight_keep,
               _check_time_constants, _cpu_backend, _eta_scale, _finite_fp32, _layer_checkpoint, _sequence_buffer,
               _step_parameters, _thread_count)
from ._workflow import _chunk, _repeat


def _spread(epoch, epochs, losses):
    """One line with a pass's lowest, mean and highest loss across the networks."""
    return (f"epoch {epoch + 1}/{epochs}: loss {min(losses):.6g} lowest, {sum(losses) / len(losses):.6g} mean, "
            f"{max(losses):.6g} highest")


def _kind(layer):
    """What a layer's device layout depends on beyond its shape."""
    return (layer.activation, layer.eta_scale, *(getattr(layer, name) is None for name in _MODEL_PARTS))


class GLEPopulation:
    """Independent networks of one shape, each trained on its own data.

    On a GPU every network trains in the same kernel launches, so many
    small networks cost little more than one. On the CPU the networks are
    shared out among threads. The networks draw the same Phaseless
    Alignment Learning noise, picked by the first network's step count.
    """

    def __init__(self, networks, *, device="cpu"):
        members = tuple(networks)
        if not members:
            raise ValueError("networks must contain at least one MultilayerGLE")
        if device not in ("cpu", "metal", "cuda"):
            raise ValueError(f"unknown device {device!r}; choose cpu, metal, or cuda")
        if any(member.device != "cpu" for member in members):
            raise ValueError("networks must be CPU networks; the population moves them to its device")
        shapes = [[(layer.batch, layer.inputs, layer.outputs) for layer in member.layers]
                  for member in members]
        if any(shape != shapes[0] for shape in shapes):
            raise ValueError("networks must share one shape: batch size and every layer's width")
        self._device = device
        self._count = len(members)
        self._steps = members[0]._steps
        self._shape = shapes[0]
        self._members = None
        self._gpu = None
        if device != "cpu":
            from ._gpu import GPUTraining, device_state
            kinds = [[_kind(layer) for layer in member.layers] for member in members]
            if any(kind != kinds[0] for kind in kinds):
                raise ValueError("networks on a GPU must use the same kind of layers: activation, "
                                 "learning-rate scale, own time constants and backward weights")
            states = [device_state(layer, state) for member in members
                      for layer, state in zip(member.layers, member._validated_state())]
            self._gpu = GPUTraining(device, members[0].layers, states,
                                    [_ACTIVATIONS.index(layer.activation) for layer in members[0].layers],
                                    networks=self._count)
            # What a checkpoint needs beyond the device state, for every network's layers. Copies,
            # so the caller's networks neither change nor keep their buffers alive through this one.
            self._layers = [SimpleNamespace(batch=layer.batch, inputs=layer.inputs, outputs=layer.outputs,
                                            activation=layer.activation, tau_m=layer.tau_m, tau_r=layer.tau_r,
                                            eta_scale=layer.eta_scale)
                            for member in members for layer in member.layers]
        else:
            self._members = members

    @classmethod
    def from_widths(cls, count, batch, widths, *, seed=0, device="cpu", **options):
        """`count` networks built by MultilayerGLE.from_widths, each from its own seeds.

        Network `n` draws its layers from seed + n * layers onward, so no
        two layers share a seed. Every other keyword reaches from_widths.
        """
        count, widths = index(count), list(widths)
        if count < 1:
            raise ValueError("count must be at least 1")
        layers = len(widths) - 1
        return cls((MultilayerGLE.from_widths(batch, widths, seed=seed + network * layers, **options)
                    for network in range(count)), device=device)

    def __len__(self):
        return self._count

    def __repr__(self):
        widths = (self._shape[0][1], *(outputs for _, _, outputs in self._shape))
        return (f"GLEPopulation(networks={self._count}, batch={self._shape[0][0]}, widths={widths}, "
                f"device={self._device!r})")

    @property
    def device(self):
        return self._device

    @property
    def device_metrics(self):
        """GPU execution time and allocated device memory for the last chunk."""
        if self._gpu is None:
            return None
        return {"seconds": self._gpu.seconds, "allocated_bytes": self._gpu.memory_bytes}

    def reset_state(self):
        """Start a new trajectory on every network, keeping the weights and biases."""
        if self._gpu is not None:
            self._gpu.reset()
        else:
            for member in self._members:
                member.reset_state()

    def train(self, inputs, targets, *, dt, tau_m, tau_r, eta, eta_backward=0.0, weight_decay=0.0,
              pal_noise=0.0, pal_rate=0.0, pal_decay=None, pal_seed=0, threads=None):
        """Train every network on its own chunk and return each pre-update mean squared error.

        Inputs hold one sequence per network: FP32 with shape
        (networks, steps, batch, width), or a sequence of the per-network
        sequences MultilayerGLE.train accepts. Targets match, with the output
        width. Every network takes the same number of steps. On the CPU,
        threads caps how many threads share the networks; the result does
        not depend on it. eta_backward is the learning rate of the layers'
        backward weights, and weight_decay and the pal_ settings work as
        MultilayerGLE.run() describes.
        """
        width, outputs = self._shape[0][1], self._shape[-1][2]
        backward_rate = _finite_fp32(eta_backward, "eta_backward")
        alignment = _alignment(pal_noise, pal_rate, pal_decay, pal_seed, self._steps)
        _, *integration = _step_parameters(1, dt, tau_m, tau_r, eta)
        rates = (backward_rate, _weight_keep(integration[3], weight_decay))
        if self._device == "cpu":
            return self._train_on_cpu(inputs, targets, (*integration, *rates), alignment, _thread_count(threads))
        for layer in self._layers:
            _check_time_constants(layer, integration[0])
        batch = self._shape[0][0]
        frames, wanted = self._packed(inputs, width, "inputs"), self._packed(targets, outputs, "targets")
        steps = len(frames) // (self._count * batch * width)
        if len(wanted) != self._count * steps * batch * outputs:
            raise ValueError("inputs and targets must contain the same number of frames")
        if steps == 0:
            raise ValueError("targets must contain at least one frame")
        losses = self._gpu.run(frames, wanted, array("f"), len(self._shape), batch, steps, True,
                               (*integration, *rates), alignment)
        self._steps += steps
        return losses if self._count > 1 else (losses,)

    def _train_on_cpu(self, inputs, targets, integration, alignment, threads):
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        frames, wanted = self._packed(inputs, width, "inputs"), self._packed(targets, outputs, "targets")
        steps = len(frames) // (self._count * batch * width)
        if len(wanted) != self._count * steps * batch * outputs:
            raise ValueError("inputs and targets must contain the same number of frames")
        if steps == 0:
            raise ValueError("targets must contain at least one frame")
        records = [_record(layer, state) for member in self._members
                   for layer, state in zip(member._layers, member._validated_state())]
        models = [model for member in self._members for model in member._models(integration[0])]
        if models and len(models) != len(records):
            raise ValueError("networks must all be plain or all use the same kind of layers")
        losses = array("d", [0.0]) * self._count
        valid = _cpu_backend().train_population(records, models, frames, wanted, losses, self._count, batch,
                                                steps, *integration, alignment, False, threads)
        if not valid or any(loss == -1.0 for loss in losses):
            raise ValueError("state and sequence buffers must match layer dimensions")
        self._steps += steps
        for member in self._members:
            member._steps = self._steps
        return tuple(losses)

    def _packed(self, values, width, name):
        """Every network's chunk in one FP32 buffer, without copying an already packed one."""
        view = self._packed_view(values, width, name)
        if view is not None:
            return view
        chunks = self._chunks(values, width, name)
        if any(len(chunk) != len(chunks[0]) for chunk in chunks):
            raise ValueError(f"{name} must hold the same number of frames for every network")
        packed = array("f")
        for chunk in chunks:
            packed.frombytes(memoryview(chunk).cast("B"))
        return packed

    def _packed_view(self, values, width, name):
        """A flat view of a (networks, steps, batch, width) FP32 buffer, or None for other input."""
        try:
            view = memoryview(values)
        except TypeError:
            return None
        if view.ndim != 4:
            return None
        if view.format != "f":
            raise TypeError(f"{name} expects native FP32, received format {view.format!r}")
        if view.shape[0] != self._count:
            raise ValueError(f"{name} expects {self._count} networks, received {view.shape[0]}")
        if view.shape[2:] != (self._shape[0][0], width):
            raise ValueError(f"{name} expects shape (networks, steps, {self._shape[0][0]}, {width}), "
                             f"received {view.shape}")
        return view.cast("B").cast("f") if view.c_contiguous else memoryview(view.tobytes()).cast("f")

    def _sequences(self, inputs, targets):
        """Each network's packed inputs and targets, and the number of frames they all hold."""
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        sources, wanted = self._chunks(inputs, width, "inputs"), self._chunks(targets, outputs, "targets")
        steps = len(sources[0]) // (batch * width)
        if any(len(source) != steps * batch * width for source in sources) or any(
                len(target) != steps * batch * outputs for target in wanted):
            raise ValueError("every network's inputs and targets must hold the same number of frames")
        return sources, wanted, steps

    def _chunks(self, values, width, name):
        """One packed FP32 sequence per network."""
        batch = self._shape[0][0]
        flat = self._packed_view(values, width, name)
        if flat is not None:
            size = len(flat) // self._count
            return [flat[position * size:(position + 1) * size] for position in range(self._count)]
        chunks = list(values)
        if len(chunks) != self._count:
            raise ValueError(f"{name} expects {self._count} networks, received {len(chunks)}")
        return [_sequence_buffer(chunk, batch, width, f"{name}[{position}]")
                for position, chunk in enumerate(chunks)]

    def fit(self, inputs, targets, *, epochs, dt, tau_m, tau_r, eta, chunk_steps=None, schedule=None,
            reset_each_epoch=True, callback=None, verbose=False, checkpoint=None, repeat=1, **settings):
        """Train every network for `epochs` passes over its sequence and return each pass's mean losses.

        The arguments work as MultilayerGLE.fit describes, with one sequence
        per network as `train` takes them. Each entry of the returned list
        holds one mean loss per network, and callback(epoch, losses) stops
        training by returning False. verbose=True prints each pass's lowest,
        mean and highest loss. A schedule with an observe(loss) method hears
        each pass's mean loss over the networks, and checkpoint, a path, is
        saved after each pass. With repeat=n each frame lasts n steps.
        """
        epochs = index(epochs)
        if epochs < 0:
            raise ValueError("epochs must not be negative")
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        sources, wanted, given = self._sequences(inputs, targets)
        if given == 0:
            raise ValueError("targets must contain at least one frame")
        repeat = _repeat(repeat)
        steps = given * repeat
        length = steps if chunk_steps is None else index(chunk_steps)
        if length < 1:
            raise ValueError("chunk_steps must be at least 1")
        history = []
        for epoch in range(epochs):
            rate = eta if schedule is None else schedule(epoch)
            if reset_each_epoch:
                self.reset_state()
            totals = [0.0] * self._count
            for start in range(0, steps, length):
                stop = min(start + length, steps)
                losses = self.train([_chunk(source, start, stop, batch, width, repeat) for source in sources],
                                    [_chunk(target, start, stop, batch, outputs, repeat) for target in wanted],
                                    dt=dt, tau_m=tau_m, tau_r=tau_r, eta=rate, **settings)
                totals = [total + loss * (stop - start) for total, loss in zip(totals, losses)]
            history.append(tuple(total / steps for total in totals))
            if not all(map(isfinite, history[-1])):
                raise FloatingPointError(f"a loss became {history[-1]} at epoch {epoch}; lower eta")
            if hasattr(schedule, "observe"):
                schedule.observe(sum(history[-1]) / len(history[-1]))
            if checkpoint is not None:
                self.save(checkpoint)
            if verbose:
                print(_spread(epoch, epochs, history[-1]))
            if callback is not None and callback(epoch, history[-1]) is False:
                break
        return history

    def set_eta_scale(self, layer, scale):
        """Multiply layer `layer`'s learning rate and weight decay by `scale` in every network from now on.

        0 freezes the layer, as MultilayerGLE.set_eta_scale describes.
        """
        depth = len(self._shape)
        position = range(depth)[index(layer)]
        scale = _eta_scale(scale)
        if self._gpu is None:
            for member in self._members:
                member.set_eta_scale(position, scale)
            return
        for network in range(self._count):
            self._layers[network * depth + position].eta_scale = scale
        self._gpu.set_eta_scale(position, scale)

    def copy(self, *, device=None):
        """An independent population with the same parameters and state, on `device` or this one's."""
        return type(self).from_state_dicts(self.state_dicts(), device=self._device if device is None else device)

    def network(self, position, *, device="cpu"):
        """A detached MultilayerGLE holding network `position`'s parameters and state, on `device`."""
        checkpoints = self.state_dicts()
        return MultilayerGLE.from_state_dict(checkpoints[range(len(checkpoints))[position]], device=device)

    def evaluate(self, inputs, targets, *, dt, tau_m, tau_r, from_rest=False, threads=None, repeat=1):
        """Each network's mean squared error on its own targets with learning off.

        This is the loss `train` would report with eta=0. It runs on a copy,
        which starts from rest with from_rest=True, so this population's
        weights and traces stay as they are. Each frame lasts `repeat` steps.
        """
        repeat = _repeat(repeat)
        if repeat > 1:
            batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
            sources, wanted, given = self._sequences(inputs, targets)
            inputs = [_chunk(source, 0, given * repeat, batch, width, repeat) for source in sources]
            targets = [_chunk(target, 0, given * repeat, batch, outputs, repeat) for target in wanted]
        trial = self.copy()
        if from_rest:
            trial.reset_state()
        return trial.train(inputs, targets, dt=dt, tau_m=tau_m, tau_r=tau_r, eta=0.0, threads=threads)

    def predict(self, inputs, *, dt, tau_m, tau_r, from_rest=False, threads=None, repeat=1):
        """Each network's output rates for its own inputs, one (steps, batch, outputs) view per network.

        inputs hold one sequence per network, as `train` takes them. The
        networks run forward on a copy with no error signals and no
        learning, as MultilayerGLE.predict runs one network, so this
        population stays as it is; from_rest=True starts the copy from rest.
        Each frame lasts `repeat` steps.
        """
        repeat = _repeat(repeat)
        batch, width = self._shape[0][:2]
        sources = self._chunks(inputs, width, "inputs")
        given = len(sources[0]) // (batch * width)
        if any(len(source) != given * batch * width for source in sources):
            raise ValueError("every network's inputs must hold the same number of frames")
        sequences = [_chunk(source, 0, given * repeat, batch, width, repeat) for source in sources]
        trial = self.copy()
        if from_rest:
            trial.reset_state()
        if trial._gpu is None:
            return [member.predict(sequence, dt=dt, tau_m=tau_m, tau_r=tau_r, threads=threads)
                    for member, sequence in zip(trial._members, sequences)]
        return trial._predict_on_gpu(sequences, given * repeat, dt, tau_m, tau_r)

    def _predict_on_gpu(self, sequences, steps, dt, tau_m, tau_r):
        """Every network's output rates from one forward run without learning, which changes this population."""
        batch, outputs = self._shape[0][0], self._shape[-1][2]
        _, *integration = _step_parameters(1, dt, tau_m, tau_r, 0.0)
        for layer in self._layers:
            _check_time_constants(layer, integration[0])
        frames = array("f")
        for sequence in sequences:
            frames.frombytes(memoryview(sequence).cast("B"))
        size = steps * batch * outputs
        silence, trajectory = array("f", [0]) * (self._count * size), array("f", [0]) * (self._count * size)
        parameters = (*integration, 0.0, _weight_keep(integration[3], 0.0))
        self._gpu.run(frames, silence, trajectory, len(self._shape) - 1, batch, steps, False, parameters,
                      _alignment(0.0, 0.0, None, 0, self._steps))
        self._steps += steps
        captured = memoryview(trajectory).toreadonly()
        return [captured[network * size:(network + 1) * size].cast("B").cast("f", (steps, batch, outputs))
                for network in range(self._count)]

    def state_dicts(self):
        """Return one detached checkpoint per network, as MultilayerGLE.state_dict does."""
        if self._gpu is None:
            return [member.state_dict() for member in self._members]
        entries = [_layer_checkpoint(layer, parts) for layer, parts in zip(self._layers, self._gpu.snapshot())]
        depth = len(self._shape)
        return [{"version": 1, "steps": self._steps, "layers": entries[position * depth:(position + 1) * depth]}
                for position in range(self._count)]

    @classmethod
    def from_state_dicts(cls, checkpoints, *, device="cpu"):
        """Create an independent population from checkpoints produced by state_dicts."""
        return cls((MultilayerGLE.from_state_dict(checkpoint) for checkpoint in checkpoints),
                   device=device)

    def save(self, path):
        """Write every network's checkpoint to `path` as JSON, replacing the file only once it is complete."""
        target = Path(path)
        partial = target.with_name(target.name + ".partial")
        partial.write_text(json.dumps({"version": 1, "networks": self.state_dicts()}, allow_nan=False))
        os.replace(partial, target)

    @classmethod
    def load(cls, path, *, device="cpu"):
        """A population restored from a file that `save` wrote."""
        saved = json.loads(Path(path).read_text())
        if not isinstance(saved, dict) or saved.get("version") != 1 or not isinstance(saved.get("networks"), list):
            raise ValueError(f"{path} does not hold a population that GLEPopulation.save wrote")
        return cls.from_state_dicts(saved["networks"], device=device)
