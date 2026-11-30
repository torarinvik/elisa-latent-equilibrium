"""Networks of one shape trained side by side."""
from array import array

from . import (MultilayerGLE, _ACTIVATIONS, _MODEL_PARTS, _STATE_FIELDS, _check_time_constants,
               _cpu_backend, _layer_checkpoint, _learning_rate, _sequence_buffer, _step_parameters,
               _thread_count)


def _kind(layer):
    """What a layer's device layout depends on beyond its shape."""
    return (layer.activation, *(getattr(layer, name) is None for name in _MODEL_PARTS))


class GLEPopulation:
    """Independent networks of one shape, each trained on its own data.

    On CUDA every network trains in the same kernel launch, so many small
    networks cost little more than one. On the CPU the networks are shared
    out among threads. Metal trains them in turn.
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
        self._shape = shapes[0]
        self._members = None
        self._gpu = None
        if device == "cuda":
            from ._gpu import GPUTraining, device_state
            kinds = [[_kind(layer) for layer in member.layers] for member in members]
            if any(kind != kinds[0] for kind in kinds):
                raise ValueError("networks on a GPU must use the same kind of layers: activation, "
                                 "own time constants and backward weights")
            states = [device_state(layer, state) for member in members
                      for layer, state in zip(member.layers, member._validated_state())]
            self._gpu = GPUTraining(device, members[0].layers, states,
                                    [_ACTIVATIONS.index(layer.activation) for layer in members[0].layers],
                                    networks=self._count)
            # Every network's layers, for what a checkpoint needs beyond the device state.
            self._layers = [layer for member in members for layer in member.layers]
        elif device == "metal":
            self._members = tuple(MultilayerGLE.from_state_dict(member.state_dict(), device=device)
                                  for member in members)
        else:
            self._members = members

    def __len__(self):
        return self._count

    @property
    def device(self):
        return self._device

    @property
    def device_metrics(self):
        """GPU execution time and allocated device memory for the last chunk, on CUDA."""
        if self._gpu is None:
            return None
        return {"seconds": self._gpu.seconds, "allocated_bytes": self._gpu.memory_bytes}

    def train(self, inputs, targets, *, dt, tau_m, tau_r, eta, eta_backward=0.0, threads=None):
        """Train every network on its own chunk and return each pre-update mean squared error.

        Inputs hold one sequence per network: FP32 with shape
        (networks, steps, batch, width), or a sequence of the per-network
        sequences MultilayerGLE.train accepts. Targets match, with the output
        width. Every network takes the same number of steps. On the CPU,
        threads caps how many threads share the networks; the result does
        not depend on it. eta_backward is the learning rate of the layers'
        backward weights.
        """
        width, outputs = self._shape[0][1], self._shape[-1][2]
        backward_rate = _learning_rate(eta_backward, "eta_backward")
        if self._device == "cpu":
            return self._train_on_cpu(inputs, targets,
                                      (*_step_parameters(1, dt, tau_m, tau_r, eta)[1:], backward_rate),
                                      _thread_count(threads))
        if self._gpu is None:
            return tuple(member.train(self._sequence(chunk, width), self._sequence(target, outputs),
                                      dt=dt, tau_m=tau_m, tau_r=tau_r, eta=eta, eta_backward=backward_rate)
                         for member, chunk, target in zip(self._members, self._chunks(inputs, width, "inputs"),
                                                          self._chunks(targets, outputs, "targets")))
        _, *integration = _step_parameters(1, dt, tau_m, tau_r, eta)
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
                               (*integration, backward_rate))
        return losses if self._count > 1 else (losses,)

    def _train_on_cpu(self, inputs, targets, integration, threads):
        batch, width, outputs = *self._shape[0][:2], self._shape[-1][2]
        frames, wanted = self._packed(inputs, width, "inputs"), self._packed(targets, outputs, "targets")
        steps = len(frames) // (self._count * batch * width)
        if len(wanted) != self._count * steps * batch * outputs:
            raise ValueError("inputs and targets must contain the same number of frames")
        if steps == 0:
            raise ValueError("targets must contain at least one frame")
        records = [dict(zip(_STATE_FIELDS, state))
                   for member in self._members for state in member._validated_state()]
        models = [model for member in self._members for model in member._models(integration[0])]
        if models and len(models) != len(records):
            raise ValueError("networks must all be plain or all use the same kind of layers")
        losses = array("d", [0.0]) * self._count
        valid = _cpu_backend().train_population(records, models, frames, wanted, losses, self._count, batch,
                                                steps, *integration, False, threads)
        if not valid or any(loss == -1.0 for loss in losses):
            raise ValueError("state and sequence buffers must match layer dimensions")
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

    def _sequence(self, packed, width):
        """A packed chunk as the (steps, batch, width) matrix sequence a single network takes."""
        batch = self._shape[0][0]
        return memoryview(packed).cast("B").cast("f", (len(packed) // (batch * width), batch, width))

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

    def state_dicts(self):
        """Return one detached checkpoint per network, as MultilayerGLE.state_dict does."""
        if self._gpu is None:
            return [member.state_dict() for member in self._members]
        entries = [_layer_checkpoint(layer, parts) for layer, parts in zip(self._layers, self._gpu.snapshot())]
        depth = len(self._shape)
        return [{"version": 1, "layers": entries[position * depth:(position + 1) * depth]}
                for position in range(self._count)]

    @classmethod
    def from_state_dicts(cls, checkpoints, *, device="cpu"):
        """Create an independent population from checkpoints produced by state_dicts."""
        return cls((MultilayerGLE.from_state_dict(checkpoint) for checkpoint in checkpoints),
                   device=device)
