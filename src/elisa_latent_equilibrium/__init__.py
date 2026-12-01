"""Dense FP32 latent-equilibrium reference operations."""

from array import array
from collections.abc import Sequence
from math import isfinite
from operator import index
import os

from ._datasets import final_rates, folds, mean_rates, present, sequence_batches, split, standardize
from ._initialization import InitializedLayer
from ._metrics import (accuracy, class_scores, confusion_matrix, cross_entropy, one_hot, predicted_labels,
                       top_k_accuracy)
from ._regression_metrics import mean_absolute_error, mean_squared_error, r2_score
from ._toy_datasets import spirals, two_moons
from ._schedules import (cosine_decay, cosine_restarts, exponential_decay, linear_decay, reduce_on_plateau,
                         step_decay, warmup)
from ._workflow import FitHistory, NetworkWorkflow

_STATE_FIELDS = ("weights", "bias", "soma", "error_state", "rates", "errors", "feedback")
# The activations a layer can use, in the order the CPU backend numbers them.
_ACTIVATIONS = ("linear", "tanh", "logistic", "relu", "softmax", "leaky_relu", "elu", "softplus")
# Past this many threads the wide layers gain little, so more must be asked for.
_DEFAULT_THREAD_LIMIT = 16
# Noise seeds and step counts are 32-bit on every backend.
_COUNTER_RANGE = 2**32


def _cpu_backend():
    try:
        from . import _cpu
    except ImportError as error:
        raise RuntimeError("unable to load the CPU backend; build it with make") from error
    return _cpu


def _buffer(values, size, name):
    try:
        # bytes and bytearray are numeric sequences here. Passing either
        # directly to array() would reinterpret groups of four bytes as FP32.
        result = array("f", iter(values) if isinstance(values, (bytes, bytearray)) else values)
    except TypeError as error:
        raise TypeError(f"{name} expects numeric FP32 input of length {size}") from error
    if len(result) != size:
        raise ValueError(f"{name} expects {size} values, received {len(result)}")
    return result


def _matrix(values, rows, columns, name, *, state=(), borrow=False):
    """Normalize flat iterables and row-major FP32 matrices for the native view."""
    # Copy an already flat FP32 array directly, preserving snapshot semantics.
    if type(values) is array and not borrow and values.typecode == "f" and len(values) == rows * columns:
        return values[:]
    try:
        view = memoryview(values)
    except TypeError:
        if isinstance(values, Sequence) and not isinstance(values, str) and len(values) and isinstance(values[0], (Sequence, array)):
            if len(values) != rows:
                raise ValueError(f"{name} expects {rows} rows, received {len(values)}")
            result = array("f")
            for position, row in enumerate(values):
                if not isinstance(row, (Sequence, array)) or len(row) != columns:
                    raise ValueError(f"{name} row {position} expects {columns} values")
                try:
                    result.extend(iter(row))
                except TypeError as error:
                    raise TypeError(
                        f"{name} row {position} expects numeric FP32 input of length {columns}"
                    ) from error
            return result
        return _buffer(values, rows * columns, name)

    if view.ndim == 1 and view.format != "f":
        return _buffer(values, rows * columns, name)
    if view.shape not in ((rows * columns,), (rows, columns)):
        raise ValueError(f"{name} expects {rows} by {columns} or {rows * columns} flat values, received {view.shape}")
    if view.format != "f":
        raise TypeError(f"{name} expects a native FP32 matrix, received format {view.format!r}")

    # An array owns its allocation. Other exporters can hide a shared base
    # (for example through frombuffer), so snapshot those before state updates.
    if borrow and view.c_contiguous and type(view.obj) in (array, bytes) and all(
        view.obj is not field for field in state
    ):
        return view if view.ndim == 1 else view.cast("B").cast("f")
    result = array("f")
    result.frombytes(view.cast("B") if view.c_contiguous else view.tobytes())
    return result


def _thread_count(threads):
    """The number of CPU threads to offer the backend: the caller's, or one per available core."""
    if threads is None:
        try:
            return min(len(os.sched_getaffinity(0)), _DEFAULT_THREAD_LIMIT)
        except AttributeError:
            return min(os.cpu_count() or 1, _DEFAULT_THREAD_LIMIT)
    count = index(threads)
    if count < 1:
        raise ValueError("threads must be at least 1")
    return count


def _time_constants(values, count, name):
    """One positive, finite FP32 time constant per neuron."""
    constants = _buffer(values, count, name)
    if not all(isfinite(value) and value > 0 for value in constants):
        raise ValueError(f"{name} expects positive, finite time constants")
    return constants


def _finite_fp32(value, name):
    """A finite FP32 number."""
    try:
        rate = array("f", [value])[0]
    except (TypeError, OverflowError) as error:
        raise type(error)(f"{name} expects a finite FP32 number") from error
    if not isfinite(rate):
        raise ValueError(f"{name} expects a finite FP32 number")
    return rate


def _eta_scale(value):
    """A layer's learning-rate scale: a finite FP32 number, at least zero."""
    scale = _finite_fp32(value, "eta_scale")
    if scale < 0:
        raise ValueError("eta_scale must not be negative")
    return scale


def _weight_keep(eta, weight_decay):
    """What each step multiplies the forward weights by: one less eta times the weight decay.

    Worked out once in FP32 so every backend scales by the same number.
    """
    decay = _finite_fp32(weight_decay, "weight_decay")
    if decay < 0:
        raise ValueError("weight_decay must not be negative")
    keep = array("f", [1.0 - array("f", [eta * decay])[0]])[0]
    if not keep > 0:
        raise ValueError("eta times weight_decay must be less than one")
    return keep


def _check_time_constants(layer, dt):
    """Refuse a layer whose own time constants are shorter than the step."""
    for name in ("tau_m", "tau_r"):
        if getattr(layer, name) is not None and min(getattr(layer, name)) < dt:
            raise ValueError(f"every {name} must be at least dt")


def _alignment(pal_noise, pal_rate, pal_decay, pal_seed, step):
    """Phaseless Alignment Learning settings, as every backend takes them."""
    deviation = _finite_fp32(pal_noise, "pal_noise")
    decay = (array("f", [deviation * deviation])[0] if pal_decay is None
             else _finite_fp32(pal_decay, "pal_decay"))
    if deviation < 0 or decay < 0:
        raise ValueError("pal_noise and pal_decay must not be negative")
    try:
        seed = index(pal_seed)
    except TypeError as error:
        raise TypeError("pal_seed expects an integer") from error
    if not 0 <= seed < _COUNTER_RANGE:
        raise ValueError("pal_seed must be a nonnegative 32-bit integer")
    return {"deviation": deviation, "rate": _finite_fp32(pal_rate, "pal_rate"), "decay": decay,
            "seed": seed, "first_step": step % _COUNTER_RANGE}


def _step_parameters(steps, dt, tau_m, tau_r, eta):
    try:
        steps = index(steps)
    except TypeError as error:
        raise TypeError("steps expects a nonnegative integer") from error
    if steps < 0:
        raise ValueError("steps expects a nonnegative integer")

    parameters = array("f")
    for name, value in zip(("dt", "tau_m", "tau_r", "eta"), (dt, tau_m, tau_r, eta)):
        try:
            parameters.append(value)
        except TypeError as error:
            raise TypeError(f"{name} expects a finite FP32 number") from error
        except OverflowError as error:
            raise OverflowError(f"{name} expects a finite FP32 number") from error
        except ValueError as error:
            raise ValueError(f"{name} expects a finite FP32 number") from error
        if not isfinite(parameters[-1]):
            raise ValueError(f"{name} expects a finite FP32 number")
    dt, tau_m, tau_r, eta = parameters
    if dt <= 0:
        raise ValueError("dt must be positive after FP32 conversion")
    if tau_m < dt:
        raise ValueError("tau_m must be at least dt")
    if tau_r < dt:
        raise ValueError("tau_r must be at least dt")
    return steps, dt, tau_m, tau_r, eta


class DenseGLE(InitializedLayer):
    """One GLE layer with persistent FP32 state.

    Weights have shape (outputs, inputs) and bias has length outputs.
    The constructor copies both so each layer owns its parameters.

    A plain layer is linear, takes its time constants from each call, and
    sends errors to its inputs through its transposed weights. activation
    names another rate function: "tanh", "logistic", "relu", "leaky_relu",
    "elu", "softplus", or "softmax" for a last layer trained on targets. tau_m and tau_r give each neuron
    its own membrane and prospective time constant. backward_weights, of
    shape (inputs, outputs), carry the errors instead of the transposed
    weights, and learn to follow them when a call sets eta_backward.
    aligned_weights, of the same shape, are what Phaseless Alignment
    Learning aligns to the forward weights; they start as a copy of the
    backward weights unless given. eta_scale multiplies the learning rate
    and the weight decay of the layer's forward weights and bias; 0 freezes
    them.
    """

    def __init__(self, batch, inputs, outputs, weights, *, bias=None, activation="linear",
                 tau_m=None, tau_r=None, backward_weights=None, aligned_weights=None, eta_scale=1.0):
        self.batch, self.inputs, self.outputs = map(index, (batch, inputs, outputs))
        if min(self.batch, self.inputs, self.outputs) < 1:
            raise ValueError("layer dimensions must be positive")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; choose one of {', '.join(_ACTIVATIONS)}")
        batch, inputs, outputs = self.batch, self.inputs, self.outputs
        self.weights = _matrix(weights, outputs, inputs, "weights")
        self.activation = activation
        self.eta_scale = _eta_scale(eta_scale)
        self.tau_m = None if tau_m is None else _time_constants(tau_m, outputs, "tau_m")
        self.tau_r = None if tau_r is None else _time_constants(tau_r, outputs, "tau_r")
        self.backward_weights = (None if backward_weights is None
                                 else array("f", _matrix(backward_weights, inputs, outputs, "backward_weights")))
        if aligned_weights is not None and backward_weights is None:
            raise ValueError("aligned_weights belong to a layer with backward_weights")
        self.aligned_weights = (None if backward_weights is None
                                else array("f", self.backward_weights) if aligned_weights is None
                                else array("f", _matrix(aligned_weights, inputs, outputs, "aligned_weights")))
        self.error_slope = None if backward_weights is None else array("f", [0]) * (batch * outputs)
        zeros = array("f", [0])
        self.bias = zeros * outputs if bias is None else _buffer(bias, outputs, "bias")
        self.soma = zeros * (batch * outputs)
        self.error_state = zeros * (batch * outputs)
        self.rates = zeros * (batch * outputs)
        self.errors = zeros * (batch * outputs)
        self.feedback = zeros * (batch * inputs)

    def __repr__(self):
        return (f"DenseGLE(batch={self.batch}, inputs={self.inputs}, outputs={self.outputs}, "
                f"activation={self.activation!r})")

    @property
    def is_plain(self):
        """Whether the layer is linear, shares the call's time constants, and has no backward weights."""
        return (self.activation == "linear" and self.tau_m is None and self.tau_r is None
                and self.backward_weights is None)

    def _model(self, dt):
        """What sets the layer apart from a plain one, as the CPU backend takes it."""
        empty = array("f")
        _check_time_constants(self, dt)
        return {"activation": _ACTIVATIONS.index(self.activation),
                "tau_m": empty if self.tau_m is None else self.tau_m,
                "tau_r": empty if self.tau_r is None else self.tau_r,
                "backward": empty if self.backward_weights is None else self.backward_weights,
                "error_slope": empty if self.error_slope is None else self.error_slope,
                "aligned": empty if self.aligned_weights is None else self.aligned_weights}

    @property
    def rates_view(self):
        """Live, read-only FP32 matrix of shape (batch, outputs)."""
        return memoryview(self.rates).cast("B").cast("f", (self.batch, self.outputs)).toreadonly()

    @property
    def feedback_view(self):
        """Live, read-only FP32 matrix of shape (batch, inputs)."""
        return memoryview(self.feedback).cast("B").cast("f", (self.batch, self.inputs)).toreadonly()

    def reset_state(self):
        """Start a new trajectory with the current weights and bias."""
        zeros = array("f", [0]) * (self.batch * self.outputs)
        for field in (self.soma, self.error_state, self.rates, self.errors):
            field[:] = zeros
        self.feedback[:] = zeros if self.inputs == self.outputs else array("f", [0]) * len(self.feedback)
        if self.error_slope is not None:
            self.error_slope[:] = zeros

    def _state_buffers(self):
        state = tuple(getattr(self, name) for name in _STATE_FIELDS)
        if len({id(x) for x in state}) != len(state) or any(
            type(x) is not array or x.typecode != "f" for x in state
        ):
            raise ValueError("state buffers must be independent FP32 arrays")
        return state

    def advance(self, inputs, signals, *, steps=1, dt, tau_m, tau_r, eta):
        """Advance with fixed inputs and incoming errors. Eta is the SGD gain per step.

        Inputs have shape (batch, inputs) and signals have shape (batch, outputs).
        Pass flat numeric iterables or two-dimensional native FP32 buffers.
        Contiguous FP32 views backed by independent Python arrays can be borrowed
        for this call. Inputs sharing layer state are snapshotted before stepping.
        """
        *timing, eta = _step_parameters(steps, dt, tau_m, tau_r, eta)
        parameters = (*timing, eta * self.eta_scale)
        b, i, o = self.batch, self.inputs, self.outputs
        state = self._state_buffers()
        input_values = _matrix(inputs, b, i, "inputs", state=state, borrow=True)
        signal_values = _matrix(signals, b, o, "signals", state=state, borrow=True)
        if not _cpu_backend().advance(*state, input_values, signal_values,
                            b, i, o, *parameters):
            raise ValueError("state buffers must match the layer dimensions")

def _sequence_buffer(values, rows, columns, name):
    """Normalize a sequence of matrices into one native FP32 buffer."""
    try:
        view = memoryview(values)
    except TypeError:
        view = None
    if view is not None and view.ndim == 3:
        if view.shape[1:] != (rows, columns):
            raise ValueError(f"{name} expects shape (steps, {rows}, {columns}), received {view.shape}")
        if view.format != "f":
            raise TypeError(f"{name} expects native FP32, received format {view.format!r}; convert to float32")
        if not view.nbytes:
            return array("f")
        if view.c_contiguous and type(view.obj) is bytes:
            return view.cast("B").cast("f")
        packed = array("f")
        packed.frombytes(view.cast("B") if view.c_contiguous else view.tobytes())
        return packed

    packed = array("f")
    for position, frame in enumerate(values):
        if type(frame) is array and frame.typecode == "f" and len(frame) == rows * columns:
            packed.extend(frame)
        else:
            matrix = _matrix(frame, rows, columns, f"{name}[{position}]", borrow=True)
            packed.frombytes(memoryview(matrix).cast("B"))
    return packed


_MODEL_FIELDS = ("activation", "tau_m", "tau_r", "backward_weights", "aligned_weights", "eta_scale")
# The parts of a layer's state that only some layers have, in the order checkpoints list them.
_MODEL_PARTS = ("tau_m", "tau_r", "backward_weights", "error_slope", "aligned_weights")


def _borrowed(buffer):
    """The buffer itself, for a checkpoint that a constructor, which copies every buffer, takes at once."""
    return buffer


def _layer_checkpoint(layer, parts, detach=list):
    """One layer's checkpoint entry from its buffers followed by its model parts, None where absent.

    detach turns each buffer into the entry's value: a list, the entry's
    own copy, for a checkpoint that may be kept or written out, or
    `_borrowed` for one that only builds another network.
    """
    entry = {"batch": layer.batch, "inputs": layer.inputs, "outputs": layer.outputs,
             **{name: detach(buffer) for name, buffer in zip(_STATE_FIELDS, parts)}}
    model = dict(zip(_MODEL_PARTS, parts[len(_STATE_FIELDS):]))
    # A plain layer adds nothing, so its checkpoint reads the same as before layers had models.
    if layer.activation != "linear" or any(part is not None for part in model.values()):
        entry["activation"] = layer.activation
        entry.update((name, detach(part)) for name, part in model.items() if part is not None)
    if layer.eta_scale != 1.0:
        entry["eta_scale"] = layer.eta_scale
    return entry


def _record(layer, state):
    """A CPU layer's buffers and learning-rate scale, as the CPU backend takes them."""
    return {**dict(zip(_STATE_FIELDS, state)), "eta_scale": layer.eta_scale}


def _host_parts(layer, state):
    """A CPU layer's buffers followed by its model parts."""
    return (*state, *(getattr(layer, name) for name in _MODEL_PARTS))


class MultilayerGLE(NetworkWorkflow):
    """A chain of dense layers with staggered, one-step feedback at each connection."""

    def __init__(self, layers, *, device="cpu"):
        self._layers = tuple(layers)
        if not self._layers:
            raise ValueError("layers must contain at least one DenseGLE")
        if device not in ("cpu", "metal", "cuda"):
            raise ValueError(f"unknown device {device!r}; choose cpu, metal, or cuda")
        self._device = device
        self._gpu = None
        # How many steps the network has taken, which picks the noise Phaseless Alignment Learning draws.
        self._steps = 0
        states = self._validated_state()
        if any(layer.activation == "softmax" for layer in self._layers[:-1]):
            raise ValueError("softmax is an activation for the last layer")
        if device != "cpu":
            from ._gpu import GPUTraining, device_state
            self._gpu = GPUTraining(device, self._layers,
                                    [device_state(layer, state) for layer, state in zip(self._layers, states)],
                                    [_ACTIVATIONS.index(layer.activation) for layer in self._layers])
            # Only these private templates remain on the host: shapes and what never changes.
            from types import SimpleNamespace
            self._layers = tuple(SimpleNamespace(batch=layer.batch, inputs=layer.inputs,
                                                 outputs=layer.outputs, activation=layer.activation,
                                                 tau_m=layer.tau_m, tau_r=layer.tau_r, eta_scale=layer.eta_scale)
                                 for layer in self._layers)

    @property
    def device(self):
        return self._device

    @property
    def device_metrics(self):
        """GPU execution time and allocated device memory for the last chunk."""
        if self._gpu is None:
            return None
        return {"seconds": self._gpu.seconds, "allocated_bytes": self._gpu.memory_bytes,
                "phase_seconds": self._gpu.phase_seconds}

    @property
    def layers(self):
        """Live CPU layers or detached snapshots of the GPU layers."""
        if self._gpu is None:
            return self._layers
        return self.from_state_dict(self.state_dict()).layers

    def reset_state(self):
        """Start a new trajectory with the current weights and biases."""
        if self._gpu is not None:
            self._gpu.reset()
        else:
            for layer in self._layers:
                layer.reset_state()

    def _validated_state(self):
        states = []
        seen = set()
        batch = self._layers[0].batch
        width = self._layers[0].inputs
        for position, layer in enumerate(self._layers):
            if layer.batch != batch or layer.inputs != width or min(batch, width, layer.outputs) < 1:
                raise ValueError(f"layers[{position}] dimensions must match the preceding connection")
            state = layer._state_buffers()
            sizes = (width * layer.outputs, layer.outputs, *((batch * layer.outputs,) * 4), batch * width)
            for name, buffer, size in zip(_STATE_FIELDS, state, sizes):
                if len(buffer) != size:
                    raise ValueError(f"layers[{position}].{name} expects {size} values, received {len(buffer)}")
                if id(buffer) in seen:
                    raise ValueError(f"layers[{position}].{name} must have independent storage")
                seen.add(id(buffer))
            states.append(state)
            width = layer.outputs
        return states

    def run(self, inputs, signals, *, dt, tau_m, tau_r, eta, eta_backward=0.0, weight_decay=0.0,
            pal_noise=0.0, pal_rate=0.0, pal_decay=None, pal_seed=0, record_layer=None, threads=None):
        """Train on paired sequences of batch matrices, taking one step per pair.

        With record_layer set, return a read-only FP32 snapshot with shape
        (steps, batch, selected width). An empty chunk returns an empty view.
        Negative indices select layers from the end of the chain. On the CPU,
        threads caps how many threads wide layers spread over; the result
        does not depend on it. eta_backward is the learning rate of the
        layers' backward weights. weight_decay shrinks every forward weight
        by eta times its value at each step, before the gradient is added;
        biases and backward weights do not decay.

        A positive pal_noise turns on Phaseless Alignment Learning: neurons
        below a layer with backward weights receive uniform noise of that
        standard deviation at every step, the layer's aligned weights learn
        from it at pal_rate and decay by pal_decay, and eta_backward then
        trains the backward weights against the aligned weights instead of
        the forward weights. pal_decay defaults to pal_noise squared. The
        noise depends on pal_seed and the network's step count, so a run
        repeats.
        """
        return self._run(inputs, signals, "signals", dt, tau_m, tau_r, eta, record_layer,
                         threads=threads, eta_backward=eta_backward, weight_decay=weight_decay,
                         alignment=(pal_noise, pal_rate, pal_decay, pal_seed))

    def train(self, inputs, targets, *, dt, tau_m, tau_r, eta, eta_backward=0.0, weight_decay=0.0,
              pal_noise=0.0, pal_rate=0.0, pal_decay=None, pal_seed=0, record_layer=None, vectorized=False,
              threads=None):
        """Train on targets and return pre-update mean squared error.

        With record_layer set, return (mean_loss, trajectory). An empty
        chunk raises ValueError. Set eta=0 to evaluate with frozen weights.
        With vectorized=True, wide projections may reassociate FP32
        arithmetic. Use it when all projection arithmetic stays finite.
        On the CPU, threads caps how many threads wide layers spread over;
        the result does not depend on it. eta_backward is the learning rate
        of the layers' backward weights, weight_decay shrinks the forward
        weights as run() describes, and the pal_ settings turn on Phaseless
        Alignment Learning as run() describes. The loss is the mean
        squared distance between rates and targets for every activation.
        """
        return self._run(inputs, targets, "targets", dt, tau_m, tau_r, eta, record_layer,
                         vectorized=vectorized, threads=threads, eta_backward=eta_backward,
                         weight_decay=weight_decay,
                         alignment=(pal_noise, pal_rate, pal_decay, pal_seed))

    def _models(self, dt):
        """One model per layer for the CPU backend, or none when every layer is plain."""
        return [] if all(layer.is_plain for layer in self._layers) else [layer._model(dt) for layer in self._layers]

    def _run(self, inputs, values, values_name, dt, tau_m, tau_r, eta, record_layer, *, vectorized=False,
             threads=None, eta_backward=0.0, weight_decay=0.0, alignment=(0.0, 0.0, None, 0)):
        supervised = values_name == "targets"
        _, *integration = _step_parameters(1, dt, tau_m, tau_r, eta)
        integration.append(_finite_fp32(eta_backward, "eta_backward"))
        integration.append(_weight_keep(integration[3], weight_decay))
        alignment = _alignment(*alignment, self._steps)
        if self._gpu is not None:
            for layer in self._layers:
                _check_time_constants(layer, integration[0])
        states = self._validated_state() if self._gpu is None else None
        layer_count = len(self._layers)
        recorded_index = layer_count
        if record_layer is not None:
            recorded_index = index(record_layer)
            if recorded_index < 0:
                recorded_index += layer_count
            if not 0 <= recorded_index < layer_count:
                raise IndexError("record_layer is out of range")
        first, last = self._layers[0], self._layers[-1]
        batch = first.batch
        frames = _sequence_buffer(inputs, batch, first.inputs, "inputs")
        incoming = _sequence_buffer(values, batch, last.outputs, values_name)
        steps = len(frames) // (batch * first.inputs)
        if len(incoming) != steps * batch * last.outputs:
            raise ValueError(f"inputs and {values_name} must contain the same number of frames")
        if steps == 0:
            if supervised:
                raise ValueError("targets must contain at least one frame")
            return None if record_layer is None else memoryview(array("f")).toreadonly()

        recorded_width = 0 if record_layer is None else self._layers[recorded_index].outputs
        stride = batch * recorded_width
        trajectory = array("f", [0]) * (steps * stride)
        if self._gpu is not None:
            loss = self._gpu.run(frames, incoming, trajectory, recorded_index, batch, steps,
                                 supervised, integration, alignment)
        else:
            _cpu = _cpu_backend()
            records = [_record(layer, state) for layer, state in zip(self._layers, states)]
            arguments = (records, self._models(integration[0]), frames, incoming, trajectory, recorded_index,
                         batch, steps, *integration, alignment)
            if supervised:
                loss = _cpu.train_sequence(*arguments, vectorized, _thread_count(threads))
                valid = loss != -1.0
            else:
                loss = None
                valid = _cpu.advance_sequence(*arguments, _thread_count(threads))
            if not valid:
                raise ValueError("state and sequence buffers must match layer dimensions")
        self._steps += steps
        if record_layer is None:
            return loss
        captured = memoryview(trajectory).toreadonly().cast("B").cast(
            "f", (steps, batch, recorded_width))
        return (loss, captured) if supervised else captured

    def state_dict(self):
        """Return detached Python data containing parameters and all dynamic state."""
        return self._checkpoint(list)

    def _checkpoint(self, detach):
        """The parameters and state, each buffer detached by `detach` as `_layer_checkpoint` describes."""
        if self._gpu is not None:
            parts = self._gpu.snapshot()
        else:
            parts = (_host_parts(layer, state) for layer, state in zip(self._layers, self._validated_state()))
        return {"version": 1, "steps": self._steps,
                "layers": [_layer_checkpoint(layer, state, detach) for layer, state in zip(self._layers, parts)]}

    @classmethod
    def from_state_dict(cls, checkpoint, *, device="cpu"):
        """Create an independent network from a checkpoint produced by state_dict."""
        if checkpoint["version"] != 1:
            raise ValueError("unsupported checkpoint version")
        layers = []
        for position, state in enumerate(checkpoint["layers"]):
            layer = DenseGLE(state["batch"], state["inputs"], state["outputs"],
                             state["weights"], bias=state["bias"],
                             **{name: state[name] for name in _MODEL_FIELDS if name in state})
            for name in (*_STATE_FIELDS[2:], *(("error_slope",) if "error_slope" in state else ())):
                buffer = getattr(layer, name)
                buffer[:] = _buffer(state[name], len(buffer), f"layers[{position}].{name}")
            layers.append(layer)
        network = cls(layers, device=device)
        network._steps = index(checkpoint.get("steps", 0))
        return network


from ._devices import available_devices  # noqa: E402  (imports names defined above)
from ._population import GLEPopulation  # noqa: E402  (imports names defined above)
from ._two_layer import TwoLayerGLE  # noqa: E402  (imports names defined above)

__all__ = ["DenseGLE", "FitHistory", "GLEPopulation", "MultilayerGLE", "TwoLayerGLE", "accuracy",
           "available_devices", "class_scores", "confusion_matrix", "cosine_decay", "cosine_restarts",
           "cross_entropy", "exponential_decay", "final_rates", "folds", "linear_decay", "mean_absolute_error",
           "mean_rates",
           "mean_squared_error", "one_hot", "predicted_labels", "present", "r2_score", "reduce_on_plateau",
           "sequence_batches", "spirals", "split", "standardize", "step_decay", "top_k_accuracy", "two_moons",
           "warmup"]
