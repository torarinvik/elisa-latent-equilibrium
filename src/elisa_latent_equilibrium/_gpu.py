"""Native GPU command submission and packed model state."""
from array import array
import atexit
from ctypes import (CDLL, byref, c_char_p, c_double, c_float, c_uint, c_ulonglong,
                    c_void_p, create_string_buffer)
import os
from pathlib import Path
import sys
from threading import Lock

from ._descent import _QUIET_ADAM

_UINT_MAX = 2**32 - 1
# The offset the kernels read as "this layer has no such part".
_ABSENT = _UINT_MAX
# How many buffers every layer has, ahead of the parts only some layers have.
_PLAIN_PARTS = 7
# Where `device_state` puts what a new trajectory starts from zero: the soma and error
# potentials, rates, errors and feedback, and each error's last slope.
_DYNAMIC_PARTS = (2, 3, 4, 5, 6, 10)
# Where `device_state` puts the parts a checkpoint keeps, in the order checkpoints list them:
# the seven buffers, the time constants, the backward weights, the last slopes, the aligned weights,
# the velocities and the second moments.
_CHECKPOINT_PARTS = (*range(11), 14, 17, 18)
# Where `device_state` puts each moment.
_MOMENT_PARTS = {"velocity": 17, "second_moment": 18}
# Where a layer's layout keeps, counted back from its end, the momentum, whether it looks ahead by
# Nesterov's rule, Adam's settings and the learning-rate scale, which follow the offsets of its parts.
_MOMENTUM_FIELD, _NESTEROV_FIELD, _ADAM_FIELDS, _ETA_SCALE_FIELD = 7, 6, (5, 4, 3, 2), 1
# Each backend library loaded once, and its kernels compiled once, for every trainer of the process.
_BACKENDS = {}
_BACKENDS_LOCK = Lock()


def _kernel_source(device, library):
    """The kernels shipped beside the backend library: source Metal compiles, PTX the CUDA driver
    compiles, or a code object HIP loads as it is."""
    if device == "metal":
        folder = library.with_name("_metal_sources")
        return b"\n".join((folder / name).read_bytes() for name in ("layout.h", "training.h", "kernels.h"))
    if device == "rocm":
        return library.with_name("_rocm_kernels.hsaco").read_bytes()
    return library.with_name("_cuda_kernels.ptx").read_bytes()


def _backend(device):
    """The loaded library for `device`, and its kernels compiled once where the backend can share them.

    The second value is None where each trainer compiles its own kernels.
    """
    with _BACKENDS_LOCK:
        if device in _BACKENDS:
            return _BACKENDS[device]
        extension = ".dylib" if device == "metal" else ".so"
        library = Path(__file__).with_name("_" + device + extension)
        try:
            native = CDLL(str(library))
        except OSError as error:
            raise RuntimeError(f"unable to load the {device} backend; run make {device}: {error}") from error
        _declare(native)
        compiled = None
        if hasattr(native, "elisa_gpu_compile"):
            native.elisa_gpu_compile.argtypes = [c_char_p, c_void_p]
            native.elisa_gpu_compile.restype = c_void_p
            native.elisa_gpu_create_compiled.argtypes = [c_void_p, c_void_p, c_uint, c_void_p]
            native.elisa_gpu_create_compiled.restype = c_void_p
            native.elisa_gpu_release_compiled.argtypes = [c_void_p]
            native.elisa_gpu_release_compiled.restype = None
            error = create_string_buffer(1024)
            compiled = native.elisa_gpu_compile(_kernel_source(device, library), error)
            if not compiled:
                raise RuntimeError(f"{device}: {error.value.decode(errors='replace')}")
            # Trainers hold their own references, so the shared kernels can go first at exit.
            atexit.register(native.elisa_gpu_release_compiled, compiled)
        _BACKENDS[device] = (native, library, compiled)
        return _BACKENDS[device]


def _declare(native):
    """Give the entry points every backend exports their C signatures."""
    native.elisa_gpu_create.argtypes = [c_char_p, c_void_p, c_uint, c_void_p]
    native.elisa_gpu_create.restype = c_void_p
    native.elisa_gpu_destroy.argtypes = [c_void_p]
    native.elisa_gpu_destroy.restype = None
    native.elisa_gpu_read.argtypes = [c_void_p, c_void_p, c_uint, c_void_p]
    native.elisa_gpu_zero.argtypes = [c_void_p, c_void_p, c_uint, c_void_p]
    native.elisa_gpu_run.argtypes = [
        c_void_p, c_void_p, c_uint, c_void_p, c_void_p, c_uint, c_uint,
        c_uint, c_uint, c_float, c_float, c_float, c_float, c_float, c_float,
        c_float, c_float, c_float, c_uint, c_uint, c_void_p,
        c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
    ]
    # Layer count is followed by the network count. The rest matches elisa_gpu_run.
    native.elisa_gpu_run_networks.argtypes = [
        c_void_p, c_void_p, c_uint, c_uint, *native.elisa_gpu_run.argtypes[3:]]
    if hasattr(native, "elisa_gpu_keep"):
        native.elisa_gpu_keep.argtypes = [c_void_p, c_void_p, c_uint, c_void_p]
        native.elisa_gpu_keep.restype = c_void_p
        native.elisa_gpu_release_kept.argtypes = [c_void_p, c_void_p]
        native.elisa_gpu_release_kept.restype = None
        native.elisa_gpu_run_networks_kept.argtypes = native.elisa_gpu_run_networks.argtypes


def device_state(layer, state):
    """A layer's device state: its seven buffers, then each further part, or None where it has none.

    The further parts are the per-neuron time constants, the backward
    weights, what learning those keeps between and within steps, the
    aligned weights with what learning them keeps within a step, and the
    velocities and second moments of the forward weights and biases.
    """
    learns = layer.backward_weights is not None
    zeros = lambda count: array("f", [0]) * count if learns else None
    neurons, inputs = layer.batch * layer.outputs, layer.batch * layer.inputs
    return (*state, layer.tau_m, layer.tau_r, layer.backward_weights, layer.error_slope,
            zeros(neurons), zeros(neurons), zeros(inputs), layer.aligned_weights, zeros(neurons), zeros(inputs),
            layer.velocity or None, layer.second_moment or None)


def _float_bits(value):
    """The 32 bits of an FP32 number, as a layout field holds them."""
    return array("I", array("f", [value]).tobytes())[0]


def _pointer(values):
    if not len(values):
        return None
    view = memoryview(values)
    if type(view.obj) is bytes and view.nbytes == len(view.obj):
        # A full view starts at the first byte. ctypes keeps this owner alive
        # until native submission, including any asynchronous upload, finishes.
        return c_char_p(view.obj)
    buffer_type = c_float * len(values)
    return (buffer_type.from_buffer_copy(values) if view.readonly
            else buffer_type.from_buffer(values))


class DeviceFrames:
    """FP32 values a trainer copied into device memory of their own, which its chunks read in place of host frames.

    The memory lives as long as this object. It keeps the trainer that made
    it alive, and with it the device's context.
    """

    def __init__(self, training, values):
        self._training = training
        self._count = len(values)
        error = create_string_buffer(1024)
        with training._lock:
            training._check_state()
            self.address = training._library.elisa_gpu_keep(training._handle, _pointer(values), self._count, error)
        if not self.address:
            raise RuntimeError(error.value.decode(errors="replace"))

    def __len__(self):
        return self._count

    def __del__(self):
        # No lock: a collection may run while this thread holds the trainer's.
        if getattr(self, "address", None):
            self._training._library.elisa_gpu_release_kept(self._training._handle, self.address)


class GPUTraining:
    """Model state on a GPU.

    `states` holds what `device_state` gives for every layer of every
    network, network by network. `activations` numbers each layer's
    activation, which the networks share.
    """

    def __init__(self, device, layers, states, activations, networks=1):
        self._handle = None
        self._failed = False
        self._lock = Lock()
        if device == "metal" and sys.platform != "darwin":
            raise RuntimeError("Metal requires macOS and a Metal-capable GPU")
        if device == "cuda" and not sys.platform.startswith("linux"):
            raise RuntimeError("CUDA requires Linux with a compatible NVIDIA GPU and CUDA toolkit")
        if device == "rocm" and not sys.platform.startswith("linux"):
            raise RuntimeError("ROCm requires Linux with a supported AMD GPU and ROCm's HIP and hipBLAS")
        self._library, library, compiled = _backend(device)
        native = self._library

        initial = array("f")
        offsets = []
        dynamic = []
        self._counts = tuple(tuple(None if part is None else len(part) for part in state)
                             for state in states)
        self._networks = networks
        # Kernels find later networks from the first one's offsets.
        for position, state in enumerate(states):
            described = position < len(layers)
            if described:
                offsets.extend((layers[position].inputs, layers[position].outputs))
            for slot, part in enumerate(state):
                if described and slot == _PLAIN_PARTS:
                    offsets.append(activations[position])
                if described:
                    offsets.append(_ABSENT if part is None else len(initial))
                if part is not None:
                    if slot in _DYNAMIC_PARTS:
                        dynamic.extend((len(initial), len(part)))
                    initial.extend(part)
            if described:
                # The momentum, Nesterov's flag and Adam's settings, which each chunk sets, then the
                # learning-rate scale.
                offsets.extend((_float_bits(0.0), 0, 0, 0, _float_bits(0.0), _float_bits(0.0),
                                _float_bits(layers[position].eta_scale)))
        self._count = len(initial)
        if self._count > _UINT_MAX:
            raise ValueError("model state exceeds the GPU backend's 32-bit indexing limit")
        self._layout = (c_uint * len(offsets))(*offsets)
        self._dynamic = (c_uint * len(dynamic))(*dynamic)
        self._layer_count = len(layers)
        self._signal_stride = layers[-1].batch * layers[-1].outputs
        error = create_string_buffer(1024)
        if compiled is not None:
            self._handle = native.elisa_gpu_create_compiled(compiled, _pointer(initial), self._count, error)
        else:
            self._handle = native.elisa_gpu_create(_kernel_source(device, library), _pointer(initial), self._count,
                                                   error)
        if not self._handle:
            raise RuntimeError(f"{device}: {error.value.decode(errors='replace')}")
        self.seconds = 0.
        self.memory_bytes = 0
        self.phase_seconds = None

    def keeps_frames(self):
        """Whether `keep_frames` can hold values on this backend's device."""
        return hasattr(self._library, "elisa_gpu_keep")

    def keep_frames(self, values):
        """`values` in device memory that `run` reads as its frames or signals, uploaded once."""
        return DeviceFrames(self, values)

    def keeps(self, moment):
        """Whether the layers keep `moment`, one of the moments `_MOMENT_PARTS` names."""
        return any(counts[_MOMENT_PARTS[moment]] is not None for counts in self._counts)

    def _set_descent(self, momentum, nesterov, adam):
        """Give every layer `momentum`, Nesterov's flag and the Adam settings `adam` for the chunks that follow."""
        width = len(self._layout) // self._layer_count
        fields = (adam["stepping"], adam["first_step"], _float_bits(adam["second_decay"]), _float_bits(adam["epsilon"]))
        for position in range(self._layer_count):
            end = (position + 1) * width
            self._layout[end - _MOMENTUM_FIELD] = _float_bits(momentum)
            self._layout[end - _NESTEROV_FIELD] = nesterov
            for back, value in zip(_ADAM_FIELDS, fields):
                self._layout[end - back] = value

    def set_eta_scale(self, position, scale):
        """Give layer `position` a new learning-rate scale for the chunks that follow."""
        width = len(self._layout) // self._layer_count
        self._layout[(position + 1) * width - _ETA_SCALE_FIELD] = _float_bits(scale)

    def __del__(self):
        if self._handle:
            self._library.elisa_gpu_destroy(self._handle)

    def run(self, frames, signals, trajectory, record_layer, batch, steps, supervised, parameters, alignment,
            descent=(0.0, False, _QUIET_ADAM)):
        """Run one chunk per network. Returns one loss per network, or one float for a single network.

        `parameters` holds dt, tau_m, tau_r, eta, eta_backward and the factor
        weight decay leaves on the weights each step,
        `alignment` the Phaseless Alignment Learning settings, and
        `descent` the momentum that carries the velocities of layers that
        keep them, whether steps look ahead by Nesterov's rule, and the
        chunk's Adam settings. Frames and signals are both host buffers, or
        both `DeviceFrames`.
        """
        losses = (c_float * self._networks)()
        seconds = c_double()
        memory = c_ulonglong()
        phases = (c_double * 3)() if os.environ.get("ELISA_GPU_PROFILE") == "1" else None
        error = create_string_buffer(1024)
        workspace = len(frames) + len(signals) + len(trajectory)
        if supervised:
            workspace += self._networks * (self._signal_stride + steps + 1)
        if workspace > _UINT_MAX:
            raise ValueError("chunk exceeds the GPU backend's 32-bit indexing limit")
        with self._lock:
            self._check_state()
            self._set_descent(*descent)
            kept = isinstance(frames, DeviceFrames)
            if kept != isinstance(signals, DeviceFrames):
                raise TypeError("frames and signals must both be kept on the device, or neither")
            sources = (frames.address, signals.address) if kept else (_pointer(frames), _pointer(signals))
            shared = (*sources, batch, steps, record_layer, supervised,
                      *parameters, *(alignment[name] for name in ("deviation", "rate", "decay", "seed", "first_step")),
                      losses, _pointer(trajectory), byref(seconds), byref(memory), phases, error)
            if kept:
                status = self._library.elisa_gpu_run_networks_kept(
                    self._handle, self._layout, self._layer_count, self._networks, *shared)
            elif self._networks > 1:
                status = self._library.elisa_gpu_run_networks(
                    self._handle, self._layout, self._layer_count, self._networks, *shared)
            else:
                status = self._library.elisa_gpu_run(
                    self._handle, self._layout, self._layer_count, *shared)
            if not status:
                self._failed = True
                raise RuntimeError(error.value.decode(errors="replace"))
            self.seconds, self.memory_bytes = seconds.value, memory.value
            self.phase_seconds = tuple(phases) if phases is not None else None
        if not supervised:
            return None
        return tuple(losses) if self._networks > 1 else losses[0]

    def reset(self):
        """Start a new trajectory on every network, keeping the weights and biases."""
        error = create_string_buffer(1024)
        with self._lock:
            self._check_state()
            if not self._library.elisa_gpu_zero(self._handle, self._dynamic, len(self._dynamic) // 2, error):
                self._failed = True
                raise RuntimeError(error.value.decode(errors="replace"))

    def _check_state(self):
        if self._failed:
            raise RuntimeError("GPU training failed previously; restore a checkpoint to continue")

    def snapshot(self):
        state = array("f", [0.]) * self._count
        error = create_string_buffer(1024)
        with self._lock:
            self._check_state()
            if not self._library.elisa_gpu_read(self._handle, _pointer(state), self._count, error):
                raise RuntimeError(error.value.decode(errors="replace"))
        offset = 0
        for counts in self._counts:
            layer = []
            for count in counts:
                layer.append(None if count is None else state[offset:offset + count])
                offset += count or 0
            yield [layer[slot] for slot in _CHECKPOINT_PARTS]
