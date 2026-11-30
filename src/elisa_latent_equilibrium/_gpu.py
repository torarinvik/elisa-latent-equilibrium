"""Native GPU command submission and packed model state."""
from array import array
from ctypes import (CDLL, byref, c_char_p, c_double, c_float, c_uint, c_ulonglong,
                    c_void_p, create_string_buffer)
import os
from pathlib import Path
import sys
from threading import Lock


_UINT_MAX = 2**32 - 1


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


class GPUTraining:
    """Model state on a GPU. `states` holds every layer of every network, network by network."""

    def __init__(self, device, layers, states, networks=1):
        self._handle = None
        self._failed = False
        self._lock = Lock()
        if device == "metal" and sys.platform != "darwin":
            raise RuntimeError("Metal requires macOS and a Metal-capable GPU")
        if device == "cuda" and not sys.platform.startswith("linux"):
            raise RuntimeError("CUDA requires Linux with a compatible NVIDIA GPU and CUDA toolkit")
        extension = ".dylib" if device == "metal" else ".so"
        library = Path(__file__).with_name("_" + device + extension)
        try:
            self._library = CDLL(str(library))
        except OSError as error:
            raise RuntimeError(f"unable to load the {device} backend; run make {device}: {error}") from error
        native = self._library
        native.elisa_gpu_create.argtypes = [c_char_p, c_void_p, c_uint, c_void_p]
        native.elisa_gpu_create.restype = c_void_p
        native.elisa_gpu_destroy.argtypes = [c_void_p]
        native.elisa_gpu_destroy.restype = None
        native.elisa_gpu_read.argtypes = [c_void_p, c_void_p, c_uint, c_void_p]
        native.elisa_gpu_run.argtypes = [
            c_void_p, c_void_p, c_uint, c_void_p, c_void_p, c_uint, c_uint,
            c_uint, c_uint, c_float, c_float, c_float, c_float, c_void_p,
            c_void_p, c_void_p, c_void_p, c_void_p, c_void_p,
        ]
        if networks > 1:
            # Layer count is followed by the network count. The rest matches elisa_gpu_run.
            native.elisa_gpu_run_networks.argtypes = [
                c_void_p, c_void_p, c_uint, c_uint, *native.elisa_gpu_run.argtypes[3:]]

        initial = array("f")
        offsets = []
        self._counts = tuple(tuple(map(len, state)) for state in states)
        self._networks = networks
        # Kernels find later networks from the first one's offsets.
        for position, state in enumerate(states):
            if position < len(layers):
                offsets.extend((layers[position].inputs, layers[position].outputs))
            for part in state:
                if position < len(layers):
                    offsets.append(len(initial))
                initial.extend(part)
        self._count = len(initial)
        if self._count > _UINT_MAX:
            raise ValueError("model state exceeds the GPU backend's 32-bit indexing limit")
        self._layout = (c_uint * len(offsets))(*offsets)
        self._layer_count = len(layers)
        self._signal_stride = layers[-1].batch * layers[-1].outputs
        # Each backend compiles its kernels on the device from text shipped beside it.
        if device == "metal":
            folder = library.with_name("_metal_sources")
            source = (folder / "layout.h").read_bytes() + b"\n" + (folder / "training.h").read_bytes()
        else:
            source = library.with_name("_cuda_kernels.ptx").read_bytes()
        error = create_string_buffer(1024)
        self._handle = native.elisa_gpu_create(source, _pointer(initial), self._count, error)
        if not self._handle:
            raise RuntimeError(f"{device}: {error.value.decode(errors='replace')}")
        self.seconds = 0.
        self.memory_bytes = 0
        self.phase_seconds = None

    def __del__(self):
        if self._handle:
            self._library.elisa_gpu_destroy(self._handle)

    def run(self, frames, signals, trajectory, record_layer, batch, steps, supervised, parameters):
        """Run one chunk per network. Returns one loss per network, or one float for a single network."""
        losses = (c_float * self._networks)()
        seconds = c_double()
        memory = c_ulonglong()
        phases = (c_double * 3)() if os.environ.get("ELISA_GPU_PROFILE") == "1" else None
        error = create_string_buffer(1024)
        workspace = len(frames) + len(signals) + len(trajectory)
        if supervised:
            workspace += self._networks * self._signal_stride + steps + 1
        if workspace > _UINT_MAX:
            raise ValueError("chunk exceeds the GPU backend's 32-bit indexing limit")
        with self._lock:
            self._check_state()
            shared = (_pointer(frames), _pointer(signals), batch, steps, record_layer, supervised,
                      *parameters, losses, _pointer(trajectory), byref(seconds), byref(memory),
                      phases, error)
            if self._networks > 1:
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
                layer.append(state[offset:offset + count])
                offset += count
            yield layer
