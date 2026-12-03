"""The native GPU backends: each library loaded once and its entry points given their C signatures, and the
kernels compiled once for each device whose trainers share them.

A device is a backend's name, for its default device, or the name and the
number of one of its devices, such as "cuda:1".
"""
import atexit
from ctypes import CDLL, byref, c_char_p, c_float, c_int, c_size_t, c_uint, c_void_p, create_string_buffer
from pathlib import Path
from threading import Lock

from .._devices import _device_kind, _device_number

# The C parameters of an exported function's view parameter: where its values start, and how many there are.
_VIEW = [c_void_p, c_size_t]
# Each backend's library, loaded once, by the backend's name.
_LIBRARIES = {}
# Each device's library, and its kernels compiled once where the backend shares them, for every trainer of the process.
_BACKENDS = {}
_BACKENDS_LOCK = Lock()


def _backend(device):
    """The loaded library of `device`'s backend, the path it was loaded from, and the kernels compiled once for
    `device`, or None where each trainer compiles its own."""
    with _BACKENDS_LOCK:
        if device not in _BACKENDS:
            kind, number = _device_kind(device), _device_number(device)
            native, library = _library(kind)
            if number is not None:
                _check_number(native, kind, number)
            _BACKENDS[device] = (native, library, _compiled(native, library, kind, number))
        return _BACKENDS[device]


def _library(kind):
    """The library of backend `kind`, loaded and declared once, and the path it lies at."""
    if kind not in _LIBRARIES:
        extension = ".dylib" if kind == "metal" else ".so"
        # The backend libraries lie in the package beside this subpackage.
        library = Path(__file__).parent.with_name("_" + kind + extension)
        try:
            native = CDLL(str(library))
        except OSError as error:
            raise RuntimeError(f"unable to load the {kind} backend; run make {kind}: {error}") from error
        _declare(native)
        if hasattr(native, "elisa_gpu_run_blocks"):
            _declare_blocks(native)
        _LIBRARIES[kind] = (native, library)
    return _LIBRARIES[kind]


def _compiled(native, library, kind, number):
    """The kernels compiled once for device `number` of backend `kind`, its default where `number` is None, for its
    trainers to share; None where the backend compiles them for each trainer."""
    if not hasattr(native, "elisa_gpu_compile"):
        return None
    error = create_string_buffer(1024)
    source = _kernel_source(kind, library)
    compiled = (native.elisa_gpu_compile(source, error, len(error)) if number is None
                else native.elisa_gpu_compile_on(number, source, error, len(error)))
    if not compiled:
        raise RuntimeError(f"{kind}: {error.value.decode(errors='replace')}")
    blocks = library.with_name("_metal_sources") / "block_kernels.metal"
    if hasattr(native, "elisa_gpu_compile_blocks") and blocks.exists():
        if not native.elisa_gpu_compile_blocks(compiled, blocks.read_bytes(), error, len(error)):
            raise RuntimeError(f"{kind}: {error.value.decode(errors='replace')}")
    # Trainers hold their own references, so the shared kernels can go first at exit.
    atexit.register(native.elisa_gpu_release_compiled, compiled)
    return compiled


def _check_number(native, kind, number):
    """Refuse device `number` where backend `kind` has no device of that number."""
    if not hasattr(native, "elisa_gpu_device_count"):
        raise RuntimeError(f"this {kind} backend was built before devices could be chosen by number; run make {kind}")
    count = _device_count(native)
    if number >= count:
        named = f"one device, numbered 0" if count == 1 else f"{count} devices" + (f", numbered 0 to {count - 1}"
                                                                                 if count else "")
        raise RuntimeError(f"{kind}:{number} names a device this machine does not have: the {kind} backend sees "
                           f"{named}")


def _device_count(native):
    """How many devices a loaded backend sees."""
    count, error = c_uint(), create_string_buffer(1024)
    if not native.elisa_gpu_device_count(byref(count), error, len(error)):
        raise RuntimeError(error.value.decode(errors="replace"))
    return count.value


def device_count(kind):
    """How many devices backend `kind` sees on this machine: none where it is not built or cannot load."""
    try:
        native, _ = _library(kind)
        return _device_count(native) if hasattr(native, "elisa_gpu_device_count") else 1
    except (RuntimeError, OSError):
        return 0


def _kernel_source(kind, library):
    """The kernels shipped beside the backend library: source Metal compiles, PTX the CUDA driver
    compiles, or a code object HIP loads as it is."""
    if kind == "metal":
        folder = library.with_name("_metal_sources")
        return b"\n".join((folder / name).read_bytes() for name in ("layout.h", "training.h", "kernels.h"))
    if kind == "rocm":
        return library.with_name("_rocm_kernels.hsaco").read_bytes()
    return library.with_name("_cuda_kernels.ptx").read_bytes()


# The block kernels CUDA and ROCm compile apart, which a trainer loads the first time it learns in blocks.
_BLOCK_KERNELS = {"cuda": "_cuda_block_kernels.ptx", "rocm": "_rocm_block_kernels.hsaco"}


def _block_kernels(kind, library):
    """The compiled block kernels shipped beside a CUDA or ROCm backend library, or None where they were not built."""
    path = library.with_name(_BLOCK_KERNELS[kind]) if kind in _BLOCK_KERNELS else None
    return path.read_bytes() if path is not None and path.exists() else None


def _declare(native):
    """Give the entry points every backend exports their C signatures. Host memory crosses as a view, a pointer and
    a length, so the backend checks every copy against the length the view carries; the room for a failure's
    message, every entry point's last parameter, is a view too."""
    native.elisa_gpu_create.argtypes = [c_char_p, *_VIEW, *_VIEW]
    native.elisa_gpu_create.restype = c_void_p
    native.elisa_gpu_destroy.argtypes = [c_void_p]
    native.elisa_gpu_destroy.restype = None
    native.elisa_gpu_read.argtypes = [c_void_p, *_VIEW, *_VIEW]
    native.elisa_gpu_zero.argtypes = [c_void_p, *_VIEW, *_VIEW]
    native.elisa_gpu_run.argtypes = [
        c_void_p, c_void_p, c_uint, c_void_p, c_void_p, c_uint, c_uint,
        c_uint, c_uint, c_float, c_float, c_float, c_float, c_float, c_float,
        c_float, c_float, c_float, c_uint, c_uint, c_void_p,
        c_void_p, c_void_p, c_void_p, c_void_p, *_VIEW,
    ]
    # Layer count is followed by the network count. The rest matches elisa_gpu_run.
    native.elisa_gpu_run_networks.argtypes = [
        c_void_p, c_void_p, c_uint, c_uint, *native.elisa_gpu_run.argtypes[3:]]
    if hasattr(native, "elisa_gpu_keep"):
        native.elisa_gpu_keep.argtypes = [*_VIEW, c_void_p, *_VIEW]
        native.elisa_gpu_keep.restype = c_int
        native.elisa_gpu_release_kept.argtypes = [c_void_p]
        native.elisa_gpu_release_kept.restype = None
        native.elisa_gpu_run_networks_kept.argtypes = native.elisa_gpu_run_networks.argtypes
    if hasattr(native, "elisa_gpu_compile"):
        native.elisa_gpu_compile.argtypes = [c_char_p, *_VIEW]
        native.elisa_gpu_compile.restype = c_void_p
        # The compiled kernels, the initial model state as a view, and the message.
        native.elisa_gpu_create_compiled.argtypes = [c_void_p, *_VIEW, *_VIEW]
        native.elisa_gpu_create_compiled.restype = c_void_p
        native.elisa_gpu_release_compiled.argtypes = [c_void_p]
        native.elisa_gpu_release_compiled.restype = None
    _declare_choices(native)


def _declare_choices(native):
    """Give the entry points that open a numbered device, count the devices and report the block buffer their C
    signatures, where the backend was built with them."""
    # The device's number, then what the entry point without a number takes.
    numbered = {"elisa_gpu_create_on": ([c_uint, c_char_p, *_VIEW, *_VIEW], c_void_p),
                "elisa_gpu_compile_on": ([c_uint, c_char_p, *_VIEW], c_void_p),
                "elisa_gpu_keep_on": ([c_uint, *_VIEW, c_void_p, *_VIEW], c_int),
                # Where the count goes, then the message.
                "elisa_gpu_device_count": ([c_void_p, *_VIEW], c_int),
                # The trainer, room for the address, the count and the stream or queue, then the message.
                "elisa_gpu_block_memory": ([c_void_p, *_VIEW, *_VIEW], c_int)}
    for name, (arguments, result) in numbered.items():
        if hasattr(native, name):
            getattr(native, name).argtypes, getattr(native, name).restype = arguments, result


def _declare_blocks(native):
    """Give the entry points of block learning their C signatures. Metal compiles its block kernels; CUDA and ROCm
    load theirs."""
    if hasattr(native, "elisa_gpu_compile_blocks"):
        native.elisa_gpu_compile_blocks.argtypes = [c_void_p, c_char_p, *_VIEW]
    if hasattr(native, "elisa_gpu_load_blocks"):
        native.elisa_gpu_load_blocks.argtypes = [c_void_p, c_char_p, *_VIEW]
    # Each copy takes the trainer, a view of the host's values, the first device value and the message.
    for name in ("elisa_gpu_write", "elisa_gpu_read_blocks", "elisa_gpu_write_blocks"):
        getattr(native, name).argtypes = [c_void_p, *_VIEW, c_uint, *_VIEW]
    if hasattr(native, "elisa_gpu_newton"):
        # The move, then the layer count and the network count, then the move's number.
        native.elisa_gpu_newton.argtypes = [c_void_p, c_uint, c_uint, c_uint, c_float, *_VIEW]
        for name in ("elisa_gpu_read_curvature", "elisa_gpu_write_curvature"):
            getattr(native, name).argtypes = [c_void_p, *_VIEW, c_uint, *_VIEW]
        # The layer count and the network count, then the network, its damping and its factors' correction.
        native.elisa_gpu_invert_curvature.argtypes = [c_void_p, c_uint, c_uint, c_uint, c_float, c_float, *_VIEW]
    if hasattr(native, "elisa_gpu_train_sequences"):
        # The layer and network counts, the batch and the steps of every sequence together, then the call's time,
        # plan, inputs and Gauss-Newton schedule, the losses, the outcome and the message.
        native.elisa_gpu_train_sequences.argtypes = [c_void_p, c_void_p, c_uint, c_uint, c_uint, c_uint, *[c_void_p] * 5,
                                                     *_VIEW]
    # Layer count is followed by the network count.
    native.elisa_gpu_run_blocks.argtypes = [
        c_void_p, c_void_p, c_uint, c_uint, c_void_p, c_void_p, c_uint, c_uint,
        c_float, c_float, c_float, c_float, c_float, c_void_p, c_void_p, c_void_p, *_VIEW]
