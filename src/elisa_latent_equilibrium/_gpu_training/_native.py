"""The backends' native libraries: loading one once per process with its kernels, and the views through which
host memory crosses into it. `_signatures` gives the entry points their C signatures."""
import atexit
from ctypes import CDLL, Structure, addressof, c_char_p, c_float, c_size_t, c_void_p, cast, create_string_buffer
from pathlib import Path
from threading import Lock

from ._signatures import _VIEW, _declare, _declare_blocks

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


# The block kernels CUDA and ROCm compile apart, which a trainer loads the first time it learns in blocks.
_BLOCK_KERNELS = {"cuda": "_cuda_block_kernels.ptx", "rocm": "_rocm_block_kernels.hsaco"}


def _block_kernels(device, library):
    """The compiled block kernels shipped beside a CUDA or ROCm backend library, or None where they were not built."""
    path = library.with_name(_BLOCK_KERNELS[device]) if device in _BLOCK_KERNELS else None
    return path.read_bytes() if path is not None and path.exists() else None


def _backend(device):
    """The loaded library for `device`, and its kernels compiled once where the backend can share them.

    The second value is None where each trainer compiles its own kernels.
    """
    with _BACKENDS_LOCK:
        if device in _BACKENDS:
            return _BACKENDS[device]
        extension = ".dylib" if device == "metal" else ".so"
        # The backend libraries lie in the package beside this subpackage.
        library = Path(__file__).parent.with_name("_" + device + extension)
        try:
            native = CDLL(str(library))
        except OSError as error:
            raise RuntimeError(f"unable to load the {device} backend; run make {device}: {error}") from error
        _declare(native)
        if hasattr(native, "elisa_gpu_run_blocks"):
            _declare_blocks(native)
        compiled = None
        if hasattr(native, "elisa_gpu_compile"):
            native.elisa_gpu_compile.argtypes = [c_char_p, *_VIEW]
            native.elisa_gpu_compile.restype = c_void_p
            # The compiled kernels, the initial model state as a view, and the message.
            native.elisa_gpu_create_compiled.argtypes = [c_void_p, *_VIEW, *_VIEW]
            native.elisa_gpu_create_compiled.restype = c_void_p
            native.elisa_gpu_release_compiled.argtypes = [c_void_p]
            native.elisa_gpu_release_compiled.restype = None
            error = create_string_buffer(1024)
            compiled = native.elisa_gpu_compile(_kernel_source(device, library), error, len(error))
            if not compiled:
                raise RuntimeError(f"{device}: {error.value.decode(errors='replace')}")
            blocks = library.with_name("_metal_sources") / "block_kernels.metal"
            if hasattr(native, "elisa_gpu_compile_blocks") and blocks.exists():
                if not native.elisa_gpu_compile_blocks(compiled, blocks.read_bytes(), error, len(error)):
                    raise RuntimeError(f"{device}: {error.value.decode(errors='replace')}")
            # Trainers hold their own references, so the shared kernels can go first at exit.
            atexit.register(native.elisa_gpu_release_compiled, compiled)
        _BACKENDS[device] = (native, library, compiled)
        return _BACKENDS[device]


class _View(Structure):
    """Host memory a backend reads or fills, with how many values it holds, as an Elisa `view` lays them out in a
    record."""
    _fields_ = [("data", c_void_p), ("len", c_size_t)]


def _view(values):
    """A view of `values` for the backend, and the ctypes object that owns the memory it points at, which must
    stay alive until the call that reads the view returns. None or no values give an empty view."""
    if values is None or not len(values):
        return _View(None, 0), None
    owner = _pointer(values)
    return _View(_address(owner), len(values)), owner


def _address(owner):
    """The address of the memory a ctypes object from `_pointer` reads, or zero for none."""
    if owner is None:
        return 0
    return cast(owner, c_void_p).value if isinstance(owner, c_char_p) else addressof(owner)


def _pointer(values):
    """A ctypes object that reads `values` in place, or a copy where they are read-only; None for no values."""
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
