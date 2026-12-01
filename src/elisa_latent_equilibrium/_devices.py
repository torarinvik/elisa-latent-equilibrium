"""Which devices can train networks on this machine."""
from functools import cache


@cache
def available_devices():
    """The devices a network can train on here, "cpu" first, as a tuple.

    The CPU counts when its backend is built. A GPU counts when its backend
    is built, loads, and accepts a one-neuron network. The answer is kept
    after the first call.
    """
    from . import DenseGLE, MultilayerGLE, _cpu_backend
    devices = []
    try:
        _cpu_backend()
        devices.append("cpu")
    except RuntimeError:
        pass
    for device in ("metal", "cuda"):
        try:
            MultilayerGLE([DenseGLE(1, 1, 1, [0.0])], device=device)
        except (RuntimeError, OSError):
            continue
        devices.append(device)
    return tuple(devices)
