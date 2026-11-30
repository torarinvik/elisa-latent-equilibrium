from array import array
from collections.abc import Iterable, Sequence
import sys
from typing import Literal, SupportsIndex, TypedDict, overload

if sys.version_info >= (3, 12):
    from collections.abc import Buffer
else:
    from typing_extensions import Buffer

_Matrix = Iterable[float] | Sequence[Sequence[float]] | Buffer

class DenseGLE:
    batch: int
    inputs: int
    outputs: int
    weights: array[float]
    bias: array[float]
    soma: array[float]
    error_state: array[float]
    rates: array[float]
    errors: array[float]
    feedback: array[float]

    def __init__(self, batch: SupportsIndex, inputs: SupportsIndex, outputs: SupportsIndex,
                 weights: _Matrix, *, bias: Iterable[float] | None = None) -> None: ...
    @property
    def rates_view(self) -> memoryview: ...
    @property
    def feedback_view(self) -> memoryview: ...
    def reset_state(self) -> None: ...
    def advance(self, inputs: _Matrix, signals: _Matrix, *, steps: SupportsIndex = 1,
                dt: float, tau_m: float, tau_r: float, eta: float) -> None: ...

class TwoLayerGLE:
    hidden: DenseGLE
    output: DenseGLE

    def __init__(self, batch: SupportsIndex, inputs: SupportsIndex, hidden: SupportsIndex,
                 outputs: SupportsIndex, hidden_weights: _Matrix, output_weights: _Matrix) -> None: ...
    def reset_state(self) -> None: ...
    def advance(self, inputs: _Matrix, signals: _Matrix, *, steps: SupportsIndex = 1,
                dt: float, tau_m: float, tau_r: float, eta: float) -> None: ...

def _matrix(values: _Matrix, rows: int, columns: int, name: str, *,
            state: Sequence[array[float]] = (), borrow: bool = False) -> array[float] | memoryview: ...


class _LayerState(TypedDict):
    batch: int
    inputs: int
    outputs: int
    weights: list[float]
    bias: list[float]
    soma: list[float]
    error_state: list[float]
    rates: list[float]
    errors: list[float]
    feedback: list[float]

class _Checkpoint(TypedDict):
    version: int
    layers: list[_LayerState]

class _DeviceMetrics(TypedDict):
    seconds: float
    allocated_bytes: int
    phase_seconds: tuple[float, float, float] | None

_Device = Literal["cpu", "metal", "cuda"]

class MultilayerGLE:
    def __init__(self, layers: Iterable[DenseGLE], *, device: _Device = "cpu") -> None: ...
    @property
    def device(self) -> _Device: ...
    @property
    def device_metrics(self) -> _DeviceMetrics | None: ...
    @property
    def layers(self) -> tuple[DenseGLE, ...]: ...
    @overload
    def run(self, inputs: Iterable[_Matrix], signals: Iterable[_Matrix], *,
            dt: float, tau_m: float, tau_r: float, eta: float,
            record_layer: None = None, threads: SupportsIndex | None = None) -> None: ...
    @overload
    def run(self, inputs: Iterable[_Matrix], signals: Iterable[_Matrix], *,
            dt: float, tau_m: float, tau_r: float, eta: float,
            record_layer: SupportsIndex, threads: SupportsIndex | None = None) -> memoryview: ...
    @overload
    def train(self, inputs: Iterable[_Matrix] | Buffer, targets: Iterable[_Matrix] | Buffer, *,
              dt: float, tau_m: float, tau_r: float, eta: float,
              record_layer: None = None, vectorized: bool = False,
              threads: SupportsIndex | None = None) -> float: ...
    @overload
    def train(self, inputs: Iterable[_Matrix] | Buffer, targets: Iterable[_Matrix] | Buffer, *,
              dt: float, tau_m: float, tau_r: float, eta: float,
              record_layer: SupportsIndex, vectorized: bool = False,
              threads: SupportsIndex | None = None) -> tuple[float, memoryview]: ...
    def state_dict(self) -> _Checkpoint: ...
    @classmethod
    def from_state_dict(cls, checkpoint: _Checkpoint, *, device: _Device = "cpu") -> MultilayerGLE: ...

class _PopulationMetrics(TypedDict):
    seconds: float
    allocated_bytes: int

class GLEPopulation:
    def __init__(self, networks: Iterable[MultilayerGLE], *, device: _Device = "cpu") -> None: ...
    def __len__(self) -> int: ...
    @property
    def device(self) -> _Device: ...
    @property
    def device_metrics(self) -> _PopulationMetrics | None: ...
    def train(self, inputs: Iterable[Iterable[_Matrix] | Buffer] | Buffer,
              targets: Iterable[Iterable[_Matrix] | Buffer] | Buffer, *,
              dt: float, tau_m: float, tau_r: float, eta: float,
              threads: SupportsIndex | None = None) -> tuple[float, ...]: ...
    def state_dicts(self) -> list[_Checkpoint]: ...
    @classmethod
    def from_state_dicts(cls, checkpoints: Iterable[_Checkpoint], *,
                         device: _Device = "cpu") -> GLEPopulation: ...
