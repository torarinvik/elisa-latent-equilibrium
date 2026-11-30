from array import array
from collections.abc import Iterable, Sequence
import sys
from typing import SupportsIndex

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
