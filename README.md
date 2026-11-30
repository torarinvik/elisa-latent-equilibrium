# Elisa Latent Equilibrium

A dense, linear latent-equilibrium layer with a native Elisa CPU kernel and a Python API. Each step updates the membrane and error traces, propagates feedback through the current weights, then applies a batch-averaged parameter update. The kernel uses FP32 throughout.

## Build and test

From the repository root, use a Stage1 Elisa compiler with Python module support and a CPython installation with development headers. Build and run the tests with the interpreter that will import the extension.

```sh
make test PYTHON=python3.14
```

Set `ELISAC=/path/to/elisac-stage1` on the same command to select a compiler. Run `make -B test` with your chosen variables when switching Python installations.

The Elisa kernel lives in `src/dense.elisa` and the Python package in
`src/elisa_latent_equilibrium/`. To run Python from the checkout, set
`export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"` in your shell.

To check both the Python example and the generated native binding signature, run
`pyright examples/two_layer.py tests/test_native_interface.py` after building.
The native interface test also runs under `make test`.

## Run a layer

```python
from elisa_latent_equilibrium import DenseGLE

layer = DenseGLE(batch=1, inputs=2, outputs=1, weights=[2, -1])
rates = layer.rates_view
layer.advance([3, 1], [1], steps=1, dt=1, tau_m=1, tau_r=1, eta=0.25)
assert rates.tolist() == [[5.0]]
assert layer.feedback_view.tolist() == [[2.0, -1.0]]

layer.reset_state()
assert rates.tolist() == [[0.0]]
assert list(layer.weights) == [2.75, -0.75]
```

Weights use shape `(outputs, inputs)`. Inputs and incoming error signals use `(batch, inputs)` and `(batch, outputs)` respectively. Pass flat numeric iterables or two-dimensional native FP32 buffers. Flat byte sequences supply one numeric value per byte. For packed native FP32 bytes, pass an explicitly typed view such as `memoryview(data).cast("f")`. For a nonnumeric element in a nested sequence, the conversion error names the argument and its zero-based row. The constructor copies parameters. Each advance holds inputs and signals fixed for all requested steps. Set `eta=0` to update the traces and feedback with fixed parameters. The kernel skips gradient accumulation and leaves the weight and bias buffers byte-for-byte intact.

Both layer APIs accept a nonnegative integer for `steps` and finite FP32
values for `dt`, `tau_m`, `tau_r`, and `eta`. After FP32 conversion, `dt`
must be positive and both time constants must be at least `dt`. Invalid
step parameters raise an exception naming the argument before either layer advances.

The read-only `rates_view` and `feedback_view` expose the current matrices through Python’s buffer protocol. They reflect later calls to `advance` and `reset_state`. Use `.tolist()` for an independent snapshot.

## Two-layer experiment

Run `python -m examples.two_layer` after building the extension. The example passes
nested Python rows directly to `TwoLayerGLE`. It holds the external inputs and
output error signals fixed for four steps. Each step proceeds in this order.

1. The hidden layer reads the output layer’s feedback from the preceding step
   (zero at initialization). It computes its rates, errors, and feedback with
   its current weights, then updates its parameters.
2. The output layer reads the hidden rates just computed and the external
   error signals. It computes feedback using its own pre-update weights, then
   updates its parameters. This feedback becomes available on the next step.

The pair snapshots both external matrices once per advance, including strided or read-only FP32 NumPy matrices. Each advance crosses the Python boundary once. The Elisa kernel validates both layers, then alternates the two updates for the requested number of steps. Its live matrices
are available as `network.output.rates_view` and `network.hidden.feedback_view`.
Resetting the pair clears both layers’ dynamics and preserves learned parameters.

The independent double-precision reference checks six steps for batch sizes one
and two, with learning enabled and disabled, at absolute and relative tolerance
`2e-6`. Run `python -m benchmarks.two_layer` to time a small interactive batch and
a larger CPU batch. The estimate for kernel time subtracts the time for a zero-step paired binding call from a one-step call.

On Apple M5, batching 32 fixed-weight steps in Elisa reduced time per step
from 1.01 to 0.25 µs for a batch of two with layer widths 2 → 3 → 1.
For a batch of 32 with widths 64 → 96 → 16, the same change measured
153.19 and 151.65 µs per step, respectively.

Feedback now accumulates each output's contribution across a contiguous weight
row. On the larger workload above, this reduced time per step in a 32-step call
from about 152 to 57 µs with fixed weights, and from about 241 to 146 µs with
learning enabled (`eta=1e-5`). Accumulating gradients for 32 adjacent features
at a time then reduced the learning workload to about 83 µs per step. Each
feature still sums the batch in sample order. The benchmark runs both settings.

## License

The [Zero-Clause BSD license](LICENSE) permits reuse and redistribution without attribution.
