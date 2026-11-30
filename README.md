# Elisa Latent Equilibrium

A dense, linear latent-equilibrium training library with native Elisa CPU kernels and a Python API. Each step updates the membrane and error traces, propagates feedback through the current weights, then applies a batch-averaged parameter update. The kernel uses FP32 throughout.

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

## Multilayer training

After building, run `python -m examples.multilayer` with `PYTHONPATH` set as above.
The example trains widths 2 → 3 → 1 → 2 on a changing sequence, saves a JSON
checkpoint to a temporary file, resumes training, and records the first layer's
rates. To change the experiment, call
`examples.multilayer.main(widths=(4, 6, 3, 2), steps=32)`.

Construct `MultilayerGLE` from an ordered sequence of `DenseGLE` layers with
the same batch size and matching adjacent widths. Call `run(inputs, signals,
dt=..., tau_m=..., tau_r=..., eta=...)` for each chunk. The model takes one
learning step per frame. At each step Elisa processes layers in input-to-output
order, using the preceding layer's new rates and the next layer's feedback from
the previous step. The last layer receives the external error signal.

Pass input and signal sequences as iterables of batch matrices or as native FP32
buffers with shape `(steps, batch, width)`. Use the first layer's input width
for inputs and the last layer's output width for signals. Contiguous buffers
are copied in bulk and strided buffers are packed in logical order. NumPy
users can pass `np.asarray(values, dtype=np.float32)`. Both sequences must
contain the same number of frames. Elisa runs all layers and steps in one
native call for a nonempty chunk.

Pass `record_layer=0` for a read-only FP32 snapshot of that layer's rates
with shape `(steps, batch, layer.outputs)`. Use `record_layer=-1` to select
the output layer. Convert with `.tolist()` or `np.asarray(trajectory)`.
An empty recorded chunk returns an empty FP32 view. Omit `record_layer` to
skip trajectory allocation and capture. The individual layers' `rates_view`
and `feedback_view` remain live across calls.

`state_dict()` copies all parameters and dynamic state, including the
feedback required by the next step. Save it as JSON for finite training
state and pass the loaded dictionary to `MultilayerGLE.from_state_dict()`.
Resume with the remaining frames and the same integration parameters.
The three-layer reference test checks learned parameters and trajectories at
absolute and relative tolerance `2e-6`. It also checks exact FP32 agreement
between uninterrupted, chunked, and checkpoint-resumed runs of the same sequence.

Run `python -m benchmarks.multilayer` to benchmark learning with changing
inputs and signals. It reports median chunk latency, timing range, throughput,
and peak traced Python allocations with and without trajectory capture.
The profiling output includes the native call and Python input conversion.

### Select a training device

`MultilayerGLE(layers, device="cpu")` uses the Elisa CPU backend.
On Apple Silicon, run `make metal` and select `device="metal"`. On Linux
with the NVIDIA CUDA toolkit, run `make cuda` and select `device="cuda"`.
Set `NVCC` to the compiler path if it is outside `PATH`. The build defaults
to the installed GPU architecture. Set `CUDA_ARCH` to a specific target,
such as `sm_80` for an A100, when building for another machine.

Both GPU backends run the staggered update on the device and reuse device
state and workspace across calls. Loss-only calls read back one FP32
scalar. Recording a layer also reads back that trajectory. The GPU
`layers` property returns detached snapshots. CPU layers remain live.
`device` identifies the selected backend, and `device_metrics` reports GPU
execution seconds and allocated GPU buffer bytes for the last chunk.

Build the CPU extension with `make` for CPU runs. Add `src` to
`PYTHONPATH` as described above. To run on a GPU, build its backend and pass the matching
flag to `python -m examples.regression --device metal` or
`python -m examples.regression --device cuda`. Run the GPU correctness suite
with `ELISA_TEST_DEVICE=metal make test` or `ELISA_TEST_DEVICE=cuda make test`.
The tests cover the independent reference, same-device resume, and moving
state to and from CPU at absolute and relative tolerances of `2e-6`.
To move a checkpoint, pass its state to
`MultilayerGLE.from_state_dict(state, device="cuda")` or choose another backend.

Run `python -m benchmarks.devices cpu metal` or
`python -m benchmarks.devices cpu cuda` for synchronized same-host
comparisons. First-call time includes model construction. Sustained
timings include host transfers, and GPU-only timings use Metal command
buffer timestamps or CUDA events. Pass `--phases` to time the first
step's forward, feedback, and parameter update kernels after the throughput
measurements. Metal uses isolated command buffers for this probe and CUDA
uses per-kernel events. Pass `--sweep` to measure the crossover at different
batch sizes for widths 256 → 384 → 64.

On Apple M5, Metal first overtook the CPU at batch 8 in that sweep.
With widths 512 → 768 → 128 and batch 128, CPU took 128.21 ms per chunk
and Metal took 27.41 ms, about 12,000 and 56,000 samples/s, respectively.
The probe uses 12 steps per chunk.

On the Vast Intel Xeon Cascade Lake host with an NVIDIA A100 PCIe 40 GB,
the cross-compiled Elisa CPU extension took 71.47 ms for batch 32 at
widths 256 → 384 → 64. CUDA took 9.51 ms and held 2,074 KiB of device
buffers. CUDA won from batch 1 at these widths in the measured sweep.
The small batch-2 model still favored CPU at 0.07 ms versus 4.30 ms.
A checkpoint moved from Metal to CUDA and back to Metal differed from
the CPU reference by at most `2.98e-8` across the final state buffers.

### Supervised regression

Run `python -m examples.regression` after building. It trains a two-layer
linear model on seeded synthetic data, writes and reloads a JSON checkpoint,
then evaluates on held-out data alongside a frozen-weight control.

Pass targets to `network.train(inputs, targets, dt=..., tau_m=..., tau_r=...,
eta=...)`. Targets have the same shape as the model's output rates. The
nonempty chunk returns mean squared error across steps, batch samples, and
output coordinates. It needs no trajectory buffer. Use `record_layer` to
return `(mean_loss, trajectory)`. Set `eta=0` for evaluation with frozen
weights. Evaluation still advances dynamic state, so use a copy made with
`from_state_dict` to preserve the live training state when needed.

At each step, the hidden layers consume the downstream feedback from the
previous step. The output layer computes its current prospective rate
from its membrane trace and the current hidden rates, then uses
`target - rate` to drive its error trace. It propagates feedback using
the pre-update weights and then applies the parameter update. The reported
loss squares the FP32 residuals in FP64 and averages over all elements.
To combine losses across chunks, weight each loss by its element count.
The reference tests use absolute and relative tolerances of `2e-6` and
check exact checkpoint-resume agreement for the tested FP32 state.

For large finite workloads, pass `vectorized=True` to let Elisa reassociate
the FP32 forward dot products on layers with at least 64 inputs. Use this
mode when the dot product operands, products, and sums remain finite.
Keep the same setting when resuming a run. The regression tests check the
vectorized predictions, loss, and state against ordered arithmetic at
absolute and relative tolerances of `2e-6`.

Repeated epochs can reuse immutable contiguous FP32 chunks without
repacking them. To prepare one from a contiguous FP32 NumPy array or
buffer, use `memoryview(bytes(chunk)).cast("f", shape=chunk.shape)`. This
takes one snapshot, which later training calls borrow. Mutable input
and target buffers are snapshotted per call so they can alias model state
without affecting later frames.

### Regression throughput

Run `python -m benchmarks.multilayer` to compare ordered and vectorized
supervised training with seeded changing inputs and targets. The figures
below are medians of 11 batch-32 runs on Apple M5 with CPython 3.9.6 and
Stage1 `-O2`. The starting revision `978fc7e` used supplied error signals.
The two supervised columns compare identical training data and objectives.

| Widths and steps | Starting revision | Ordered regression | Vectorized regression | Vectorized samples/sec |
| --- | ---: | ---: | ---: | ---: |
| 64 → 96 → 16, 128 steps | 9.84 ms | 9.95 ms | 6.62 ms | 619,000 |
| 128 → 192 → 32, 64 steps | 19.90 ms | 20.06 ms | 9.87 ms | 208,000 |
| 256 → 384 → 64, 32 steps | 48.62 ms | 48.98 ms | 19.62 ms | 52,200 |

The largest vectorized chunk ranged from 19.49 to 19.78 ms and ran 2.50×
as fast as the ordered supervised path. Reusing immutable packed chunks
lowered peak traced Python allocation for that workload from 1,366 to
6.9 KiB and frame conversion from 43 to 3 µs in a profiled call. Those
figures exclude model and source data allocated before the call. Recording
the output trajectory adds 256 KiB. The small batch-2 supplied-signal
workload measured 52 µs at the starting revision and 53 µs with this change.

Isolated Elisa phase measurements on the largest model, summed across
its two layers, gave the following median times per batch step. The
forward phase includes trace integration. Each probe repeats one phase
128 times on preallocated buffers and excludes input packing.

| Projection mode | Forward and traces | Feedback projection | Parameter update |
| --- | ---: | ---: | ---: |
| Ordered | 1,101 µs | 208 µs | 215 µs |
| Vectorized | 174 µs | 210 µs | 216 µs |

Feedback and the parameter update now dominate the largest workload.
Two explicitly unrolled, four-accumulator dot products took about
1,014 µs per step for forward projection on that workload, including a
version with unchecked loads under range contracts.

### Training benchmark results

Measured on Apple M5 with CPython 3.9.6 and the Stage1 compiler using the
Makefile's `-O2`. The benchmark uses deterministic, changing FP32 inputs and
signals with `eta=1e-4`. Each reported chunk latency is a median of 11 runs.
Peak memory is measured with `tracemalloc` during the call and excludes
the preallocated model and input data.

| Workload | Chunk latency before → after | Samples per second before → after | Peak traced Python memory before → after |
| --- | ---: | ---: | ---: |
| Batch 2, widths 2 → 3 → 1, 128 steps | 0.198 → 0.047 ms | 1.29 → 5.50 million | 20.8 → 9.0 KiB |
| Same, recording output rates | 0.233 → 0.047 ms | 1.10 → 5.48 million | 73.4 → 10.0 KiB |
| Batch 32, widths 64 → 96 → 16, 128 steps | 10.589 → 9.838 ms | 387,000 → 416,000 | 1,297.8 → 1,291.6 KiB |
| Same, recording output rates | 10.684 → 9.883 ms | 383,000 → 414,000 | 1,605.4 → 1,547.6 KiB |

The baseline is commit `061cb95`, which made a native call for each layer
at every step. One Elisa call per chunk now handles update order and optional
rate capture. You can reproduce the two workloads by running
`python -m benchmarks.multilayer` in each revision.

For batch 32 with widths 128 → 192 → 32 and 64 steps, increasing the
gradient block width from 32 to 128 features on layers with at least 64 input
features reduced chunk time from about 22.9 to 19.8 ms. Each gradient still
sums the batch in sample order. The larger profiler run spent 19.76 ms in
the native call and 0.05 ms converting frames, so dense numerical work
dominates that workload. In the small workload, frame conversion accounts
for more time than the native call in the instrumented run.

## License

The [Zero-Clause BSD license](LICENSE) permits reuse and redistribution without attribution.
