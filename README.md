# Elisa Latent Equilibrium

Train dense latent-equilibrium networks from Python on a CPU, an
Apple Silicon GPU with Metal, an NVIDIA GPU with CUDA, or an AMD GPU with
ROCm. Train against
targets or supply your own error signals. You can record layer rates and
resume training from a checkpoint on any supported device.

## Get started

Run these commands from the repository root. Set `PYTHONPATH` once in the
shell you use to run the examples.

```sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

| Device | Requirements | Build | Run the regression example |
| --- | --- | --- | --- |
| CPU | Elisa Stage1 with Python module support and CPython development headers | `make` | `python3 -m examples.regression --device cpu` |
| Metal | Apple Silicon Mac with Xcode Command Line Tools and an Elisa Stage1 that supports `-emit msl` and the `f16` type | `make metal` | `python3 -m examples.regression --device metal` |
| CUDA | Linux with an NVIDIA GPU, the CUDA toolkit's cuBLAS and cuSOLVER, a C compiler to link, and an Elisa Stage1 that supports `-emit ptx` and the `f16` type | `make cuda` | `python3 -m examples.regression --device cuda` |
| ROCm | Linux with an AMD GPU ROCm supports, ROCm's HIP, hipBLAS and rocSOLVER, a C compiler to link, and an Elisa Stage1 that supports `-emit hsaco` and the `f16` type | `make rocm` | `python3 -m examples.regression --device rocm` |

On Windows, run `make` in an MSYS2 CLANGARM64 or CLANG64 shell, as the
compiler's Windows guide describes; it builds the extension as `_cpu.pyd`,
the name Python loads there, and `PYTHON` should name a Windows CPython
such as `PYTHON=C:/Python313/python.exe`.

Set `ELISAC=/path/to/elisac-stage1` on the build command if the compiler
is outside your `PATH`, and `CUDA_LIBRARIES=/path/to/cuda/lib64` if cuBLAS and
cuSOLVER are not under `/usr/local/cuda/lib64`. Set `ROCM_PATH=/path/to/rocm` if ROCm
is not under `/opt/rocm`. Use the same interpreter
to build and import the CPU extension. For example, use
`make -B PYTHON=python3.14` when switching to Python 3.14.

The regression example trains a two-layer network, saves and reloads a
checkpoint, and reports held-out loss alongside a frozen-weight control.

`available_devices()` returns the devices that can train here, `"cpu"`
first. A GPU is listed when its backend is built and it accepts a small
network, so `available_devices()[-1]` picks a GPU when there is one.

A GPU backend's name alone picks its default device. On a machine with
several GPUs, add a colon and a number to pick one of them, such as
`device="cuda:1"`: CUDA and ROCm number their GPUs as their drivers do, and
Metal in the order macOS lists a Mac's GPUs. `device_count("cuda")` says
how many devices a backend sees, and a number past the last is refused.

## Train a model

```python
from elisa_latent_equilibrium import DenseGLE, MultilayerGLE

network = MultilayerGLE([
    DenseGLE(batch=1, inputs=2, outputs=2, weights=[[1, 0], [0, 1]]),
    DenseGLE(batch=1, inputs=2, outputs=1, weights=[[0.1, -0.1]]),
], device="cpu")

inputs = [[[1.0, 2.0]], [[-1.0, 1.0]]]
targets = [[[0.5]], [[-0.5]]]
settings = dict(dt=1.0, tau_m=1.0, tau_r=1.0, eta=0.05)

loss, rates = network.train(inputs, targets, record_layer=-1, **settings)
print(loss, rates.tolist())
```

Layers share a batch size. Each layer's output width matches the next
layer's input width. Weights have shape `(outputs, inputs)`. A chunk has
shape `(steps, batch, width)`, with the first layer's input width for
inputs and the final layer's output width for targets. Pass nested lists
or native FP32 buffers such as NumPy arrays with `dtype=np.float32`.

`train()` returns mean squared error across the chunk. Pass `record_layer`
to also get a read-only snapshot of the selected layer's rates.
`record_layer=-1` selects the output layer. Set `eta=0` to evaluate with
frozen weights. Evaluation advances the network's traces, so evaluate a
restored copy when you need to preserve the training state.
`network.reset_state()` starts a new trajectory: it clears the traces and
keeps the weights and biases.

Use `run(inputs, signals, **settings)` when your experiment supplies
output error signals directly. `examples.multilayer` shows that workflow.

`weight_decay=` on `run()`, `train()` and `fit()` shrinks every forward
weight toward zero: each step scales it by `1 - eta * weight_decay`
before adding its gradient, which is L2 regularisation. Biases and
backward weights do not decay. The default, 0, leaves training as it was.

`momentum=` on the same calls, from 0 up to but not including 1, gives
every forward weight and bias a velocity. Each step multiplies the velocity
by `momentum` and adds the batch's gradient, and the parameter moves along
the velocity instead of the gradient alone, so steps that keep pointing the
same way build up speed:

```python
history = network.fit(inputs, targets, epochs=20, eta=0.01, momentum=0.9,
                      dt=0.1, tau_m=0.4, tau_r=0.4)
```

The velocities start at zero the first time a call sets a momentum, stay
with the network from call to call and through `fit()`'s passes, and are
kept by `state_dict()`, `save()`, `copy()` and `with_batch()`; each layer
holds them in `velocity`, its weights' first. Weight decay still scales the
weights directly, and backward and aligned weights learn without momentum.
A call without momentum leaves training as it was. `nesterov=True` with a
momentum looks one step ahead, as Nesterov's method does: the parameter
moves along the new velocity times `momentum` plus the gradient.

`optimizer="adam"` on the same calls moves every forward weight and bias
by Adam instead. Its velocity becomes the average of its batch-mean
gradients, decaying by `betas[0]`, and its `second_moment` the average of
their squares, decaying by `betas[1]`. Each step moves the parameter by
`eta` times the first average over the root of the second, both corrected
for starting at zero, with `epsilon` added to the root. `betas` default to
`(0.9, 0.999)` and `epsilon` to `1e-8`, so a first step moves every
parameter by about `eta`:

```python
history = network.fit(inputs, targets, epochs=20, eta=0.001, optimizer="adam",
                      dt=0.1, tau_m=0.4, tau_r=0.4)
```

Weight decay stays apart from the gradient, as in AdamW. The network counts
its Adam steps for the corrections, and checkpoints keep the count, as
`adam_steps`, with both moments. `momentum=` and `nesterov=` belong to the
default `optimizer="sgd"`.

`eta_scale=` on `DenseGLE` multiplies the learning rate and the weight
decay of that layer's forward weights and bias, and `0` freezes them.
`network.set_eta_scale(layer, scale)` changes a scale between chunks, for
example to train a new output layer on frozen hidden layers and then
unfreeze them. Checkpoints keep every scale other than 1. The networks of
a population on a GPU share one layout, so they must share their scales.

### Initialise, fit, predict and save

`DenseGLE.initialized()` draws a layer's starting weights from a seed, so
you do not have to write them out:

```python
network = MultilayerGLE([
    DenseGLE.initialized(batch=8, inputs=4, outputs=16, activation="tanh", seed=0),
    DenseGLE.initialized(batch=8, inputs=16, outputs=2, initialization="he", seed=1),
], device="cpu")
```

`initialization` is `"glorot"` (the default, for tanh and logistic
layers), `"he"` (for rectifiers) or `"uniform"` with a `scale`.
`backward_initialization=` draws backward weights the same way. Every
other keyword reaches the constructor.

`MultilayerGLE.from_widths(batch, widths)` builds a whole network in one
call. `widths` lists the inputs and then each layer's outputs, the hidden
layers use `activation="tanh"` and the last one
`output_activation="linear"`, and layer `position` draws its weights from
`seed + position`:

```python
network = MultilayerGLE.from_widths(32, (784, 128, 10), activation="relu",
                                    output_activation="softmax", initialization="he",
                                    device="metal")
```

`fit()` trains for several passes over a sequence and returns each pass's
mean loss:

```python
history = network.fit(inputs, targets, epochs=20, eta=0.05, chunk_steps=100,
                      schedule=lambda epoch: 0.05 * 0.9 ** epoch,
                      dt=0.1, tau_m=0.4, tau_r=0.4)
```

Each pass trains on chunks of `chunk_steps` frames and starts from rest
unless `reset_each_epoch=False`. `schedule` maps the pass number to that
pass's `eta`. `callback(epoch, loss)` runs after each pass and stops
training by returning `False`. A loss that stops being finite raises
`FloatingPointError`. `shuffle=True` trains every pass on the sequence in a
new order, `hold` frames at a time, so the frames `present` holds one batch
for stay together; the order of pass `epoch` comes from
`random.Random(seed + epoch)`, so a fit repeats. `verbose=True` prints each
pass's training loss and validation loss.

A large dataset held for many steps fills memory once every frame is
written out. With `repeat=n`, `fit`, `predict` and `evaluate` take one
frame per batch, from `present(samples, batch, 1)`, and hold each for `n`
steps, expanding one chunk at a time; the result is the same as passing
`present(samples, batch, n)`. `hold` then counts the frames given, and
`chunk_steps` the steps trained.

`step_decay(eta, factor, every)`, `exponential_decay(eta, factor)`,
`linear_decay(eta, epochs, floor=0.0)`, `cosine_decay(eta, epochs,
floor=0.0)`, `cosine_restarts(eta, period, floor=0.0, growth=1)`, which
starts each cycle again from `eta` and makes each one `growth` times longer,
and `warmup(schedule, epochs)` build common schedules. `reduce_on_plateau(eta, factor=0.5, patience=3)`
multiplies `eta` by `factor` once the loss has not improved for `patience`
passes; it hears the validation loss when `fit` has validation data, and
the training loss otherwise, so each fit takes a new one.

`validation=(inputs, targets)` evaluates the network from rest after each
pass. `patience=` stops training once the validation loss has not improved
for that many passes, and `restore_best=True` ends with the weights and
state of the pass whose validation loss was lowest. With `min_delta=`, a
pass counts as an improvement only when it beats the best pass so far by
more than that much:

```python
history = network.fit(inputs, targets, epochs=100, eta=0.05,
                      schedule=cosine_decay(0.05, 100),
                      validation=(held_out_inputs, held_out_targets),
                      patience=5, restore_best=True,
                      dt=0.1, tau_m=0.4, tau_r=0.4)
print(history.validation, history.best_epoch)
```

`score=` takes a function that rates the network after each pass, higher
being better, such as its accuracy on held-out data. With a score,
`patience`, `restore_best` and the best pass follow the score instead of
the validation loss:

```python
def held_out_accuracy(network):
    # held_out_inputs = present(held_out_samples, batch, 20)
    rates = network.predict(held_out_inputs, from_rest=True, dt=0.1, tau_m=0.4, tau_r=0.4)
    return accuracy(final_rates(rates, 20, len(held_out_labels)), held_out_labels)

history = network.fit(inputs, targets, epochs=100, eta=0.05, score=held_out_accuracy,
                      patience=5, restore_best=True, dt=0.1, tau_m=0.4, tau_r=0.4)
print(history.scores, history.best_epoch)
```

The returned list holds the training losses; its `validation`, `scores`,
`best_epoch` and `seconds` attributes hold the validation losses, the
scores, the best pass and how long each pass took.
`checkpoint=path` saves the network after each pass, or with validation
data or a score after each pass that sets a new best, so an interrupted fit
keeps its progress.
`load_state_dict(checkpoint)` puts a checkpoint's parameters and state into
a network of the same shape on its own device, and `summary()` returns a
table of the layers and their parameter counts. `with_batch(batch)` returns
a network with the same parameters for batches of another size, starting
from rest; each row runs on its own, so a network trained on batches of 32
can predict one sample at a time with identical rates.

`predict(inputs, **settings)` returns the output rates of a forward pass
with no error signals, with shape `(steps, batch, outputs)`.
`evaluate(inputs, targets, **settings)` returns the loss with learning off.
Both run on a copy, so the network keeps its weights and traces; pass
`from_rest=True` to start the copy from rest. `copy(device=...)` gives an
independent network, and `save(path)` and `MultilayerGLE.load(path)` keep
a checkpoint in a JSON file.

For classification, `one_hot(labels, classes)` builds target rows,
`predicted_labels(rates)` reads each row's class, and
`accuracy(rates, labels)`, `top_k_accuracy(rates, labels, k)` and
`cross_entropy(rates, labels)` score a `(batch, classes)` matrix of rates,
or the last step of what `predict()` returns. `confusion_matrix(rates, labels)` counts each label, by row,
against the class with the largest rate, by column, and
`class_scores(matrix)` reads each class's precision, recall, F1 score and
support from it. `balanced_accuracy(rates, labels)` averages each class's recall, so
a rare class counts as much as a common one, and `roc_auc(rates, labels)`
is the chance that a row of a class gets a higher rate in that class's
column than a row outside it: column 1 for two classes, and the mean over
the classes against the rest for more.

For real-valued targets, `mean_squared_error(predictions, targets)`,
`mean_absolute_error(predictions, targets)` and `r2_score(predictions,
targets)` compare every value. A `predict()` result meets a `(batch,
outputs)` target at its last step, and a target sequence of the same
shape frame by frame. `r2_score` averages each output's coefficient of
determination with equal weight.

A dataset of separate samples becomes frames with `present(samples,
batch, steps)`, which holds each batch of samples for `steps` steps; a
last, short batch is filled from the first samples again unless
`drop_last=True`. `final_rates(rates, steps, count)` reads each sample's
rates at the last step it was held, in the same order.
For data that changes over time, `sequence_batches(sequences, batch)`
turns equal-length sequences into one `(steps, batch, width)` buffer per
batch, each row carrying one sequence, and `mean_rates(rates)` averages each
row's rates over the steps for scoring.
`split(samples, labels, fraction, seed=0)` shuffles the samples and holds
out `fraction` of them, returning `(train_samples, train_labels,
held_samples, held_labels)`, and `folds(samples, labels, count, seed=0)`
returns `count` such splits that hold out every sample once, for
cross-validation. With `stratify=True` both hold out each class in
proportion, to within one sample, which keeps rare classes on both sides
of a split. `standardize(samples, reference)` shifts and
scales each feature by its mean and standard deviation over `reference`,
the samples themselves by default, and `unstandardize(samples,
reference)` undoes it, so a network trained on standardized targets can
report its predictions in the targets' own units. `rescale(samples,
reference, low=0.0, high=1.0)` maps each feature's range over
`reference` onto `low` to `high`. `two_moons(count, noise=0.1)` and
`spirals(count, classes=3)` return small `(samples, labels)` point sets
that no straight line separates, for trying a classifier:

```python
samples, labels = two_moons(1000)
train_samples, train_labels, test_samples, test_labels = split(samples, labels, 0.2)
train_samples, test_samples = standardize(train_samples), standardize(test_samples, train_samples)
inputs = present(train_samples, batch=32, steps=1)
targets = present(one_hot(train_labels, 2), batch=32, steps=1)
network.fit(inputs, targets, epochs=10, eta=0.05, shuffle=True, repeat=20,
            dt=0.1, tau_m=0.4, tau_r=0.4)
rates = network.predict(present(test_samples, 32, 1), repeat=20, dt=0.1, tau_m=0.4, tau_r=0.4)
print(accuracy(final_rates(rates, 20, len(test_samples)), test_labels))
```

`python3 -m examples.classification` runs this workflow on three
overlapping clusters and prints each class's scores.

Your own data can come from a CSV file of numbers with one label column.
`read_csv(path, label_column=-1, label_type=str, header=False,
delimiter=",")` returns `(samples, labels)`: each row's other columns as a
sample of floats, and its label column passed through `label_type`, so
`int` reads class numbers and `float` regression targets.
`label_column=None` reads features only. `encode_labels(labels, classes=None)`
numbers text labels by their sorted classes and returns `(codes, classes)`;
pass the training set's classes to number a test set the same way:

```python
samples, names = read_csv("iris.csv", header=True)
labels, classes = encode_labels(names)
targets = present(one_hot(labels, len(classes)), batch=32, steps=1)
```

## Supported methods

The layers follow Generalized Latent Equilibrium. Three related methods
are settings of the same layers:

| Method | What it adds | How to use it |
| --- | --- | --- |
| Latent Equilibrium (LE) | Continuous learning with local rules | Set `tau_r` equal to `tau_m`. Rates then follow their inputs without lag, and errors reach each layer at once. |
| Generalized Latent Equilibrium (GLE) | Credit assignment across time | Give `tau_m` and `tau_r` different values, per call or per neuron. |
| Variational Latent Equilibrium (VLE) | Backward weights that learn to correct GLE's errors | Give each layer `backward_weights=` and pass `eta_backward=` to `run()` or `train()`. |
| Phaseless Alignment Learning (PAL) | Feedback weights learned without reading the forward weights | Also pass `pal_noise=` and `pal_rate=`. See [Phaseless Alignment Learning](#phaseless-alignment-learning). |

On its own, the VLE rule for backward weights reads the forward weights,
so it is not local in space. With PAL it is, as the VLE paper proposes.
Without `eta_backward`, backward weights stay fixed, which is feedback
alignment.

Enhanced Variational Latent Equilibrium (EVLE) trains the same layers
from exact credit over blocks of steps. It keeps a block's activity and
carries errors through the transposed forward weights, so it is local
neither in time nor in space. See
[Learn from exact credit over blocks](#learn-from-exact-credit-over-blocks).

## Learn from exact credit over blocks

`train_blocks()` holds the weights still for `block` steps, runs the
exact reverse of those steps, and then moves the weights once. It runs on
Metal, CUDA and ROCm, for networks whose layers have no backward weights; a
`GLEPopulation` trains all of its networks in the same launches (see
[Train many networks together](#train-many-networks-together)).

```python
from elisa_latent_equilibrium import MultilayerGLE

model = MultilayerGLE.from_widths(32, (1, 53, 53, 10), output_activation="softmax", device="metal")
model.reset_state()
loss = model.train_blocks(inputs, targets, block=90, dt=0.05, tau_m=0.05, tau_r=0.05, eta=0.002,
                          optimizer="adam")
# Gauss-Newton steps: each layer's step bounded, the curvature probed every fourth block.
loss = model.train_blocks(inputs, targets, block=90, dt=0.05, tau_m=0.05, tau_r=0.05, eta=1.0,
                          optimizer="gauss_newton")
```

[Block learning](docs/block_learning.md) describes every setting: the
boundary, whitening and its band, the optimizers and the Gauss-Newton step.

A chunk longer than `block` is a run of blocks, each stepping in turn;
the last may be shorter. The gains of the calibrated boundary stay with
the network between calls, and the first block after `reset_state()` does
not fit them. `train_blocks()` returns the mean squared error of the
chunk, each block measured before its own step.

`run_blocks()` is the forward pass of those blocks alone: it returns a
layer's rates over a sequence without targets and without moving a weight,
which scores a network trained in blocks at the cost of its forward pass.

`train_sequences()` trains on many independent sequences, such as the
examples of a dataset, in one call. Each sequence starts from a fresh
state and is one block with the zero boundary, so it ends the way
`reset_state()` followed by `train_blocks(..., block=steps,
boundary="zero")` would. On CUDA and ROCm the GPU runs every sequence of
the call, its updates included, without returning to Python in between:

```python
# inputs: (sequences, steps, batch, inputs); targets: (sequences, steps, batch, outputs)
losses = model.train_sequences(inputs, targets, dt=0.05, tau_m=0.05, tau_r=0.05, eta=0.002, optimizer="adam")
```

It returns one loss per sequence. `eta` may also be one learning rate per
sequence, such as a schedule.

A dataset trained on epoch after epoch can stay on the GPU.
`keep_examples()` copies its examples there once, each one sample's
frames and targets at every step. `train_examples()` then takes, for each
sequence, the numbers of the examples that make up its batch, and the GPU
gathers them itself:

```python
# inputs: (examples, steps, inputs); targets: (examples, steps, outputs)
examples = model.keep_examples(inputs, targets)
# batches: (sequences, batch) example numbers, such as a shuffled epoch
losses = model.train_examples(examples, batches, dt=0.05, tau_m=0.05, tau_r=0.05, eta=0.002, optimizer="adam")
```

It trains exactly as `train_sequences()` would on the sequences the
numbers name.

`before_step=` runs a function of yours between each block's gradient and
its step. It receives a `BlockPause`, which reads and replaces the gradient
the step will follow, what the calibrated boundary keeps, and the block's
losses, and says where the block buffer lies on the device. Processes that
each train on part of a batch use it to add their gradients before any of
them steps; `first_sample=` and `whole_batch=` then tell Gauss-Newton's
probes where the part lies, so each sample draws the noise it would in the
whole batch. [Block learning](docs/block_learning.md#between-the-gradient-and-the-step)
describes both.

## Activations, time constants and learned feedback

A layer is linear by default, takes its time constants from each call, and
sends errors to its inputs through its transposed weights. Each of these
can be changed per layer:

```python
DenseGLE(batch, inputs, outputs, weights,
         activation="tanh",              # or another name from the table below
         tau_m=membrane_times,           # one per neuron
         tau_r=prospective_times,        # one per neuron
         backward_weights=backward)      # shape (inputs, outputs)
```

| Activation | Rate |
| --- | --- |
| `"linear"` | the potential itself |
| `"tanh"` | hyperbolic tangent |
| `"logistic"` | 1 / (1 + e^-x) |
| `"relu"` | max(x, 0) |
| `"leaky_relu"` | x above zero, 0.01 x below |
| `"elu"` | x above zero, e^x - 1 below |
| `"softplus"` | log(1 + e^x) |
| `"softmax"` | normalised exponentials over the layer |

`"softmax"` is for a last layer trained on targets; its error is the
difference between target and rate. Backward weights carry errors in
place of the transposed weights. With `eta_backward=` on `run()` or
`train()` they learn to carry what the forward weights imply, from each
error potential and its second difference in time. The loss stays the mean
squared distance between rates and targets for every activation.

Every device runs these layers. The GPUs' activation functions can differ
from the CPU's in the last bits. `python3 -m examples.sequence_classification` trains such a network to
classify sequences that arrive one value per step. Pass `--data` with the
MNIST-1D pickle its authors publish to train on that instead of the
built-in shapes, and `--device` to pick where it runs. Every step takes a
gradient step, carried by momentum or taken by Adam when a call asks; the
example takes plain steps, or with `--blocks` and a GPU `--device` learns
from exact credit over blocks with Gauss-Newton steps.

### Phaseless Alignment Learning

PAL makes learning the backward weights local. Neurons below a layer with
backward weights receive a little noise at every step. The forward weights
carry that noise into the layer's own rates, so its correlation with how
those rates change follows the forward weights. Each layer with backward
weights keeps `aligned_weights` that learn from this correlation. The
backward weights then learn against the aligned weights wherever the VLE
rule would read the forward weights.

```python
network.train(inputs, targets, dt=0.1, tau_m=0.4, tau_r=0.4, eta=0.01,
              eta_backward=0.02, pal_noise=0.1, pal_rate=2.0, pal_seed=0)
```

- `pal_noise` is the standard deviation of the uniform noise added to each
  such neuron's drive. Zero, the default, turns PAL off. The noise also
  reaches the forward pass and the loss, so keep it small next to the rates.
- `pal_rate` is the learning rate of the aligned weights, and `pal_decay`
  how fast they decay. `pal_decay` defaults to `pal_noise` squared. With
  linear neurons and `tau_r` equal to `tau_m`, the aligned weights then
  settle at the transposed forward weights. Activation slopes scale them down.
- Each step draws fresh noise, and the layer above correlates it with how
  its rates changed over that step. This is PAL with its noise and
  high-pass time constants equal to the step: noise reaches the layer above
  within the step it is drawn.
- The noise depends only on `pal_seed`, the network's step count, the layer
  and the neuron, so the same calls repeat on any device and any number of
  threads. Checkpoints keep the step count, so a resumed run draws the noise
  it would have drawn. The networks of a population draw the same noise.
- Aligned weights start as a copy of the backward weights unless
  `DenseGLE(aligned_weights=...)` gives them, and checkpoints keep them. The
  first layer's inputs are data, which receive no noise, so its aligned
  weights do not learn.

## Train many networks together

`GLEPopulation` trains independent networks of one shape, each on its own
data:

```python
from elisa_latent_equilibrium import GLEPopulation

population = GLEPopulation(networks, device="cuda")
losses = population.train(inputs, targets, **settings)
```

`networks` are CPU `MultilayerGLE` models with the same batch size and layer
widths. On a GPU they also share each layer's activation and which of its
options are set. Inputs and targets hold one chunk per network: an FP32 buffer of
shape `(networks, steps, batch, width)`, or a sequence of the chunks
`MultilayerGLE.train()` accepts. `train()` returns one loss per network,
and with `momentum=` or `optimizer="adam"` each network keeps moments of its
own; the networks share one count of Adam steps.
`to_device(inputs, targets)` packs a chunk once and keeps it on the
population's device as two `DeviceChunk`s, which `train()` takes in place of
buffers: a chunk trained on again and again then crosses to a CUDA or ROCm
device once rather than with every call. On a GPU,
`train_blocks()` trains every network with exact credit over blocks, as
`MultilayerGLE.train_blocks()` does, with gains, moments and Gauss-Newton
curvature of its own, and returns one loss per network; the trust region
keeps or refuses each network's Gauss-Newton step by its own loss.
`GLEPopulation.from_widths(count, batch, widths, seed=0)` builds `count`
networks as `MultilayerGLE.from_widths` does, each from its own seeds, for
an ensemble or a sweep over starting weights. `state_dicts()` and `GLEPopulation.from_state_dicts()` save and restore the
whole population, and `save(path)` and `GLEPopulation.load(path)` keep it in
a JSON file. `fit(inputs, targets, epochs=..., **settings)` trains
every network for several passes as `MultilayerGLE.fit()` does and returns
each pass's losses, one per network; `verbose=True` prints each pass's
lowest, mean and highest loss, and `shuffle`, `hold`, `seed`, `repeat`,
`validation`, `score`, `patience`, `restore_best` and `checkpoint` work as
they do for one network. Each validation entry holds one loss per network,
and a score function takes the population and returns one number per
network; patience, `restore_best`, checkpoints and `reduce_on_plateau`
follow the mean over the networks. `load_state_dicts(checkpoints)` puts checkpoints
into a population of the same shape on its own device.
`predict(inputs, **settings)` returns each network's output rates for its
own inputs, and `evaluate(inputs, targets, **settings)` returns each
network's loss with learning off; both leave the population unchanged.
`set_eta_scale(layer, scale)` freezes or scales a layer in every network,
`copy()` makes an independent population, and `network(position)` takes one
network out as a `MultilayerGLE`, for example the best one of a sweep.

`python3 -m examples.ensemble` trains eight differently seeded networks on
the two-moons set together, restores the epoch with the lowest mean
validation loss, and averages their votes on held-out samples.

On a GPU every network trains in the same kernel launches, so a network
too small to fill the GPU alone costs little more as part of a population.
An FP32 buffer backed by `bytes` is uploaded without copying. On the CPU
each thread takes networks a few steps at a time: the one that has come
least far that no other thread holds. The networks advance together, and a
slower core holds a network for a few steps rather than a whole chunk.

`PopulationFitting` is the epoch loop behind `GLEPopulation.fit`. A class
of your own that trains many networks of one shape, such as one that
spreads them over several processes, gets the same `fit`, with patience,
the best epoch, checkpoints and schedules, by subclassing it; its
docstring lists the methods the loop calls.

## API at a glance

| Name | What it does |
| --- | --- |
| `DenseGLE(batch, inputs, outputs, weights, ...)` | One layer; `DenseGLE.initialized(...)` draws its weights from a seed |
| `MultilayerGLE(layers, device=...)` | A network: `from_widths`, `run`, `train`, `train_blocks`, `train_sequences`, `keep_examples`, `train_examples`, `run_blocks`, `fit`, `predict`, `evaluate`, `copy`, `with_batch`, `save`, `load`, `state_dict`, `summary` |
| `GLEPopulation(networks, device=...)` | Many networks of one shape: `from_widths`, `train`, `train_blocks`, `train_sequences`, `to_device`, `fit`, `predict`, `evaluate`, `network`, `copy`, `save`, `load`, `state_dicts`, `load_state_dicts` |
| `DeviceExamples` | Examples `keep_examples` copied to a GPU once, which `train_examples` gathers sequences from |
| `FitHistory` | What `fit` returns: each pass's loss, with `validation`, `scores`, `best_epoch` and `seconds` |
| `TwoLayerGLE` | A hidden and an output layer stepped together on the CPU with fixed inputs and error signals |
| `available_devices()`, `device_count(kind)` | The devices that can train here, `"cpu"` first, and how many devices a backend sees |
| `BlockPause`, `BlockMemory` | What `train_blocks(before_step=...)` hands its function between a block's gradient and its step, and where the block buffer lies |
| `PopulationFitting` | The epoch loop behind `GLEPopulation.fit`, for classes of your own that train many networks |
| `present`, `final_rates` | Turn samples into held frames, and read each sample's rates back |
| `sequence_batches`, `mean_rates` | Turn sequences into frames, and average each row's rates over time |
| `split`, `folds` | Hold out samples, by class with `stratify=True`, and make cross-validation folds |
| `standardize`, `unstandardize`, `rescale` | Scale features by their spread or range, and scale back |
| `read_csv`, `encode_labels` | Read samples and labels from a CSV file, and number text labels by class |
| `two_moons`, `spirals` | Small labelled point sets to try a classifier on |
| `one_hot`, `predicted_labels`, `accuracy`, `top_k_accuracy`, `cross_entropy` | Classification targets, predictions and scores |
| `confusion_matrix`, `class_scores` | Per-class counts, and precision, recall and F1 from them |
| `balanced_accuracy`, `roc_auc` | Scores that a rare class weighs on as much as a common one |
| `mean_squared_error`, `mean_absolute_error`, `r2_score` | Regression scores against real-valued targets |
| `step_decay`, `exponential_decay`, `linear_decay`, `cosine_decay`, `cosine_restarts`, `warmup`, `reduce_on_plateau` | Learning-rate schedules for `fit` |

## How a training step works

1. The network visits its layers in input-to-output order. Each hidden
   layer uses the preceding layer's current rates and the next layer's
   feedback from the previous step.
2. The output layer computes its current rate and uses `target - rate`
   to drive its error trace. Mean squared error uses these predictions
   before the output weights update.
3. Each layer propagates its error through its pre-update weights, then
   applies a batch-averaged update to its weights and bias, along their
   velocities when a call sets a momentum or by Adam when a call asks for
   it. Its feedback is available to
   the preceding layer on the next step.

The CPU spreads a chunk over threads, which start once per chunk and meet
between phases, and the GPU backends run the whole update on the GPU, reusing
model state and workspace across calls. `threads=` on `run()` and `train()`
caps how many CPU threads a chunk uses, and defaults to the available cores
up to sixteen, or up to thirty-two for a population of more networks than
that whose chunk fits in half the shared cache; the result is the same bits
on any number of threads.
`CUDA_KERNEL_TARGET` on the build command sets the oldest GPU generation the
CUDA kernels support, `sm_70` by default, and `ROCM_KERNEL_TARGET` the AMD
GPU the ROCm kernels are compiled for, the installed one by default.
[How the backends share out a training step](docs/backends.md) describes
each backend's work in detail.

## Checkpoint and resume

```python
import json
from pathlib import Path

checkpoint = Path("checkpoint.json")
checkpoint.write_text(json.dumps(network.state_dict(), allow_nan=False))
resumed = MultilayerGLE.from_state_dict(
    json.loads(checkpoint.read_text()), device="cpu"
)
```

A checkpoint contains weights, biases, the traces and feedback needed
for the next step, the velocities of a network trained with momentum, the
moments and step count of one trained by Adam, and the step count that
picks PAL's noise. Resume with
the next chunk and the same training settings. Choose another built
backend in `from_state_dict()` to move the checkpoint to a different
device.

Use `network.layers` to inspect weights, rates, and feedback. CPU layers
are live. GPU layers are detached snapshots taken when you access the
property.

## Test and benchmark

Run `make test` for the CPU suite. Build the GPU backend first, then set
`ELISA_TEST_DEVICE` to `metal`, `cuda` or `rocm` on the test command to
check GPU training and checkpoint moves. On CUDA, `make sanitize-cuda`
runs the GPU tests under NVIDIA's compute-sanitizer, which fails them
where any kernel or copy touches device memory outside what was allocated
or reads device memory that nothing wrote. Set `ELISA_MNIST1D_DATA` to the
MNIST-1D pickle to also train the sequence example on it and compare the
selected device with the CPU. Where PyTorch is installed, the tests also
check `benchmarks/torch_reference.py`, the same training step written in
PyTorch, against the library; elsewhere they skip it. The library itself
never needs PyTorch.

The tests are grouped by what they hold to account: `tests/dynamics`
checks layers and networks against references written out step by step,
`tests/backends` checks that how a backend splits its work never changes
what it computes, that block learning on a GPU matches its references, and
that the GPU hosts refuse memory that does not fit, `tests/training` covers fitting, populations, datasets
and scores, and `tests/example_scripts` runs the examples end to end.

Use `python3 -m benchmarks.devices cpu metal` or
`python3 -m benchmarks.devices cpu cuda`, or `rocm`, to compare backends on your machine.
Use `--sweep` to compare batch sizes and `--phases` to time individual GPU
training phases. `python3 -m benchmarks.population cpu cuda` times a
population against the number of networks trained together. Where PyTorch
is installed, `python3 -m benchmarks.compare_torch cpu cuda` times the
library beside the same training step in PyTorch, eager, compiled and, on
CUDA, as one graph per chunk, and reports how far each one's weights end up
from the library's.

## License

The [Zero-Clause BSD license](LICENSE) permits reuse and redistribution without attribution.
