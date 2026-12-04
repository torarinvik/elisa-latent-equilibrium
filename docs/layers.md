# Activations, time constants and learned feedback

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

## Phaseless Alignment Learning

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
