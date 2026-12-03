# Block learning

`train_blocks()` on a `MultilayerGLE` or a `GLEPopulation` holds the
weights still for `block` steps, runs the exact reverse of those steps,
and then moves the weights once. [Backends](backends.md) describes how
the Metal kernels run a block.

## Settings

| Setting | What it does |
| --- | --- |
| `boundary="calibrated"` | What later steps owe a block's last step is the error neurons' estimate, scaled by a gain per neuron that the next block's exact reverse fits. `forgetting` weighs earlier blocks down. `"zero"` leaves that credit out, which is truncated backpropagation through time. |
| `whiten=`, `whiten_cut=` | Scales each frequency of a neuron's credit as GLE's error neurons would, without shifting it in time. `whiten=1.0` with `whiten_cut` at the layer's `tau_r` gives GLE's gain. |
| `whiten_band=` | Smooths the credit with this time constant, forwards and backwards, so the whitening does not amplify what lies above the signal. |
| `optimizer=` | `"sgd"` with `momentum=` and `nesterov=`, `"adam"`, or `"gauss_newton"`. |
| `damping=`, `curvature_decay=`, `probe_every=` | For `"gauss_newton"`: each layer's gradient is divided by a Kronecker-factored Gauss-Newton matrix estimated from random probes of the block's reverse, one every `probe_every` blocks (4 by default), with running means that decay by `curvature_decay`, and damped by `damping` (0.01 by default), relative to the mean curvature. It needs NumPy. |
| `trust=` | For `"gauss_newton"`: replays each block and keeps its step only where the block's loss is lower; the damping halves after a kept step, down to `damping_floor`, and quadruples after a refused one. Off by default, since the replay costs a forward pass per block. |
| `damping_floor=`, `step_bound=` | For `"gauss_newton"`: the least damping, relative to the mean curvature (0.01 by default), and the largest root mean square of a layer's step before `eta` (no bound by default). A few probes leave directions of little curvature poorly measured, and an undamped, unbounded step along them can throw a layer into saturation. With the bound met, `eta` times `step_bound` is how far a layer moves per block, so the two are set together for each task. |

## Gauss-Newton steps

With `"gauss_newton"`, whitening and the band shape the gradient that the
curvature divides; the probes, and so the curvature, come from the plain
reverse. By default the damping stays where `damping` sets it and the
curvature is probed every fourth block; the trust region replays every
block instead and moves the damping by what the replay shows:

```python
loss = model.train_blocks(inputs, targets, block=90, dt=0.05, tau_m=0.05, tau_r=0.05, eta=1.0,
                          optimizer="gauss_newton", step_bound=0.005)
# The trust region, starting from a damping of 1 and probing every block.
loss = model.train_blocks(inputs, targets, block=90, dt=0.05, tau_m=0.05, tau_r=0.05, eta=1.0,
                          optimizer="gauss_newton", step_bound=0.005, trust=True, damping=1.0,
                          probe_every=1)
```

A population keeps one curvature per network: each network probes with its
own noise, and the trust region judges each network's step alone.
