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
| `damping=`, `curvature_decay=`, `trust=`, `probe_every=` | For `"gauss_newton"`: each layer's gradient is divided by a Kronecker-factored Gauss-Newton matrix estimated from random probes of the block's reverse, one every `probe_every` blocks. With `trust`, a step is kept only where replaying the block shows a lower loss. It needs NumPy. |
| `damping_floor=`, `step_bound=` | For `"gauss_newton"`: the least damping, relative to the mean curvature, that kept steps lower it to, and the largest root mean square of a layer's step before `eta`. A few probes leave directions of little curvature poorly measured, and an undamped, unbounded step along them can throw a layer into saturation. |

## Gauss-Newton steps

With `"gauss_newton"`, whitening and the band shape the gradient that the
curvature divides; the probes, and so the curvature, come from the plain
reverse. Without the replay (`trust=False`) the damping stays where
`damping` sets it, and a probe every few blocks makes the step cheaper
still:

```python
loss = model.train_blocks(inputs, targets, block=90, dt=0.05, tau_m=0.05, tau_r=0.05, eta=1.0,
                          optimizer="gauss_newton", damping=0.01, damping_floor=0.01,
                          step_bound=0.005, trust=False, probe_every=4)
```

A population keeps one curvature per network: each network probes with its
own noise, and the trust region judges each network's step alone.
