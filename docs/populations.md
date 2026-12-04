# Train many networks together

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
buffers: a chunk trained on again and again then crosses to the GPU once
rather than with every call. On a GPU,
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
