"""Block learning: exact credit over blocks of steps, on a GPU.

The weights stay still while a block of steps is taped. The exact reverse
of those steps then gives every neuron its credit at every step, and the
weights move once per block. What later blocks owe the block's last step
is left out, or estimated by the layers' error neurons with a gain per
neuron that later blocks fit.
"""
from array import array

from ._arguments import _finite_fp32, _step_parameters, _weight_keep
from ._descent import _QUIET_ADAM, _descent, _wanted_moments
from ._gpu import BlockPlan

# The phases a block may run, as the backend numbers them.
_TAPE, _REVERSE, _CALIBRATE, _WHITEN, _GRADIENT, _STEP = 1, 2, 4, 8, 16, 32
_BOUNDARIES = {"zero": 0, "calibrated": 1}
_COUNTER_RANGE = 2**32
# A recorded layer past every network's last: the block kernels record nothing.
_NOTHING_RECORDED = 2**32 - 1


def _settings(block, boundary, forgetting, whiten, whiten_cut, whiten_band, dt):
    """What every block of a call shares, checked: its length, boundary and whitening."""
    if type(block) is not int or block < 1:
        raise ValueError("block expects a positive number of steps")
    if boundary not in _BOUNDARIES:
        raise ValueError(f"unknown boundary {boundary!r}; choose zero or calibrated")
    numbers = {"forgetting": forgetting, "whiten": whiten, "whiten_band": whiten_band,
               "whiten_cut": dt if whiten_cut is None else whiten_cut}
    numbers = {name: _finite_fp32(value, name) for name, value in numbers.items()}
    if not 0 <= numbers["forgetting"] <= 1:
        raise ValueError("forgetting must lie between zero and one")
    if min(numbers["whiten"], numbers["whiten_band"]) < 0 or numbers["whiten_cut"] <= 0:
        raise ValueError("whiten and whiten_band must not be negative, and whiten_cut must be positive")
    return {"length": block, "boundary": _BOUNDARIES[boundary], "forgetting": numbers["forgetting"],
            "strength": numbers["whiten"], "cut": numbers["whiten_cut"], "band": numbers["whiten_band"]}


def _bounds(damping_floor, step_bound):
    """The Gauss-Newton step's damping floor and step bound, checked."""
    floor = _finite_fp32(damping_floor, "damping_floor")
    if floor < 0:
        raise ValueError("damping_floor must not be negative")
    if step_bound is not None and _finite_fp32(step_bound, "step_bound") <= 0:
        raise ValueError("step_bound must be positive, or None for no bound")
    return {"damping_floor": floor, "step_bound": step_bound}


def _probe_interval(probe_every):
    """How many blocks apart the Gauss-Newton probes lie, checked."""
    if type(probe_every) is not int or probe_every < 1:
        raise ValueError("probe_every expects a positive number of blocks")
    return probe_every


def _plan(settings, phases, continues, probing=0, seed=0):
    """A plan for training blocks: the targets are the signals, nothing is recorded, and the hidden layers'
    error neurons hear from above where the calibrated boundary reads them."""
    return BlockPlan(phases=phases, continues=int(continues), probing=probing, seed=seed % _COUNTER_RANGE,
                     feeds_back=int(settings["boundary"] == _BOUNDARIES["calibrated"]), supervised=1,
                     record_layer=_NOTHING_RECORDED, **settings)


def _credit_phases(settings):
    """The phases that leave a block's gradient: tape, reverse, fit the gains, whiten, sum."""
    calibrate = _CALIBRATE if settings["boundary"] else 0
    whiten = _WHITEN if settings["strength"] or settings["band"] else 0
    return _TAPE | _REVERSE | calibrate | whiten | _GRADIENT


# The damping's range under the trust region.
_LEAST_DAMPING, _MOST_DAMPING = 1e-8, 1e4


class Curvature:
    """A Kronecker-factored Gauss-Newton matrix for each layer, estimated from probes.

    A probe is a block's exact reverse run on random unit output errors in
    place of the real ones. Its gradient G for a layer, with the biases as
    one more input, satisfies E[vec(G) vec(G)^T] = J^T J, the Gauss-Newton
    matrix of the block's outputs in that layer's parameters. The factors
    are running means of G G^T and G^T G.

    The damping, relative to the mean curvature, never falls below
    `damping_floor`, and a layer's step whose root mean square exceeds
    `step_bound` is scaled down to it.
    """

    def __init__(self, shapes, damping, decay, damping_floor=0.0, step_bound=None):
        import numpy
        self._numpy = numpy
        self.shapes = shapes
        self.damping_floor, self.step_bound = damping_floor, step_bound
        self.damping, self.decay, self.probes = max(damping, damping_floor), decay, 0
        self.left = [numpy.zeros((outputs, outputs)) for outputs, _ in shapes]
        self.right = [numpy.zeros((inputs + 1, inputs + 1)) for _, inputs in shapes]
        # Each layer's scale and inverted damped factors, kept until a probe or a change of the damping.
        self._inverses = None

    def _layers(self, gradient):
        """Each layer's gradient as a matrix of outputs by inputs and one: the weights', then the biases'."""
        numpy, first = self._numpy, 0
        values = numpy.asarray(gradient, dtype=numpy.float64)
        for outputs, inputs in self.shapes:
            weights = values[first:first + outputs * inputs].reshape(outputs, inputs)
            bias = values[first + outputs * inputs:first + outputs * (inputs + 1)]
            yield numpy.concatenate([weights, bias[:, None]], axis=1)
            first += outputs * (inputs + 1)

    def probe(self, gradient):
        """Take one probe's gradient into the factors."""
        self.probes += 1
        for layer, matrix in enumerate(self._layers(gradient)):
            self.left[layer] = self.decay * self.left[layer] + (1 - self.decay) * matrix @ matrix.T
            self.right[layer] = self.decay * self.right[layer] + (1 - self.decay) * matrix.T @ matrix
        self._inverses = None

    def precondition(self, gradient):
        """The damped Gauss-Newton step for every parameter, in the order the gradient lists them."""
        if self._inverses is None:
            self._inverses = self._inverted()
        steps = []
        for (scale, left, right), matrix in zip(self._inverses, self._layers(gradient)):
            step = self._bounded(scale * left @ matrix @ right)
            steps.extend((step[:, :-1].ravel(), step[:, -1]))
        return array("f", self._numpy.concatenate(steps).astype(self._numpy.float32).tobytes())

    def _inverted(self):
        """Each layer's scale, the factors' common trace, and its two damped factors inverted."""
        numpy, correction, inverses = self._numpy, 1 - self.decay ** self.probes, []
        for left, right in zip(self.left, self.right):
            left, right = left / correction, right / correction
            scale = numpy.trace(left)
            inverses.append((scale, numpy.linalg.inv(left + self.damping * scale / len(left) * numpy.eye(len(left))),
                             numpy.linalg.inv(right + self.damping * scale / len(right) * numpy.eye(len(right)))))
        return inverses

    def _bounded(self, step):
        """A layer's step, scaled down to a root mean square of step_bound where it is larger."""
        size = float(self._numpy.sqrt(self._numpy.mean(step * step)))
        return step * (self.step_bound / size) if self.step_bound is not None and size > self.step_bound else step

    def kept(self):
        """A step lowered its block's loss: trust the curvature more, down to the floor."""
        self._damped(max(self.damping / 2, self.damping_floor, _LEAST_DAMPING))

    def refused(self):
        """A step raised its block's loss: trust the curvature less."""
        self._damped(min(self.damping * 4, _MOST_DAMPING))

    def _damped(self, damping):
        """Take a new damping; the inverted factors hold only for the one they were damped by."""
        if damping != self.damping:
            self.damping, self._inverses = damping, None


class BlockLearner:
    """Runs a network's chunks, or a population's, block by block on its GPU."""

    def __init__(self, model):
        self._model = model
        # Whether the next chunk follows the last block in time, so that its first block may fit the gains.
        self.continues = False
        # Each network's Gauss-Newton curvature, from its first Gauss-Newton step on.
        self.curvatures = None
        # Gauss-Newton blocks run, and probes drawn.
        self._blocks = self._probes = 0
        self.accepted = self.rejected = 0

    def train(self, frames, targets, batch, steps, integration, settings, descent):
        """Every block tapes, reverses and steps in one submission. Returns each network's mean squared failure."""
        gpu = self._model._gpu
        plan = _plan(settings, _credit_phases(settings) | _STEP, self.continues)
        loss = gpu.run_blocks(frames, targets, batch, steps, integration, plan, descent)
        self.continues = True
        return loss

    @property
    def curvature(self):
        """The first network's curvature, once a Gauss-Newton step has estimated it."""
        return None if self.curvatures is None else self.curvatures[0]

    def train_gauss_newton(self, frames, targets, batch, steps, integration, settings, newton):
        """A damped Gauss-Newton step per block and network, kept only where it lowers that network's block loss.

        `frames` and `targets` hold every network's chunk, network by network. Returns each network's
        mean squared failure before its blocks' steps.
        """
        gpu, length = self._model._gpu, settings["length"]
        shapes = newton["shapes"]
        if self.curvatures is None:
            self.curvatures = [Curvature(shapes, newton["damping"], newton["curvature_decay"], newton["damping_floor"],
                                         newton["step_bound"]) for _ in range(gpu.networks)]
        widths = batch * shapes[0][1], batch * shapes[-1][0]
        totals = [0.0] * gpu.networks
        for first in range(0, steps, length):
            count = min(length, steps - first)
            chunk = (_block_of(frames, widths[0], steps, first, count), _block_of(targets, widths[1], steps, first, count),
                     batch, count, integration)
            for network, loss in enumerate(self._gauss_newton_block(gpu, chunk, settings, newton)):
                totals[network] += count * loss
        losses = tuple(total / steps for total in totals)
        return losses if gpu.networks > 1 else losses[0]

    def _gauss_newton_block(self, gpu, chunk, settings, newton):
        """One block of every network: its gradient, a probe every `probe_every` blocks, a step, and the trust
        region's verdict per network. Only the trust region needs the state copies."""
        trusting = newton["trust"]
        start = gpu.raw_state() if trusting else None
        before = _per_network(gpu.run_blocks(*chunk, _plan(settings, _credit_phases(settings), self.continues)))
        self.continues = True
        gradients = [gpu.gradient(network) for network in range(gpu.networks)]
        if self._blocks % newton["probe_every"] == 0:
            self._probe(gpu, chunk, settings, newton["seed"])
        self._blocks += 1
        kept = gpu.raw_state() if trusting else None
        for network, (curvature, gradient) in enumerate(zip(self.curvatures, gradients)):
            gpu.set_gradient(curvature.precondition(gradient), network)
        gpu.run_blocks(*chunk, _plan(settings, _STEP, True))
        if not trusting:
            return before
        ended = gpu.raw_state()
        gpu.set_raw_state(gpu.with_trajectory_of(ended, start))
        after = _per_network(gpu.run_blocks(*chunk, _plan(settings, _TAPE, True)))
        gpu.set_raw_state(self._judged(gpu.with_trajectory_of(ended, kept), kept, before, after))
        return before

    def _probe(self, gpu, chunk, settings, seed):
        """Rerun the block's reverse on random output errors, and take each network's gradient into its curvature."""
        self._probes += 1
        gpu.run_blocks(*chunk, _plan(settings, _REVERSE | _GRADIENT, True, probing=1, seed=seed + self._probes))
        for network, curvature in enumerate(self.curvatures):
            curvature.probe(gpu.gradient(network))

    def _judged(self, moved, kept, before, after):
        """The state each network keeps: moved where its step lowered its block's loss, else as it was."""
        chosen, size = array("f", kept), len(kept) // len(before)
        for network, curvature in enumerate(self.curvatures):
            if after[network] < before[network]:
                self.accepted += 1
                curvature.kept()
                chosen[network * size:(network + 1) * size] = moved[network * size:(network + 1) * size]
            else:
                self.rejected += 1
                curvature.refused()
        return chosen


def _layer_shapes(owner):
    """Each layer's outputs and inputs, of a network or of each network of a population."""
    shape = getattr(owner, "_shape", None)
    if shape is not None:
        return [(outputs, inputs) for _, inputs, outputs in shape]
    return [(layer.outputs, layer.inputs) for layer in owner._layers]


def _per_network(loss):
    """A block's losses as a list with one per network, whether the GPU gave one float or a tuple."""
    return list(loss) if isinstance(loss, tuple) else [loss]


def _block_of(values, width, steps, first, count):
    """Steps `first` to `first + count` of every network's chunk of `steps` steps of `width` values each."""
    networks = len(values) // (steps * width)
    if networks == 1:
        return values[first * width:(first + count) * width]
    view, block = memoryview(values), array("f")
    for network in range(networks):
        start = (network * steps + first) * width
        block.frombytes(view[start:start + count * width].cast("B"))
    return block


def train_blocks(model, inputs, targets, **options):
    """What `MultilayerGLE.train_blocks` does, for the model it is called on."""
    from . import _sequence_buffer
    first, last = model._layers[0], model._layers[-1]
    frames = _sequence_buffer(inputs, first.batch, first.inputs, "inputs")
    wanted = _sequence_buffer(targets, first.batch, last.outputs, "targets")
    steps = len(frames) // (first.batch * first.inputs)
    if steps == 0 or len(wanted) != steps * first.batch * last.outputs:
        raise ValueError("inputs and targets must contain the same number of frames, and at least one")
    return _train(model, frames, wanted, first.batch, steps, **options)


def train_population_blocks(population, inputs, targets, **options):
    """What `GLEPopulation.train_blocks` does: every network in the same launches. Returns one loss per network."""
    if population._gpu is None:
        raise RuntimeError("block learning runs on a GPU backend that has the block kernels")
    batch, width, outputs = population._shape[0][0], population._shape[0][1], population._shape[-1][2]
    frames, wanted = population._packed(inputs, width, "inputs"), population._packed(targets, outputs, "targets")
    steps = len(frames) // (population._count * batch * width)
    if steps == 0 or len(wanted) != population._count * steps * batch * outputs:
        raise ValueError("every network's inputs and targets must hold the same number of frames, and at least one")
    loss = _train(population, frames, wanted, batch, steps, **options)
    return loss if isinstance(loss, tuple) else (loss,)


def _train(owner, frames, wanted, batch, steps, *, block, dt, tau_m, tau_r, eta, boundary, forgetting, whiten,
           whiten_cut, whiten_band, weight_decay, optimizer, momentum, nesterov, betas, epsilon, damping,
           curvature_decay, trust, probe_seed, probe_every, damping_floor, step_bound):
    """Trains a network, or every network of a population, on frames and targets packed network by network."""
    gpu = owner._gpu
    if gpu is None or not gpu.learns_blocks:
        raise RuntimeError("block learning runs on a GPU backend that has the block kernels")
    if gpu.has_backward_weights:
        raise ValueError("block learning carries credit through the forward weights; the layers must have no "
                         "backward weights")
    _, *integration = _step_parameters(1, dt, tau_m, tau_r, eta)
    integration.append(_weight_keep(integration[3], weight_decay))
    settings = _settings(block, boundary, forgetting, whiten, whiten_cut, whiten_band, integration[0])
    learner = owner._block_learner
    if optimizer == "gauss_newton":
        newton = {"damping": damping, "curvature_decay": curvature_decay, "trust": trust, "seed": probe_seed,
                  "probe_every": _probe_interval(probe_every), "shapes": _layer_shapes(owner),
                  **_bounds(damping_floor, step_bound)}
        loss = learner.train_gauss_newton(frames, wanted, batch, steps, integration, settings, newton)
    else:
        descent = _descent(optimizer, momentum, nesterov, betas, epsilon, owner._adam_steps)
        owner._start_moments(_wanted_moments(descent[0], descent[2]))
        loss = learner.train(frames, wanted, batch, steps, integration, settings, descent)
        owner._adam_steps += -(-steps // block) if descent[2]["stepping"] else 0
    owner._steps += steps
    return loss
