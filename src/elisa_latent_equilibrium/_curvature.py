"""The Gauss-Newton step of block learning: each network's curvature, and the step it gives every network.

A probe is a block's exact reverse run on random unit output errors in
place of the real ones. Its gradient G for a layer, with the biases as one
more input, satisfies E[vec(G) vec(G)^T] = J^T J, the Gauss-Newton matrix
of the block's outputs in that layer's parameters. Each network keeps
running means of G G^T and G^T G, and its step for a layer is
s (L + d s/n I)^-1 G (R + d s/m I)^-1, with s the factors' common trace and
d the damping.
"""
from array import array

# The damping's range under the trust region.
_LEAST_DAMPING, _MOST_DAMPING = 1e-8, 1e4


def _layer_matrices(shapes, values):
    """Each layer's part of every network's values, as networks by outputs by inputs and one: the weights', then
    the biases'. `values` holds one row per network."""
    import numpy
    first = 0
    for outputs, inputs in shapes:
        weights = values[:, first:first + outputs * inputs].reshape(-1, outputs, inputs)
        bias = values[:, first + outputs * inputs:first + outputs * (inputs + 1)]
        yield numpy.concatenate([weights, bias[:, :, None]], axis=2)
        first += outputs * (inputs + 1)


def _products(numpy):
    """Where matrix products are taken. Some BLAS libraries, Apple's Accelerate among them, leave
    floating-point flags raised by products of finite matrices, which NumPy would report as overflow or
    division by zero; the flags are ignored there, and a product that is not finite still shows in the
    step it gives."""
    return numpy.errstate(divide="ignore", over="ignore", invalid="ignore")


class Curvature:
    """One network's Kronecker-factored Gauss-Newton matrix for each layer, estimated from probes.

    The damping, relative to the mean curvature, never falls below
    `damping_floor`, and a layer's step whose root mean square exceeds
    `step_bound` is scaled down to it. `version` counts the changes of the
    factors and the damping, so that inverted factors can be kept between them.
    """

    def __init__(self, shapes, damping, decay, damping_floor=0.0, step_bound=None):
        import numpy
        self._numpy = numpy
        self.shapes = shapes
        self.damping_floor, self.step_bound = damping_floor, step_bound
        self.damping, self.decay, self.probes, self.version = max(damping, damping_floor), decay, 0, 0
        self.left = [numpy.zeros((outputs, outputs)) for outputs, _ in shapes]
        self.right = [numpy.zeros((inputs + 1, inputs + 1)) for _, inputs in shapes]
        # The step of this network alone, for precondition().
        self._alone = None

    def probe(self, gradient):
        """Take one probe's gradient into the factors."""
        self.probes += 1
        self.version += 1
        values = self._numpy.asarray(gradient, dtype=self._numpy.float64)[None]
        for layer, matrix in enumerate(_layer_matrices(self.shapes, values)):
            matrix = matrix[0]
            with _products(self._numpy):
                self.left[layer] = self.decay * self.left[layer] + (1 - self.decay) * matrix @ matrix.T
                self.right[layer] = self.decay * self.right[layer] + (1 - self.decay) * matrix.T @ matrix

    def precondition(self, gradient):
        """The damped Gauss-Newton step for every parameter, in the order the gradient lists them."""
        if self._alone is None:
            self._alone = Preconditioner([self])
        return self._alone.steps([gradient])[0]

    def kept(self):
        """A step lowered its block's loss: trust the curvature more, down to the floor."""
        self._damped(max(self.damping / 2, self.damping_floor, _LEAST_DAMPING))

    def refused(self):
        """A step raised its block's loss: trust the curvature less."""
        self._damped(min(self.damping * 4, _MOST_DAMPING))

    def _damped(self, damping):
        """Take a new damping."""
        if damping != self.damping:
            self.damping = damping
            self.version += 1


class Preconditioner:
    """Every network's damped Gauss-Newton step, each layer's products taken for all networks at once.

    The networks share their layers' shapes and their step bound. The
    inverted factors are kept until a probe or a change of damping changes
    one network's curvature.
    """

    def __init__(self, curvatures):
        self.curvatures = curvatures
        self._versions, self._inverses = None, None

    def steps(self, gradients):
        """Each network's step for every parameter, in the order its gradient lists them."""
        numpy, curvature = self.curvatures[0]._numpy, self.curvatures[0]
        versions = [each.version for each in self.curvatures]
        if versions != self._versions:
            self._versions, self._inverses = versions, self._inverted()
        values = numpy.stack([numpy.asarray(gradient, dtype=numpy.float64) for gradient in gradients])
        pieces = []
        for (scale, left, right), matrices in zip(self._inverses, _layer_matrices(curvature.shapes, values)):
            with _products(numpy):
                step = self._bounded(scale * left @ matrices @ right, curvature.step_bound)
            pieces.extend((step[:, :, :-1].reshape(len(values), -1), step[:, :, -1]))
        return [array("f", row.tobytes()) for row in numpy.concatenate(pieces, axis=1).astype(numpy.float32)]

    def _inverted(self):
        """Each layer's scales, the factors' common traces, and its damped factors inverted, network by network."""
        numpy, inverses = self.curvatures[0]._numpy, []
        corrections = numpy.array([1 - each.decay ** each.probes for each in self.curvatures])[:, None, None]
        dampings = numpy.array([each.damping for each in self.curvatures])[:, None, None]
        for layer in range(len(self.curvatures[0].shapes)):
            left = numpy.stack([each.left[layer] for each in self.curvatures]) / corrections
            right = numpy.stack([each.right[layer] for each in self.curvatures]) / corrections
            scale = numpy.trace(left, axis1=1, axis2=2)[:, None, None]
            inverses.append((scale, numpy.linalg.inv(left + dampings * scale / left.shape[1] * numpy.eye(left.shape[1])),
                             numpy.linalg.inv(right + dampings * scale / right.shape[1] * numpy.eye(right.shape[1]))))
        return inverses

    def _bounded(self, steps, bound):
        """Each network's step for a layer, scaled down to a root mean square of `bound` where it is larger."""
        if bound is None:
            return steps
        numpy = self.curvatures[0]._numpy
        sizes = numpy.sqrt(numpy.mean(steps * steps, axis=(1, 2), keepdims=True))
        return numpy.where(sizes > bound, steps * (bound / numpy.maximum(sizes, 1e-30)), steps)
