"""A plain-Python statement of one training step, for checking the CPU backend.

Each layer is a dict holding weights (outputs by inputs), bias, the
activation's name, per-neuron time constants, optional backward weights
(inputs by outputs) with their aligned weights, and the dynamic state of
every sample.

Phaseless Alignment Learning draws its noise exactly as the backends do,
from 32-bit integer hashes, so the reference sees the same noise bits.
"""
from array import array
from math import exp, log, sqrt, tanh


RATE = {
    "linear": lambda potential: potential,
    "tanh": tanh,
    "logistic": lambda potential: 1. / (1. + exp(-potential)),
    "relu": lambda potential: max(potential, 0.),
    "softmax": lambda potential: potential,
    "leaky_relu": lambda potential: potential if potential > 0. else 0.01 * potential,
    "elu": lambda potential: potential if potential > 0. else exp(potential) - 1.,
    "softplus": lambda potential: max(potential, 0.) + log(1. + exp(-abs(potential))),
}
SLOPE = {
    "linear": lambda rate: 1.,
    "tanh": lambda rate: 1. - rate * rate,
    "logistic": lambda rate: rate * (1. - rate),
    "relu": lambda rate: 1. if rate > 0. else 0.,
    "softmax": lambda rate: 1.,
    "leaky_relu": lambda rate: 1. if rate > 0. else 0.01,
    "elu": lambda rate: 1. if rate > 0. else rate + 1.,
    "softplus": lambda rate: 1. - exp(-rate),
}


_WORD = 0xFFFFFFFF
_GOLDEN_RATIO = 0x9E3779B9


def _fp32(value):
    return array("f", [value])[0]


def _mix(value):
    value = ((value ^ (value >> 16)) * 0x7FEB352D) & _WORD
    value = ((value ^ (value >> 15)) * 0x846CA68B) & _WORD
    return value ^ (value >> 16)


def noise_key(seed, step, layer):
    """The noise stream of one layer's neurons at one step."""
    return _mix((seed + _mix((step + _mix((layer + _GOLDEN_RATIO) & _WORD)) & _WORD)) & _WORD)


def noise_scale(deviation):
    """What one count of a drawn integer is worth, rounded to FP32 as the backends round it."""
    return _fp32(_fp32(deviation) * _fp32(sqrt(3.) / 2**24))


def noise_value(key, position, scale):
    bits = _mix(key ^ _mix((position + _GOLDEN_RATIO) & _WORD))
    return _fp32((((bits >> 7) | 1) - 2**24) * scale)


def new_layer(batch, weights, activation, tau_m, tau_r, backward, aligned=None):
    outputs, inputs = len(weights), len(weights[0])
    zeros = lambda width: [[0.] * width for _ in range(batch)]
    if backward is not None and aligned is None:
        aligned = backward
    return dict(weights=[row[:] for row in weights], bias=[0.] * outputs, activation=activation,
                tau_m=tau_m, tau_r=tau_r, backward=None if backward is None else [row[:] for row in backward],
                aligned=None if aligned is None else [row[:] for row in aligned],
                soma=zeros(outputs), error_state=zeros(outputs), rates=zeros(outputs), errors=zeros(outputs),
                error_slope=zeros(outputs), feedback=zeros(inputs))


def softmax(potentials):
    highest = max(potentials)
    powers = [exp(potential - highest) for potential in potentials]
    return [power / sum(powers) for power in powers]


def advance_errors(layer, sample, instantaneous, dt):
    """Move one sample's error potentials; return them corrected by each time constant."""
    corrected_m, corrected_r = [], []
    for neuron, target in enumerate(instantaneous):
        potential = layer["error_state"][sample][neuron]
        slope = (target - potential) / layer["tau_r"][neuron]
        curvature = (slope - layer["error_slope"][sample][neuron]) / dt
        corrected_m.append(potential - layer["tau_m"][neuron] ** 2 * curvature)
        corrected_r.append(potential - layer["tau_r"][neuron] ** 2 * curvature)
        layer["error_slope"][sample][neuron] = slope
        layer["errors"][sample][neuron] = potential + layer["tau_m"][neuron] * slope
        layer["error_state"][sample][neuron] = potential + dt * slope
    return corrected_m, corrected_r


def advance_potentials(layer, sample, inputs, dt, noise=()):
    """Advance one sample's potentials; `noise` holds what each neuron's drive receives, if anything."""
    rates = []
    for neuron, row in enumerate(layer["weights"]):
        drive = layer["bias"][neuron] + sum(weight * value for weight, value in zip(row, inputs))
        drive += noise[neuron] if noise else 0.
        potential = layer["soma"][sample][neuron]
        slope = (drive - potential) / layer["tau_m"][neuron]
        rates.append(RATE[layer["activation"]](potential + layer["tau_r"][neuron] * slope))
        layer["soma"][sample][neuron] = potential + dt * slope
    layer["rates"][sample] = softmax(rates) if layer["activation"] == "softmax" else rates


def step_layer(layer, inputs, signals, supervised, dt, eta, eta_backward, alignment=None, weight_decay=0.,
               momentum=0., adam=None, nesterov=False):
    """Step one layer on a batch; return the squared distance from the targets when supervised.

    `alignment` is None without Phaseless Alignment Learning, else what
    `layer_alignment` gives for this layer. Each forward weight is scaled
    by one less eta times weight_decay before its gradient is added. With
    momentum, each forward weight and bias moves along its velocity: the
    velocity times momentum plus the batch's summed gradient, or with
    nesterov along that velocity times momentum plus the gradient. `adam`, a
    dict of betas, epsilon and the Adam step number counted from one, moves
    them by Adam instead, as `adam_direction` describes.
    """
    batch, outputs, width = len(inputs), len(layer["weights"]), len(layer["weights"][0])
    slope_of = SLOPE[layer["activation"]]
    reads_aligned = alignment is not None and layer["backward"] is not None
    squared, corrected, pulls, rate_changes = 0., [], [], []
    for sample in range(batch):
        noise = ([noise_value(alignment["key"], sample * outputs + neuron, alignment["scale"])
                  for neuron in range(outputs)] if alignment is not None and alignment["noisy"] else ())
        earlier = layer["rates"][sample][:]
        if supervised:
            advance_potentials(layer, sample, inputs[sample], dt, noise)
            differences = [target - rate for target, rate in zip(signals[sample], layer["rates"][sample])]
            squared += sum(difference * difference for difference in differences)
            instantaneous = [slope_of(rate) * difference
                             for rate, difference in zip(layer["rates"][sample], differences)]
            corrected_m, corrected_r = advance_errors(layer, sample, instantaneous, dt)
        else:
            instantaneous = [slope_of(rate) * signal
                             for rate, signal in zip(layer["rates"][sample], signals[sample])]
            corrected_m, corrected_r = advance_errors(layer, sample, instantaneous, dt)
            advance_potentials(layer, sample, inputs[sample], dt, noise)
        rate_changes.append([now - before for now, before in zip(layer["rates"][sample], earlier)])
        errors = layer["errors"][sample]
        forward_carry = lambda values: [sum(layer["weights"][neuron][feature] * values[neuron]
                                            for neuron in range(outputs)) for feature in range(width)]
        if layer["backward"] is None:
            layer["feedback"][sample] = forward_carry(errors)
        else:
            backward_carry = lambda values: [sum(weight * value for weight, value in zip(row, values))
                                             for row in layer["backward"]]
            layer["feedback"][sample] = backward_carry(errors)
            # With Phaseless Alignment Learning the aligned weights say what the forward weights imply.
            implied = ([sum(weight * value for weight, value in zip(row, corrected_r)) for row in layer["aligned"]]
                       if reads_aligned else forward_carry(corrected_r))
            pulls.append([wanted - carried for wanted, carried in zip(implied, backward_carry(corrected_m))])
        corrected.append(corrected_m)
    keep = 1. - eta * weight_decay
    if momentum or adam:
        layer.setdefault("velocity", [[0.] * width for _ in range(outputs)])
        layer.setdefault("bias_velocity", [0.] * outputs)
    if adam:
        layer.setdefault("second_moment", [[0.] * width for _ in range(outputs)])
        layer.setdefault("bias_second_moment", [0.] * outputs)
    for neuron in range(outputs):
        for feature in range(width):
            gradient = sum(layer["errors"][sample][neuron] * inputs[sample][feature] for sample in range(batch))
            if adam:
                layer["weights"][neuron][feature] = layer["weights"][neuron][feature] * keep + eta * adam_direction(
                    layer["velocity"][neuron], layer["second_moment"][neuron], feature, gradient / batch, adam)
                continue
            if "velocity" in layer:
                layer["velocity"][neuron][feature] = momentum * layer["velocity"][neuron][feature] + gradient
                gradient = momentum * layer["velocity"][neuron][feature] + gradient if nesterov else \
                    layer["velocity"][neuron][feature]
            layer["weights"][neuron][feature] = layer["weights"][neuron][feature] * keep + eta / batch * gradient
        gradient = sum(layer["errors"][sample][neuron] for sample in range(batch))
        if adam:
            layer["bias"][neuron] += eta * adam_direction(layer["bias_velocity"], layer["bias_second_moment"], neuron,
                                                          gradient / batch, adam)
            continue
        if "bias_velocity" in layer:
            layer["bias_velocity"][neuron] = momentum * layer["bias_velocity"][neuron] + gradient
            velocity = layer["bias_velocity"][neuron]
            gradient = momentum * velocity + gradient if nesterov else velocity
        layer["bias"][neuron] += eta / batch * gradient
    if layer["backward"] is not None:
        for feature in range(width):
            for neuron in range(outputs):
                layer["backward"][feature][neuron] += eta_backward / batch * sum(
                    pulls[sample][feature] * corrected[sample][neuron] for sample in range(batch))
    if reads_aligned and alignment["input_key"] is not None:
        learn_aligned(layer, alignment, rate_changes)
    return squared


def adam_direction(first, second, position, gradient, adam):
    """Adam's step for one parameter before the learning rate, which updates both its moments.

    Both moments take the batch's mean gradient, and the first, corrected
    for starting at zero, is divided by the root of the corrected second.
    """
    first_decay, second_decay = adam["betas"]
    first[position] = first_decay * first[position] + (1. - first_decay) * gradient
    second[position] = second_decay * second[position] + (1. - second_decay) * gradient * gradient
    corrected_first = first[position] / (1. - first_decay ** adam["step"])
    corrected_second = second[position] / (1. - second_decay ** adam["step"])
    return corrected_first / (corrected_second ** .5 + adam["epsilon"])


def learn_aligned(layer, alignment, rate_changes):
    """Move the aligned weights toward the batch correlation of input noise and rate change, less their decay."""
    batch, width = len(rate_changes), len(layer["aligned"])
    input_noise = [[noise_value(alignment["input_key"], sample * width + feature, alignment["scale"])
                    for feature in range(width)] for sample in range(batch)]
    for feature, row in enumerate(layer["aligned"]):
        for neuron, weight in enumerate(row):
            correlation = sum(input_noise[sample][feature] * rate_changes[sample][neuron] for sample in range(batch))
            row[neuron] = weight + alignment["rate"] * (correlation / batch - alignment["decay"] * weight)


def layer_alignment(layers, position, deviation, rate, decay, seed, step):
    """What Phaseless Alignment Learning gives layer `position` at absolute step `step`."""
    noisy = position + 1 < len(layers) and layers[position + 1]["backward"] is not None
    return dict(scale=noise_scale(deviation), rate=rate, decay=decay, noisy=noisy,
                key=noise_key(seed, step, position),
                input_key=noise_key(seed, step, position - 1) if position else None)


def step_network(layers, inputs, signals, supervised, dt, eta, eta_backward, alignment=None, weight_decay=0.,
                 momentum=0., adam=None, nesterov=False):
    """Step every layer in turn; return the mean squared error when the last one is supervised.

    `alignment` is None, or a dict of deviation, rate, decay, seed and the
    absolute step, which turns on Phaseless Alignment Learning.
    """
    squared = 0.
    for position, layer in enumerate(layers):
        is_last = position + 1 == len(layers)
        upstream = inputs if position == 0 else layers[position - 1]["rates"]
        downstream = signals if is_last else [row[:] for row in layers[position + 1]["feedback"]]
        settings = None if alignment is None else layer_alignment(layers, position, **alignment)
        squared = step_layer(layer, upstream, downstream, supervised and is_last, dt, eta, eta_backward, settings,
                             weight_decay, momentum, adam, nesterov)
    return squared / (len(inputs) * len(layers[-1]["weights"]))
