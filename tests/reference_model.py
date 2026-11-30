"""A plain-Python statement of one training step, for checking the CPU backend.

Each layer is a dict holding weights (outputs by inputs), bias, the
activation's name, per-neuron time constants, optional backward weights
(inputs by outputs) and the dynamic state of every sample.
"""
from math import exp, tanh


RATE = {
    "linear": lambda potential: potential,
    "tanh": tanh,
    "logistic": lambda potential: 1. / (1. + exp(-potential)),
    "relu": lambda potential: max(potential, 0.),
    "softmax": lambda potential: potential,
}
SLOPE = {
    "linear": lambda rate: 1.,
    "tanh": lambda rate: 1. - rate * rate,
    "logistic": lambda rate: rate * (1. - rate),
    "relu": lambda rate: 1. if rate > 0. else 0.,
    "softmax": lambda rate: 1.,
}


def new_layer(batch, weights, activation, tau_m, tau_r, backward):
    outputs, inputs = len(weights), len(weights[0])
    zeros = lambda width: [[0.] * width for _ in range(batch)]
    return dict(weights=[row[:] for row in weights], bias=[0.] * outputs, activation=activation,
                tau_m=tau_m, tau_r=tau_r, backward=None if backward is None else [row[:] for row in backward],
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


def advance_potentials(layer, sample, inputs, dt):
    rates = []
    for neuron, row in enumerate(layer["weights"]):
        drive = layer["bias"][neuron] + sum(weight * value for weight, value in zip(row, inputs))
        potential = layer["soma"][sample][neuron]
        slope = (drive - potential) / layer["tau_m"][neuron]
        rates.append(RATE[layer["activation"]](potential + layer["tau_r"][neuron] * slope))
        layer["soma"][sample][neuron] = potential + dt * slope
    layer["rates"][sample] = softmax(rates) if layer["activation"] == "softmax" else rates


def step_layer(layer, inputs, signals, supervised, dt, eta, eta_backward):
    """Step one layer on a batch; return the squared distance from the targets when supervised."""
    batch, outputs, width = len(inputs), len(layer["weights"]), len(layer["weights"][0])
    slope_of = SLOPE[layer["activation"]]
    squared, corrected, pulls = 0., [], []
    for sample in range(batch):
        if supervised:
            advance_potentials(layer, sample, inputs[sample], dt)
            differences = [target - rate for target, rate in zip(signals[sample], layer["rates"][sample])]
            squared += sum(difference * difference for difference in differences)
            instantaneous = [slope_of(rate) * difference
                             for rate, difference in zip(layer["rates"][sample], differences)]
            corrected_m, corrected_r = advance_errors(layer, sample, instantaneous, dt)
        else:
            instantaneous = [slope_of(rate) * signal
                             for rate, signal in zip(layer["rates"][sample], signals[sample])]
            corrected_m, corrected_r = advance_errors(layer, sample, instantaneous, dt)
            advance_potentials(layer, sample, inputs[sample], dt)
        errors = layer["errors"][sample]
        forward_carry = lambda values: [sum(layer["weights"][neuron][feature] * values[neuron]
                                            for neuron in range(outputs)) for feature in range(width)]
        if layer["backward"] is None:
            layer["feedback"][sample] = forward_carry(errors)
        else:
            backward_carry = lambda values: [sum(weight * value for weight, value in zip(row, values))
                                             for row in layer["backward"]]
            layer["feedback"][sample] = backward_carry(errors)
            pulls.append([implied - carried for implied, carried
                          in zip(forward_carry(corrected_r), backward_carry(corrected_m))])
        corrected.append(corrected_m)
    for neuron in range(outputs):
        for feature in range(width):
            layer["weights"][neuron][feature] += eta / batch * sum(
                layer["errors"][sample][neuron] * inputs[sample][feature] for sample in range(batch))
        layer["bias"][neuron] += eta / batch * sum(layer["errors"][sample][neuron] for sample in range(batch))
    if layer["backward"] is not None:
        for feature in range(width):
            for neuron in range(outputs):
                layer["backward"][feature][neuron] += eta_backward / batch * sum(
                    pulls[sample][feature] * corrected[sample][neuron] for sample in range(batch))
    return squared


def step_network(layers, inputs, signals, supervised, dt, eta, eta_backward):
    """Step every layer in turn; return the mean squared error when the last one is supervised."""
    squared = 0.
    for position, layer in enumerate(layers):
        is_last = position + 1 == len(layers)
        upstream = inputs if position == 0 else layers[position - 1]["rates"]
        downstream = signals if is_last else [row[:] for row in layers[position + 1]["feedback"]]
        squared = step_layer(layer, upstream, downstream, supervised and is_last, dt, eta, eta_backward)
    return squared / (len(inputs) * len(layers[-1]["weights"]))
