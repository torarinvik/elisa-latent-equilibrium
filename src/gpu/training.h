// Metal training kernels and the per-element math they share.
#include <metal_stdlib>
using namespace metal;

// Advances one neuron's soma and error traces from its summed input.
// Returns the squared output error, or zero for an unsupervised layer.
static inline float advance_neuron(device float *state, device float *chunk,
                             Dispatch call, unsigned int index, float drive) {
    const LayerLayout layer = call.layer;
    const float soma = state[layer.soma + index];
    const float membrane_slope = (drive - soma) / call.tau_m;
    const float rate = soma + call.tau_r * membrane_slope;
    state[layer.soma + index] = soma + call.dt * membrane_slope;
    state[layer.rates + index] = rate;

    const device float *signals = call.external_signal ? chunk : state;
    float signal = signals[call.signal + index];
    float square = 0;
    if (call.supervised) {
        signal -= rate;
        square = signal * signal;
    }
    const float error = state[layer.error_state + index];
    const float error_slope = (signal - error) / call.tau_r;
    state[layer.error_state + index] = error + call.dt * error_slope;
    state[layer.errors + index] = error + call.tau_m * error_slope;
    if (call.recording) chunk[call.capture + index] = rate;
    return square;
}

// Element `index` is one (sample, output) pair of the layer.
static inline float forward_element(device float *state, device float *chunk,
                              Dispatch call, unsigned int index) {
    const LayerLayout layer = call.layer;
    const unsigned int sample = index / layer.outputs;
    const unsigned int output = index % layer.outputs;
    const device float *inputs = call.external_input ? chunk : state;
    const unsigned int row = call.input + sample * layer.inputs;
    const unsigned int weights = layer.weights + output * layer.inputs;
    float drive = state[layer.bias + output];
    for (unsigned int feature = 0; feature < layer.inputs; ++feature)
        drive += state[weights + feature] * inputs[row + feature];
    return advance_neuron(state, chunk, call, index, drive);
}

// Element `index` is one (sample, input) pair of the layer.
static inline void feedback_element(device float *state, Dispatch call, unsigned int index) {
    const LayerLayout layer = call.layer;
    const unsigned int sample = index / layer.inputs;
    const unsigned int feature = index % layer.inputs;
    float total = 0;
    for (unsigned int output = 0; output < layer.outputs; ++output)
        total += state[layer.weights + output * layer.inputs + feature]
                 * state[layer.errors + sample * layer.outputs + output];
    state[layer.feedback + index] = total;
}

// Elements below `inputs * outputs` are weights. The rest are biases.
static inline void learn_element(device float *state, device float *chunk,
                           Dispatch call, unsigned int index) {
    const LayerLayout layer = call.layer;
    const unsigned int weight_count = layer.inputs * layer.outputs;
    const device float *inputs = call.external_input ? chunk : state;
    float gradient = 0;
    if (index < weight_count) {
        const unsigned int output = index / layer.inputs;
        const unsigned int feature = index % layer.inputs;
        for (unsigned int sample = 0; sample < call.batch; ++sample)
            gradient += state[layer.errors + sample * layer.outputs + output]
                        * inputs[call.input + sample * layer.inputs + feature];
        state[layer.weights + index] += call.eta * gradient / float(call.batch);
    } else {
        const unsigned int output = index - weight_count;
        for (unsigned int sample = 0; sample < call.batch; ++sample)
            gradient += state[layer.errors + sample * layer.outputs + output];
        state[layer.bias + output] += call.eta * gradient / float(call.batch);
    }
}

kernel void forward(device float *state [[buffer(0)]], device float *chunk [[buffer(1)]],
                    constant Dispatch &call [[buffer(2)]],
                    unsigned int index [[thread_position_in_grid]]) {
    if (index >= call.batch * call.layer.outputs) return;
    const float square = forward_element(state, chunk, call, index);
    if (call.supervised) chunk[call.squares + index] = square;
}

kernel void feedback(device float *state [[buffer(0)]],
                     constant Dispatch &call [[buffer(2)]],
                     unsigned int index [[thread_position_in_grid]]) {
    if (index >= call.batch * call.layer.inputs) return;
    feedback_element(state, call, index);
}

kernel void learn(device float *state [[buffer(0)]], device float *chunk [[buffer(1)]],
                  constant Dispatch &call [[buffer(2)]],
                  unsigned int index [[thread_position_in_grid]]) {
    if (index >= call.layer.outputs * (call.layer.inputs + 1)) return;
    learn_element(state, chunk, call, index);
}

kernel void reduce_loss(device float *chunk [[buffer(1)]],
                        constant LossReduction &call [[buffer(2)]]) {
    float total = 0;
    for (unsigned int index = 0; index < call.count; ++index)
        total += chunk[call.squares + index];
    chunk[call.loss] = total / (float(call.count) * float(call.steps));
}
