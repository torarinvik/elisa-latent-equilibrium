#if defined(__METAL_VERSION__)
#include <metal_stdlib>
using namespace metal;
#define KERNEL kernel
#define DEVICE device
#define BUFFER(slot) [[buffer(slot)]]
#define ARGUMENTS(type) constant type &call [[buffer(2)]]
#define THREAD_ARGUMENT , unsigned int index [[thread_position_in_grid]]
#define THREAD_INDEX
#else
#define KERNEL __global__
#define DEVICE
#define BUFFER(slot)
#define ARGUMENTS(type) type call
#define THREAD_ARGUMENT
#define THREAD_INDEX const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
#endif

KERNEL void forward(DEVICE float *state BUFFER(0),
                    DEVICE float *chunk BUFFER(1),
                    ARGUMENTS(Dispatch) THREAD_ARGUMENT) {
    THREAD_INDEX
    const LayerLayout layer = call.layer;
    if (index >= call.batch * layer.outputs) return;
    const unsigned int sample = index / layer.outputs;
    const unsigned int output = index % layer.outputs;
    const DEVICE float *inputs = call.external_input ? chunk : state;
    const unsigned int row = call.input + sample * layer.inputs;
    const unsigned int weights = layer.weights + output * layer.inputs;
    float drive = state[layer.bias + output];
    for (unsigned int feature = 0; feature < layer.inputs; ++feature)
        drive += state[weights + feature] * inputs[row + feature];

    const float soma = state[layer.soma + index];
    const float membrane_slope = (drive - soma) / call.tau_m;
    const float rate = soma + call.tau_r * membrane_slope;
    state[layer.soma + index] = soma + call.dt * membrane_slope;
    state[layer.rates + index] = rate;

    const DEVICE float *signals = call.external_signal ? chunk : state;
    float signal = signals[call.signal + index];
    if (call.supervised) {
        signal -= rate;
        chunk[call.squares + index] = signal * signal;
    }
    const float error = state[layer.error_state + index];
    const float error_slope = (signal - error) / call.tau_r;
    state[layer.error_state + index] = error + call.dt * error_slope;
    state[layer.errors + index] = error + call.tau_m * error_slope;
    if (call.recording) chunk[call.capture + index] = rate;
}

KERNEL void feedback(DEVICE float *state BUFFER(0),
                     ARGUMENTS(Dispatch) THREAD_ARGUMENT) {
    THREAD_INDEX
    const LayerLayout layer = call.layer;
    if (index >= call.batch * layer.inputs) return;
    const unsigned int sample = index / layer.inputs;
    const unsigned int feature = index % layer.inputs;
    float total = 0;
    for (unsigned int output = 0; output < layer.outputs; ++output)
        total += state[layer.weights + output * layer.inputs + feature]
                 * state[layer.errors + sample * layer.outputs + output];
    state[layer.feedback + index] = total;
}

KERNEL void learn(DEVICE float *state BUFFER(0),
                  DEVICE float *chunk BUFFER(1),
                  ARGUMENTS(Dispatch) THREAD_ARGUMENT) {
    THREAD_INDEX
    const LayerLayout layer = call.layer;
    const unsigned int weight_count = layer.inputs * layer.outputs;
    if (index >= weight_count + layer.outputs) return;
    const DEVICE float *inputs = call.external_input ? chunk : state;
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

KERNEL void reduce_loss(DEVICE float *chunk BUFFER(1),
                        ARGUMENTS(LossReduction)) {
    float total = 0;
    for (unsigned int index = 0; index < call.count; ++index)
        total += chunk[call.squares + index];
    chunk[call.loss] = total / (float(call.count) * float(call.steps));
}
