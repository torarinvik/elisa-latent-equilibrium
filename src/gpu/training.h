// Metal training kernels and the per-element math they share.
#include <metal_stdlib>
using namespace metal;

// `every`'s call, which describes the first network, moved to network `network`.
static inline unsigned int moved(unsigned int part, unsigned int offset) {
    return part != ABSENT ? part + offset : ABSENT;
}

static inline Dispatch for_network(PopulationDispatch every, unsigned int network) {
    Dispatch call = every.call;
    if (network == 0) return call;
    const unsigned int offset = network * every.strides.state;
    call.layer.weights += offset;
    call.layer.bias += offset;
    call.layer.soma += offset;
    call.layer.error_state += offset;
    call.layer.rates += offset;
    call.layer.errors += offset;
    call.layer.feedback += offset;
    call.layer.tau_m = moved(call.layer.tau_m, offset);
    call.layer.tau_r = moved(call.layer.tau_r, offset);
    call.layer.backward = moved(call.layer.backward, offset);
    call.layer.error_slope = moved(call.layer.error_slope, offset);
    call.layer.corrected_m = moved(call.layer.corrected_m, offset);
    call.layer.corrected_r = moved(call.layer.corrected_r, offset);
    call.layer.pull = moved(call.layer.pull, offset);
    call.layer.alignment.aligned = moved(call.layer.alignment.aligned, offset);
    call.layer.alignment.rate_change = moved(call.layer.alignment.rate_change, offset);
    call.layer.alignment.input_noise = moved(call.layer.alignment.input_noise, offset);
    call.input += network * every.strides.input;
    call.signal += network * every.strides.signal;
    call.squares += network * every.strides.squares;
    call.capture += network * every.strides.capture;
    return call;
}

static inline float rate_of(unsigned int activation, float potential) {
    if (activation == HYPERBOLIC_TANGENT) return tanh(potential);
    if (activation == LOGISTIC) return 1.0f / (1.0f + exp(-potential));
    if (activation == RECTIFIER) return potential > 0.0f ? potential : 0.0f;
    if (activation == LEAKY_RECTIFIER) return potential > 0.0f ? potential : LEAK * potential;
    if (activation == EXPONENTIAL_LINEAR) return potential > 0.0f ? potential : exp(potential) - 1.0f;
    // e is only raised to a nonpositive power, which cannot overflow.
    if (activation == SOFTPLUS) return fmax(potential, 0.0f) + log(1.0f + exp(-fabs(potential)));
    return potential;
}

// The slope of the activation at a neuron, found from its rate. A softmax layer is trained
// on the difference between target and rate, which already is its gradient, so its slope is one.
static inline float slope_of(unsigned int activation, float rate) {
    if (activation == HYPERBOLIC_TANGENT) return 1.0f - rate * rate;
    if (activation == LOGISTIC) return rate * (1.0f - rate);
    if (activation == RECTIFIER) return rate > 0.0f ? 1.0f : 0.0f;
    if (activation == LEAKY_RECTIFIER) return rate > 0.0f ? 1.0f : LEAK;
    if (activation == EXPONENTIAL_LINEAR) return rate > 0.0f ? 1.0f : rate + 1.0f;
    if (activation == SOFTPLUS) return 1.0f - exp(-rate);
    return 1.0f;
}

// A neuron's own time constant, or the call's where the layer names none.
static inline float time_of(const device float *state, unsigned int per_neuron,
                            unsigned int output, float shared) {
    return per_neuron != ABSENT ? state[per_neuron + output] : shared;
}

static inline bool learns_backward(Dispatch call) {
    return call.layer.backward != ABSENT && call.eta_backward != 0.0f;
}

// Phaseless Alignment Learning: whether the backward weights learn against the aligned weights
// instead of the forward weights, and whether the aligned weights learn, which needs noisy inputs.
static inline bool reads_aligned(Dispatch call) {
    return call.layer.backward != ABSENT && call.alignment.scale != 0.0f;
}

static inline bool learns_aligned(Dispatch call) {
    return reads_aligned(call) && call.alignment.rate != 0.0f && !call.external_input;
}

// The hash `noise.elisa` draws noise with: a bijective mix of 32 bits.
static inline unsigned int mix_bits(unsigned int value) {
    value = (value ^ (value >> 16)) * 0x7FEB352Du;
    value = (value ^ (value >> 15)) * 0x846CA68Bu;
    return value ^ (value >> 16);
}

// The noise of element `index` of stream `key`: an odd count below 2^24 in size, scaled.
static inline float noise_value(unsigned int key, unsigned int index, float scale) {
    const unsigned int bits = mix_bits(key ^ mix_bits(index + 0x9E3779B9u));
    return float(int((bits >> 7) | 1u) - 16777216) * scale;
}

// Moves one error potential toward `instantaneous`. Where the backward weights learn, first
// records the potential with its second difference scaled out by each time constant.
static inline void advance_error(device float *state, Dispatch call, unsigned int index,
                                 float instantaneous) {
    const LayerLayout layer = call.layer;
    const unsigned int output = index % layer.outputs;
    const float tau_m = time_of(state, layer.tau_m, output, call.tau_m);
    const float tau_r = time_of(state, layer.tau_r, output, call.tau_r);
    const float error = state[layer.error_state + index];
    const float slope = (instantaneous - error) / tau_r;
    if (learns_backward(call)) {
        const float curvature = (slope - state[layer.error_slope + index]) / call.dt;
        state[layer.corrected_m + index] = error - tau_m * tau_m * curvature;
        state[layer.corrected_r + index] = error - tau_r * tau_r * curvature;
        state[layer.error_slope + index] = slope;
    }
    state[layer.error_state + index] = error + call.dt * slope;
    state[layer.errors + index] = error + tau_m * slope;
}

// Moves one neuron's error from its rate and incoming signal, and records the rate.
// `slope_rate` is the rate the activation's slope is taken at. Returns the squared
// distance from the target, or zero for a layer driven by error signals.
static inline float advance_signal(device float *state, device float *chunk, Dispatch call,
                                   unsigned int index, float rate, float slope_rate) {
    const device float *signals = call.external_signal ? chunk : state;
    float signal = signals[call.signal + index];
    float square = 0;
    if (call.supervised) {
        signal -= rate;
        square = signal * signal;
    }
    advance_error(state, call, index, slope_of(call.layer.activation, slope_rate) * signal);
    if (call.recording) chunk[call.capture + index] = rate;
    return square;
}

// Advances one neuron's soma and error traces from its summed input, joined by its noise where
// the layer's neurons receive noise. A layer driven by error signals takes its slope from the
// rate of the step before; one trained on targets, from its new rate. A softmax layer only
// stores its potential, for `settle` to finish.
static inline float advance_neuron(device float *state, device float *chunk,
                             Dispatch call, unsigned int index, float input) {
    const LayerLayout layer = call.layer;
    const unsigned int output = index % layer.outputs;
    const float tau_m = time_of(state, layer.tau_m, output, call.tau_m);
    const float tau_r = time_of(state, layer.tau_r, output, call.tau_r);
    const float drive = call.alignment.noisy
        ? input + noise_value(call.alignment.key, index, call.alignment.scale) : input;
    const float soma = state[layer.soma + index];
    const float membrane_slope = (drive - soma) / tau_m;
    const float potential = soma + tau_r * membrane_slope;
    const float earlier_rate = state[layer.rates + index];
    state[layer.soma + index] = soma + call.dt * membrane_slope;
    if (layer.activation == SOFTMAX) {
        state[layer.rates + index] = potential;
        if (learns_aligned(call)) state[layer.alignment.rate_change + index] = earlier_rate;
        return 0;
    }
    const float rate = rate_of(layer.activation, potential);
    state[layer.rates + index] = rate;
    if (learns_aligned(call)) state[layer.alignment.rate_change + index] = rate - earlier_rate;
    return advance_signal(state, chunk, call, index, rate, call.supervised ? rate : earlier_rate);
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

// Turns one sample's potentials into rates that sum to one, then moves its errors.
static inline void settle_sample(device float *state, device float *chunk, Dispatch call,
                                 unsigned int sample) {
    const LayerLayout layer = call.layer;
    const unsigned int first = layer.rates + sample * layer.outputs;
    float highest = state[first];
    for (unsigned int output = 0; output < layer.outputs; ++output)
        highest = max(highest, state[first + output]);
    float total = 0;
    for (unsigned int output = 0; output < layer.outputs; ++output) {
        // Each power is of a distance below the highest potential, which cannot overflow.
        const float power = exp(state[first + output] - highest);
        state[first + output] = power;
        total += power;
    }
    const float factor = 1.0f / total;
    for (unsigned int output = 0; output < layer.outputs; ++output) {
        const unsigned int index = sample * layer.outputs + output;
        const float rate = state[first + output] * factor;
        state[first + output] = rate;
        // `advance_neuron` kept the rate of the step before here.
        if (learns_aligned(call))
            state[layer.alignment.rate_change + index] = rate - state[layer.alignment.rate_change + index];
        const float square = advance_signal(state, chunk, call, index, rate, rate);
        if (call.supervised) chunk[call.squares + index] = square;
    }
}

// Element `index` is one (sample, input) pair of the layer.
static inline void feedback_element(device float *state, Dispatch call, unsigned int index) {
    const LayerLayout layer = call.layer;
    const unsigned int sample = index / layer.inputs;
    const unsigned int feature = index % layer.inputs;
    const unsigned int row = sample * layer.outputs;
    float total = 0;
    if (layer.backward != ABSENT) {
        for (unsigned int output = 0; output < layer.outputs; ++output)
            total += state[layer.backward + feature * layer.outputs + output]
                     * state[layer.errors + row + output];
    } else {
        for (unsigned int output = 0; output < layer.outputs; ++output)
            total += state[layer.weights + output * layer.inputs + feature]
                     * state[layer.errors + row + output];
    }
    state[layer.feedback + index] = total;
    if (learns_aligned(call))
        state[layer.alignment.input_noise + index] =
            noise_value(call.alignment.input_key, index, call.alignment.scale);
    if (!learns_backward(call)) return;
    // The error the forward weights imply less the error the backward weights carry. With
    // Phaseless Alignment Learning the aligned weights say what the forward weights imply.
    float implied = 0;
    if (reads_aligned(call)) {
        for (unsigned int output = 0; output < layer.outputs; ++output)
            implied += state[layer.alignment.aligned + feature * layer.outputs + output]
                       * state[layer.corrected_r + row + output];
    } else {
        for (unsigned int output = 0; output < layer.outputs; ++output)
            implied += state[layer.weights + output * layer.inputs + feature]
                       * state[layer.corrected_r + row + output];
    }
    float carried = 0;
    for (unsigned int output = 0; output < layer.outputs; ++output)
        carried += state[layer.backward + feature * layer.outputs + output]
                   * state[layer.corrected_m + row + output];
    state[layer.pull + index] = implied - carried;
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
        state[layer.weights + index] = state[layer.weights + index] * call.weight_keep
                                       + call.eta * gradient / float(call.batch);
    } else {
        const unsigned int output = index - weight_count;
        for (unsigned int sample = 0; sample < call.batch; ++sample)
            gradient += state[layer.errors + sample * layer.outputs + output];
        state[layer.bias + output] += call.eta * gradient / float(call.batch);
    }
}

// Element `index` is one backward weight, from one output to one input, and its aligned weight.
// The aligned weight moves toward the batch's correlation of its input's noise with its output's
// rate change, less its decay.
static inline void learn_backward_element(device float *state, Dispatch call, unsigned int index) {
    const LayerLayout layer = call.layer;
    const unsigned int feature = index / layer.outputs;
    const unsigned int output = index % layer.outputs;
    if (learns_backward(call)) {
        float gradient = 0;
        for (unsigned int sample = 0; sample < call.batch; ++sample)
            gradient += state[layer.pull + sample * layer.inputs + feature]
                        * state[layer.corrected_m + sample * layer.outputs + output];
        state[layer.backward + index] += call.eta_backward * gradient / float(call.batch);
    }
    if (learns_aligned(call)) {
        float correlation = 0;
        for (unsigned int sample = 0; sample < call.batch; ++sample)
            correlation += state[layer.alignment.rate_change + sample * layer.outputs + output]
                           * state[layer.alignment.input_noise + sample * layer.inputs + feature];
        const float aligned = state[layer.alignment.aligned + index];
        state[layer.alignment.aligned + index] =
            aligned + call.alignment.rate * (correlation / float(call.batch) - call.alignment.decay * aligned);
    }
}

// Each function below runs one thread of a segment. A segment covers every network of the
// population: a thread's index counts through the first network's elements, then the
// second's, and so on.

static inline void forward_thread(device float *state, device float *chunk,
                                  PopulationDispatch every, unsigned int index) {
    const unsigned int count = every.call.batch * every.call.layer.outputs;
    const Dispatch call = for_network(every, index / count);
    const float square = forward_element(state, chunk, call, index % count);
    if (call.supervised && call.layer.activation != SOFTMAX) chunk[call.squares + index % count] = square;
}

static inline void settle_thread(device float *state, device float *chunk,
                                 PopulationDispatch every, unsigned int index) {
    const unsigned int count = every.call.batch;
    settle_sample(state, chunk, for_network(every, index / count), index % count);
}

static inline void feedback_thread(device float *state, PopulationDispatch every, unsigned int index) {
    const unsigned int count = every.call.batch * every.call.layer.inputs;
    feedback_element(state, for_network(every, index / count), index % count);
}

static inline void learn_thread(device float *state, device float *chunk,
                                PopulationDispatch every, unsigned int index) {
    const unsigned int count = every.call.layer.outputs * (every.call.layer.inputs + 1);
    learn_element(state, chunk, for_network(every, index / count), index % count);
}

static inline void learn_backward_thread(device float *state, PopulationDispatch every,
                                         unsigned int index) {
    const unsigned int count = every.call.layer.inputs * every.call.layer.outputs;
    learn_backward_element(state, for_network(every, index / count), index % count);
}

// Thread `network` sums that network's values.
static inline void reduce_thread(device float *chunk, LossReduction call, unsigned int network) {
    float total = 0;
    for (unsigned int index = 0; index < call.count; ++index)
        total += chunk[call.squares + network * call.square_stride + index];
    chunk[call.loss + network * call.loss_stride] = total / (float(call.count) * float(call.steps));
}

static inline void run_thread(device float *state, device float *chunk, unsigned int kind,
                              PopulationDispatch every, LossReduction reduction, unsigned int index) {
    if (kind == REDUCE_WORK) reduce_thread(chunk, reduction, index);
    else if (kind == FORWARD_WORK) forward_thread(state, chunk, every, index);
    else if (kind == SETTLE_WORK) settle_thread(state, chunk, every, index);
    else if (kind == FEEDBACK_WORK) feedback_thread(state, every, index);
    else if (kind == LEARN_WORK) learn_thread(state, chunk, every, index);
    else learn_backward_thread(state, every, index);
}

// Runs one slot of the schedule: segments that share no memory one of them writes. The
// slot's threads are dealt to its segments in turn.
kernel void mixed(device float *state [[buffer(0)]], device float *chunk [[buffer(1)]],
                  constant Slot &slot [[buffer(2)]],
                  const device Segment *segments [[buffer(3)]],
                  unsigned int index [[thread_position_in_grid]]) {
    unsigned int remaining = index;
    for (unsigned int position = slot.first; position < slot.first + slot.count; ++position) {
        const unsigned int threads = segments[position].threads;
        if (remaining < threads) {
            run_thread(state, chunk, segments[position].kind, segments[position].every,
                       segments[position].reduction, remaining);
            return;
        }
        remaining -= threads;
    }
}

// A kernel for a slot with one segment, whose settings reach it as `every`. `work` runs one
// thread, where the segment has that many.
#define SINGLE_SEGMENT_KERNEL(name, threads, work)                                               \
    kernel void name(device float *state [[buffer(0)]], device float *chunk [[buffer(1)]],       \
                     constant PopulationDispatch &every [[buffer(2)]],                           \
                     unsigned int index [[thread_position_in_grid]]) {                           \
        if (index < every.strides.count * (threads)) work;                                       \
    }

SINGLE_SEGMENT_KERNEL(forward, every.call.batch * every.call.layer.outputs,
                      forward_thread(state, chunk, every, index))
SINGLE_SEGMENT_KERNEL(feedback, every.call.batch * every.call.layer.inputs,
                      feedback_thread(state, every, index))
SINGLE_SEGMENT_KERNEL(learn, every.call.layer.outputs * (every.call.layer.inputs + 1),
                      learn_thread(state, chunk, every, index))
SINGLE_SEGMENT_KERNEL(settle, every.call.batch, settle_thread(state, chunk, every, index))
SINGLE_SEGMENT_KERNEL(learn_backward, every.call.layer.inputs * every.call.layer.outputs,
                      learn_backward_thread(state, every, index))

// The kernel for a slot whose one segment sums. Thread `network` sums that network's values.
kernel void reduce_loss(device float *chunk [[buffer(1)]], constant LossReduction &call [[buffer(2)]],
                        unsigned int network [[thread_position_in_grid]]) {
    reduce_thread(chunk, call, network);
}
