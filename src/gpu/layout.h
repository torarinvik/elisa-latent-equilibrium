// The host and device use the same 32-bit scalar layout.

// The offset of a part a layer does not have.
#define ABSENT 0xFFFFFFFFu

// The activations, numbered as the CPU backend numbers them.
#define HYPERBOLIC_TANGENT 1u
#define LOGISTIC 2u
#define RECTIFIER 3u
#define SOFTMAX 4u

struct LayerLayout {
    unsigned int inputs, outputs;
    unsigned int weights, bias, soma, error_state, rates, errors, feedback;
    unsigned int activation;
    // One time constant per neuron, or ABSENT to use the call's.
    unsigned int tau_m, tau_r;
    // Weights that carry errors to the inputs, inputs as rows, or ABSENT to use the transposed weights.
    unsigned int backward;
    // What learning the backward weights keeps: each error's last slope, the errors with their
    // second difference scaled out by each time constant, and the pull on each input.
    unsigned int error_slope, corrected_m, corrected_r, pull;
};

struct Dispatch {
    LayerLayout layer;
    unsigned int batch, input, signal, squares, capture;
    unsigned int external_input, external_signal, supervised, recording;
    float dt, tau_m, tau_r, eta, eta_backward;
};

struct LossReduction {
    unsigned int squares, loss, count, steps;
};
