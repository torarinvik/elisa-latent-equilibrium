// The host and device use the same 32-bit scalar layout.
struct LayerLayout {
    unsigned int inputs, outputs;
    unsigned int weights, bias, soma, error_state, rates, errors, feedback;
};

struct Dispatch {
    LayerLayout layer;
    unsigned int batch, input, signal, squares, capture;
    unsigned int external_input, external_signal, supervised, recording;
    float dt, tau_m, tau_r, eta;
};

struct LossReduction {
    unsigned int squares, loss, count, steps;
};
