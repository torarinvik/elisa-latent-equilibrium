// CUDA host. The kernels are written in Elisa (`cuda_kernels.elisa`) and
// arrive as PTX text, which the CUDA driver compiles for the device in use.
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <vector>

#include "layout.h"

// A device allocation that only ever grows.
template <class Element>
struct DeviceBuffer {
    Element *data{};
    size_t count{};

    ~DeviceBuffer() {
        if (data) cudaFree(data);
    }

    cudaError_t reserve(size_t needed) {
        if (needed <= count) return cudaSuccess;
        Element *replacement = nullptr;
        const auto status = cudaMalloc(&replacement, sizeof(Element) * needed);
        if (status != cudaSuccess) return status;
        if (data) cudaFree(data);
        data = replacement;
        count = needed;
        return cudaSuccess;
    }

    size_t bytes() const { return sizeof(Element) * count; }
};

// The kernels of `cuda_kernels.elisa`, loaded from its PTX.
struct Kernels {
    CUmodule module{};
    CUfunction train_chunk{}, advance_layer{}, learn_bias{}, add_squares{};

    ~Kernels() {
        if (module) cuModuleUnload(module);
    }

    CUresult load(const char *ptx) {
        auto status = cuModuleLoadData(&module, ptx);
        if (status == CUDA_SUCCESS) status = cuModuleGetFunction(&train_chunk, module, "train_chunk");
        if (status == CUDA_SUCCESS) status = cuModuleGetFunction(&advance_layer, module, "advance_layer");
        if (status == CUDA_SUCCESS) status = cuModuleGetFunction(&learn_bias, module, "learn_bias");
        if (status == CUDA_SUCCESS) status = cuModuleGetFunction(&add_squares, module, "add_squares");
        return status;
    }
};

struct CudaTraining {
    cudaStream_t stream{};
    cudaEvent_t start{}, end{};
    cublasHandle_t matrices{};
    unsigned resident_blocks{};
    Kernels kernels;
    DeviceBuffer<float> state, chunk, sums, squares;
    DeviceBuffer<LayerLayout> layouts;
    // `losses[0]` is a chunk's summed squared error. The rest are per-thread shares.
    DeviceBuffer<double> losses;
    // The grid-wide barrier's arrival counter, zeroed before each launch.
    DeviceBuffer<long long> arrivals;

    ~CudaTraining() {
        if (stream) cudaStreamSynchronize(stream);
        if (matrices) cublasDestroy(matrices);
        if (start) cudaEventDestroy(start);
        if (end) cudaEventDestroy(end);
        if (stream) cudaStreamDestroy(stream);
    }
};

constexpr unsigned chunk_threads = 256;  // threads per block of `train_chunk`
constexpr unsigned group = 128;          // threads per block of the other kernels

static int report(cudaError_t status, char *message) {
    std::snprintf(message, 1024, "%s", cudaGetErrorString(status));
    return 0;
}

static unsigned groups(unsigned count) { return (count - 1) / group + 1; }

// Driver calls report their own status type. The message is written here,
// and callers pass on a generic runtime error.
static cudaError_t driver_status(CUresult status, char *message) {
    if (status == CUDA_SUCCESS) return cudaSuccess;
    const char *text = nullptr;
    cuGetErrorString(status, &text);
    std::snprintf(message, 1024, "CUDA driver: %s", text ? text : "unknown error");
    return cudaErrorUnknown;
}

// Starts `kernel` on the trainer's stream with one-dimensional blocks.
static cudaError_t launch(CudaTraining *trainer, CUfunction kernel, unsigned blocks,
                          unsigned threads, void **arguments, char *message) {
    return driver_status(cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0,
                                        trainer->stream, arguments, nullptr), message);
}

// The widest grid `train_chunk` may use. Its blocks must all run at once, and
// the grid-wide barrier grows too costly beyond one block per multiprocessor.
static cudaError_t resident_block_limit(unsigned *limit) {
    int device = 0;
    cudaDeviceProp properties{};
    auto status = cudaGetDevice(&device);
    if (status == cudaSuccess) status = cudaGetDeviceProperties(&properties, device);
    if (status == cudaSuccess) *limit = static_cast<unsigned>(properties.multiProcessorCount);
    return status;
}

extern "C" void *elisa_gpu_create(const char *kernel_ptx, const float *initial_state,
                                   unsigned count, char *message) {
    auto trainer = new CudaTraining;
    message[0] = 0;
    cudaError_t status = cudaStreamCreateWithFlags(&trainer->stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = driver_status(trainer->kernels.load(kernel_ptx), message);
    if (status == cudaSuccess) status = trainer->arrivals.reserve(1);
    if (status == cudaSuccess) status = cudaEventCreate(&trainer->start);
    if (status == cudaSuccess) status = cudaEventCreate(&trainer->end);
    if (status == cudaSuccess) status = resident_block_limit(&trainer->resident_blocks);
    if (status == cudaSuccess) status = trainer->state.reserve(count);
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(trainer->state.data, initial_state, sizeof(float) * count,
                                 cudaMemcpyHostToDevice, trainer->stream);
    if (status == cudaSuccess) status = cudaStreamSynchronize(trainer->stream);
    if (status == cudaSuccess && (cublasCreate(&trainer->matrices) != CUBLAS_STATUS_SUCCESS ||
                                  cublasSetStream(trainer->matrices, trainer->stream) != CUBLAS_STATUS_SUCCESS))
        status = cudaErrorInitializationError;
    if (status != cudaSuccess) {
        if (!message[0]) report(status, message);
        delete trainer;
        return nullptr;
    }
    return trainer;
}

extern "C" void elisa_gpu_destroy(void *handle) {
    delete static_cast<CudaTraining *>(handle);
}

extern "C" int elisa_gpu_read(void *handle, float *destination, unsigned count, char *message) {
    auto trainer = static_cast<CudaTraining *>(handle);
    const auto status = cudaMemcpy(destination, trainer->state.data, sizeof(float) * count,
                                   cudaMemcpyDeviceToHost);
    return status == cudaSuccess ? 1 : report(status, message);
}

// Everything a kernel needs to find one chunk's data and settings.
struct ChunkPlan {
    unsigned int layer_count, batch, steps;
    unsigned int input_stride, signal_offset, signal_stride;
    unsigned int capture_offset, capture_stride, record_layer, supervised;
    float dt, tau_m, tau_r, eta;
};

// One layer's work for one step, as `Training::dispatch_for` builds it on the device.
static Dispatch dispatch_for(const LayerLayout *layers, ChunkPlan plan, unsigned index, unsigned step) {
    const bool first = index == 0;
    const bool last = index + 1 == plan.layer_count;
    return Dispatch{
        layers[index], plan.batch,
        first ? step * plan.input_stride : layers[index - 1].rates,
        last ? plan.signal_offset + step * plan.signal_stride : layers[index + 1].feedback,
        0, plan.capture_offset + step * plan.capture_stride,
        first, last, last && plan.supervised, index == plan.record_layer,
        plan.dt, plan.tau_m, plan.tau_r, plan.eta,
    };
}

// The most elements any single task of a step has to cover.
static size_t widest_task(const LayerLayout *layers, const ChunkPlan &plan) {
    size_t widest = 0;
    for (unsigned index = 0; index < plan.layer_count; ++index) {
        const size_t inputs = layers[index].inputs, outputs = layers[index].outputs;
        widest = std::max({widest, plan.batch * outputs, plan.batch * inputs, outputs * (inputs + 1)});
    }
    return widest;
}

// The multiply-accumulate count of the largest layer's forward pass.
static size_t largest_product(const LayerLayout *layers, const ChunkPlan &plan) {
    size_t largest = 0;
    for (unsigned index = 0; index < plan.layer_count; ++index)
        largest = std::max(largest, size_t(plan.batch) * layers[index].inputs * layers[index].outputs);
    return largest;
}

// Runs the whole chunk in one cooperative launch.
static cudaError_t run_resident(CudaTraining *trainer, const LayerLayout *layers, ChunkPlan plan,
                                char *message) {
    // About half an element per thread keeps each stage short without idle blocks.
    const size_t wanted = (widest_task(layers, plan) - 1) / (chunk_threads / 2) + 1;
    const auto blocks = static_cast<unsigned>(std::min<size_t>(wanted, trainer->resident_blocks));
    auto status = trainer->losses.reserve(size_t(blocks) * chunk_threads);
    if (status == cudaSuccess)
        status = cudaMemsetAsync(trainer->arrivals.data, 0, sizeof(long long), trainer->stream);
    if (status != cudaSuccess) return status;
    void *arguments[] = {&trainer->state.data, &trainer->chunk.data, &trainer->layouts.data,
                         &plan, &trainer->losses.data, &trainer->arrivals.data};
    // A cooperative launch guarantees that every block is resident at once.
    return driver_status(cuLaunchCooperativeKernel(trainer->kernels.train_chunk, blocks, 1, 1,
                                                   chunk_threads, 1, 1, 0, trainer->stream, arguments),
                         message);
}

struct PhaseEvents {
    std::vector<cudaEvent_t> events;

    ~PhaseEvents() {
        for (auto event : events)
            if (event) cudaEventDestroy(event);
    }

    cudaError_t create(size_t count) {
        events.resize(count);
        for (auto &event : events) {
            const auto status = cudaEventCreate(&event);
            if (status != cudaSuccess) return status;
        }
        return cudaSuccess;
    }
};

/*
Runs each layer's forward pass, feedback and parameter update as matrix
multiplies. Row-major `(rows, columns)` buffers are passed to cuBLAS as
their column-major transposes, so weights are an `inputs x outputs` matrix
and per-sample buffers have one sample per column.
*/
static cudaError_t run_matrices(CudaTraining *trainer, const LayerLayout *layers, ChunkPlan plan,
                                double *phase_seconds, char *message) {
    const float one = 1, zero = 0, rate = plan.eta / float(plan.batch);
    const bool learning = plan.eta != 0;
    const unsigned phase_count = learning ? 3 : 2;
    float *state = trainer->state.data, *chunk = trainer->chunk.data;
    size_t widest_output = 0;
    for (unsigned index = 0; index < plan.layer_count; ++index)
        widest_output = std::max<size_t>(widest_output, layers[index].outputs);
    auto status = trainer->sums.reserve(plan.batch * widest_output);
    if (status == cudaSuccess) status = trainer->squares.reserve(plan.signal_stride);
    if (status == cudaSuccess) status = trainer->losses.reserve(1 + chunk_threads);
    if (status == cudaSuccess)
        status = cudaMemsetAsync(trainer->losses.data, 0, sizeof(double), trainer->stream);
    PhaseEvents phases;
    if (status == cudaSuccess && phase_seconds)
        status = phases.create(size_t(plan.layer_count) * phase_count * 2);
    if (status != cudaSuccess) return status;

    bool multiplied = true;
    double *total = trainer->losses.data, *shares = trainer->losses.data + 1;
    for (unsigned step = 0; step < plan.steps && status == cudaSuccess; ++step) {
        for (unsigned index = 0; index < plan.layer_count && status == cudaSuccess; ++index) {
            Dispatch call = dispatch_for(layers, plan, index, step);
            const LayerLayout layer = call.layer;
            const int inputs = int(layer.inputs), outputs = int(layer.outputs), batch = int(plan.batch);
            const float *presynaptic = (call.external_input ? chunk : state) + call.input;
            const unsigned first_event = index * phase_count * 2;
            auto mark = [&](unsigned offset) {
                if (phase_seconds && step == 0)
                    cudaEventRecord(phases.events[first_event + offset], trainer->stream);
            };
            mark(0);
            multiplied &= cublasSgemm(trainer->matrices, CUBLAS_OP_T, CUBLAS_OP_N, outputs, batch, inputs,
                                      &one, state + layer.weights, inputs, presynaptic, inputs,
                                      &zero, trainer->sums.data, outputs) == CUBLAS_STATUS_SUCCESS;
            void *advance[] = {&state, &chunk, &trainer->sums.data, &trainer->squares.data, &call};
            status = launch(trainer, trainer->kernels.advance_layer,
                            groups(plan.batch * layer.outputs), group, advance, message);
            mark(1);
            mark(2);
            multiplied &= cublasSgemm(trainer->matrices, CUBLAS_OP_N, CUBLAS_OP_N, inputs, batch, outputs,
                                      &one, state + layer.weights, inputs, state + layer.errors, outputs,
                                      &zero, state + layer.feedback, inputs) == CUBLAS_STATUS_SUCCESS;
            mark(3);
            if (!learning || status != cudaSuccess) continue;
            mark(4);
            // Biases update first: they read the same errors and are independent of weights.
            void *bias[] = {&state, &chunk, &call};
            status = launch(trainer, trainer->kernels.learn_bias, groups(layer.outputs), group, bias, message);
            multiplied &= cublasSgemm(trainer->matrices, CUBLAS_OP_N, CUBLAS_OP_T, inputs, outputs, batch,
                                      &rate, presynaptic, inputs, state + layer.errors, outputs,
                                      &one, state + layer.weights, inputs) == CUBLAS_STATUS_SUCCESS;
            mark(5);
        }
        if (plan.supervised && status == cudaSuccess) {
            void *squares[] = {&trainer->squares.data, &plan.signal_stride, &total, &shares};
            status = launch(trainer, trainer->kernels.add_squares, 1, chunk_threads, squares, message);
        }
    }
    if (status != cudaSuccess) return status;
    if (!multiplied) return cudaErrorUnknown;
    status = cudaStreamSynchronize(trainer->stream);
    for (unsigned index = 0; phase_seconds && status == cudaSuccess && index < plan.layer_count; ++index) {
        for (unsigned phase = 0; phase < phase_count && status == cudaSuccess; ++phase) {
            const unsigned event = (index * phase_count + phase) * 2;
            float duration = 0;
            status = cudaEventElapsedTime(&duration, phases.events[event], phases.events[event + 1]);
            phase_seconds[phase] += duration / 1000.;
        }
    }
    return status;
}

extern "C" int elisa_gpu_run(void *handle, const LayerLayout *layers, unsigned layer_count,
                             const float *inputs, const float *signals, unsigned batch,
                             unsigned steps, unsigned record_layer, unsigned supervised,
                             float dt, float tau_m, float tau_r, float eta,
                             float *loss, float *trajectory, double *gpu_seconds,
                             unsigned long long *memory_bytes, double *phase_seconds, char *message) {
    auto trainer = static_cast<CudaTraining *>(handle);
    message[0] = 0;
    auto fail_run = [&](cudaError_t status) {
        cudaStreamSynchronize(trainer->stream);
        return message[0] ? 0 : report(status, message);
    };
    ChunkPlan plan{};
    plan.layer_count = layer_count, plan.batch = batch, plan.steps = steps;
    plan.input_stride = batch * layers[0].inputs;
    plan.signal_stride = batch * layers[layer_count - 1].outputs;
    plan.signal_offset = steps * plan.input_stride;
    plan.capture_offset = plan.signal_offset + steps * plan.signal_stride;
    plan.capture_stride = record_layer < layer_count ? batch * layers[record_layer].outputs : 0;
    plan.record_layer = record_layer, plan.supervised = supervised;
    plan.dt = dt, plan.tau_m = tau_m, plan.tau_r = tau_r, plan.eta = eta;

    auto status = trainer->chunk.reserve(plan.capture_offset + size_t(steps) * plan.capture_stride);
    if (status == cudaSuccess) status = trainer->layouts.reserve(layer_count);
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(trainer->layouts.data, layers, sizeof(LayerLayout) * layer_count,
                                 cudaMemcpyHostToDevice, trainer->stream);
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(trainer->chunk.data, inputs, sizeof(float) * plan.signal_offset,
                                 cudaMemcpyHostToDevice, trainer->stream);
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(trainer->chunk.data + plan.signal_offset, signals,
                                 sizeof(float) * steps * plan.signal_stride,
                                 cudaMemcpyHostToDevice, trainer->stream);
    if (status == cudaSuccess) status = cudaEventRecord(trainer->start, trainer->stream);
    if (status != cudaSuccess) return fail_run(status);

    // Matrix multiplies win once a layer's forward pass reaches about a million
    // multiply-accumulates. Phase timing needs separate launches, which only
    // the matrix path has.
    constexpr size_t matrix_threshold = size_t(1) << 20;
    const bool matrices = phase_seconds || largest_product(layers, plan) >= matrix_threshold;
    status = matrices ? run_matrices(trainer, layers, plan, phase_seconds, message)
                      : run_resident(trainer, layers, plan, message);
    if (status == cudaSuccess) status = cudaGetLastError();
    if (status == cudaSuccess) status = cudaEventRecord(trainer->end, trainer->stream);
    if (status == cudaSuccess) status = cudaEventSynchronize(trainer->end);
    if (status != cudaSuccess) return fail_run(status);
    float milliseconds = 0;
    status = cudaEventElapsedTime(&milliseconds, trainer->start, trainer->end);
    if (status != cudaSuccess) return fail_run(status);
    if (supervised) {
        double squared_error = 0;
        status = cudaMemcpy(&squared_error, trainer->losses.data, sizeof(double), cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) return fail_run(status);
        *loss = static_cast<float>(squared_error / (double(plan.signal_stride) * double(steps)));
    }
    if (plan.capture_stride) {
        status = cudaMemcpy(trajectory, trainer->chunk.data + plan.capture_offset,
                            sizeof(float) * steps * plan.capture_stride, cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) return fail_run(status);
    }
    *gpu_seconds = milliseconds / 1000.;
    *memory_bytes = trainer->state.bytes() + trainer->chunk.bytes() + trainer->sums.bytes() +
                    trainer->squares.bytes() + trainer->layouts.bytes() + trainer->losses.bytes() +
                    trainer->arrivals.bytes();
    return 1;
}
