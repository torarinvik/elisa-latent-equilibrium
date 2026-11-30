#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

#include "layout.h"
#include "training.h"

struct CudaTraining {
    cudaStream_t stream{};
    cudaEvent_t start{}, end{};
    float *state{}, *chunk{};
    size_t state_bytes{}, chunk_bytes{};

    ~CudaTraining() {
        if (stream) cudaStreamSynchronize(stream);
        if (start) cudaEventDestroy(start);
        if (end) cudaEventDestroy(end);
        if (state) cudaFree(state);
        if (chunk) cudaFree(chunk);
        if (stream) cudaStreamDestroy(stream);
    }
};

static int report(cudaError_t status, char *message) {
    std::snprintf(message, 1024, "%s", cudaGetErrorString(status));
    return 0;
}

extern "C" void *elisa_gpu_create(const char *, const float *initial_state,
                                   unsigned count, char *message) {
    auto trainer = new CudaTraining;
    trainer->state_bytes = sizeof(float) * count;
    cudaError_t status = cudaStreamCreateWithFlags(&trainer->stream, cudaStreamNonBlocking);
    if (status == cudaSuccess) status = cudaEventCreate(&trainer->start);
    if (status == cudaSuccess) status = cudaEventCreate(&trainer->end);
    if (status == cudaSuccess) status = cudaMalloc(&trainer->state, trainer->state_bytes);
    if (status == cudaSuccess)
        status = cudaMemcpyAsync(trainer->state, initial_state, trainer->state_bytes,
                                 cudaMemcpyHostToDevice, trainer->stream);
    if (status == cudaSuccess) status = cudaStreamSynchronize(trainer->stream);
    if (status != cudaSuccess) {
        report(status, message);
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
    const auto status = cudaMemcpy(destination, trainer->state, sizeof(float) * count,
                                   cudaMemcpyDeviceToHost);
    return status == cudaSuccess ? 1 : report(status, message);
}

struct CudaPhases {
    std::vector<cudaEvent_t> events;

    ~CudaPhases() {
        for (auto event : events)
            if (event) cudaEventDestroy(event);
    }

    cudaError_t create(unsigned count) {
        events.resize(count);
        for (auto &event : events) {
            const auto status = cudaEventCreate(&event);
            if (status != cudaSuccess) return status;
        }
        return cudaSuccess;
    }
};

extern "C" int elisa_gpu_run(void *handle, const LayerLayout *layers, unsigned layer_count,
                             const float *inputs, const float *signals, unsigned batch,
                             unsigned steps, unsigned record_layer, unsigned supervised,
                             float dt, float tau_m, float tau_r, float eta,
                             float *loss, float *trajectory, double *gpu_seconds,
                             unsigned long long *memory_bytes, double *phase_seconds, char *message) {
    auto trainer = static_cast<CudaTraining *>(handle);
    auto fail_run = [&](cudaError_t status) {
        cudaStreamSynchronize(trainer->stream);
        return report(status, message);
    };
    const unsigned input_stride = batch * layers[0].inputs;
    const unsigned signal_stride = batch * layers[layer_count - 1].outputs;
    const unsigned signal_offset = steps * input_stride;
    const unsigned square_offset = signal_offset + steps * signal_stride;
    const unsigned loss_offset = square_offset + (supervised ? signal_stride : 0);
    const unsigned capture_offset = loss_offset + (supervised ? steps + 1 : 0);
    const unsigned capture_stride = record_layer < layer_count ? batch * layers[record_layer].outputs : 0;
    const size_t bytes = sizeof(float) * (capture_offset + steps * capture_stride);
    if (trainer->chunk_bytes < bytes) {
        float *replacement = nullptr;
        const auto status = cudaMalloc(&replacement, bytes);
        if (status != cudaSuccess) return fail_run(status);
        if (trainer->chunk) cudaFree(trainer->chunk);
        trainer->chunk = replacement;
        trainer->chunk_bytes = bytes;
    }
    auto status = cudaMemcpyAsync(trainer->chunk, inputs, sizeof(float) * signal_offset,
                                  cudaMemcpyHostToDevice, trainer->stream);
    if (status != cudaSuccess) return fail_run(status);
    status = cudaMemcpyAsync(trainer->chunk + signal_offset, signals,
                             sizeof(float) * steps * signal_stride,
                             cudaMemcpyHostToDevice, trainer->stream);
    if (status != cudaSuccess) return fail_run(status);
    CudaPhases phases;
    const unsigned phase_count = eta != 0 ? 3 : 2;
    if (phase_seconds) {
        status = phases.create(layer_count * phase_count * 2);
        if (status != cudaSuccess) return fail_run(status);
    }
    status = cudaEventRecord(trainer->start, trainer->stream);
    if (status != cudaSuccess) return fail_run(status);

    constexpr unsigned group = 128;
    auto groups = [=](unsigned count) { return (count - 1) / group + 1; };
    for (unsigned step = 0; step < steps; ++step) {
        for (unsigned index = 0; index < layer_count; ++index) {
            const LayerLayout layer = layers[index];
            const bool first = index == 0;
            const bool last = index + 1 == layer_count;
            Dispatch call{
                layer, batch,
                first ? step * input_stride : layers[index - 1].rates,
                last ? signal_offset + step * signal_stride : layers[index + 1].feedback,
                square_offset, capture_offset + step * capture_stride,
                first, last, last && supervised, index == record_layer,
                dt, tau_m, tau_r, eta,
            };
            const bool profile = phase_seconds && step == 0;
            const unsigned first_event = index * phase_count * 2;
            auto sample = [&](unsigned offset) {
                return profile ? cudaEventRecord(phases.events[first_event + offset], trainer->stream)
                               : cudaSuccess;
            };
            if ((status = sample(0)) != cudaSuccess) return fail_run(status);
            forward<<<groups(batch * layer.outputs), group, 0, trainer->stream>>>(
                trainer->state, trainer->chunk, call);
            if ((status = sample(1)) != cudaSuccess || (status = sample(2)) != cudaSuccess)
                return fail_run(status);
            feedback<<<groups(batch * layer.inputs), group, 0, trainer->stream>>>(
                trainer->state, call);
            if ((status = sample(3)) != cudaSuccess) return fail_run(status);
            if (eta != 0) {
                if ((status = sample(4)) != cudaSuccess) return fail_run(status);
                learn<<<groups(layer.outputs * (layer.inputs + 1)), group, 0, trainer->stream>>>(
                    trainer->state, trainer->chunk, call);
                if ((status = sample(5)) != cudaSuccess) return fail_run(status);
            }
        }
        if (supervised) {
            LossReduction reduction{square_offset, loss_offset + step, signal_stride, 1};
            reduce_loss<<<1, 1, 0, trainer->stream>>>(trainer->chunk, reduction);
        }
    }
    if (supervised) {
        LossReduction reduction{loss_offset, loss_offset + steps, steps, 1};
        reduce_loss<<<1, 1, 0, trainer->stream>>>(trainer->chunk, reduction);
    }
    status = cudaGetLastError();
    if (status == cudaSuccess) status = cudaEventRecord(trainer->end, trainer->stream);
    if (status == cudaSuccess) status = cudaEventSynchronize(trainer->end);
    if (status != cudaSuccess) return fail_run(status);
    float milliseconds = 0;
    status = cudaEventElapsedTime(&milliseconds, trainer->start, trainer->end);
    if (status != cudaSuccess) return fail_run(status);
    if (phase_seconds) {
        for (unsigned index = 0; index < layer_count; ++index) {
            for (unsigned phase = 0; phase < phase_count; ++phase) {
                const unsigned event = (index * phase_count + phase) * 2;
                float duration = 0;
                status = cudaEventElapsedTime(&duration, phases.events[event], phases.events[event + 1]);
                if (status != cudaSuccess) return fail_run(status);
                phase_seconds[phase] += duration / 1000.;
            }
        }
    }
    if (supervised) {
        status = cudaMemcpy(loss, trainer->chunk + loss_offset + steps, sizeof(float),
                            cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) return fail_run(status);
    }
    if (capture_stride) {
        status = cudaMemcpy(trajectory, trainer->chunk + capture_offset,
                            sizeof(float) * steps * capture_stride, cudaMemcpyDeviceToHost);
        if (status != cudaSuccess) return fail_run(status);
    }
    *gpu_seconds = milliseconds / 1000.;
    *memory_bytes = trainer->state_bytes + trainer->chunk_bytes;
    return 1;
}
