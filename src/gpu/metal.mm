#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#include "layout.h"

struct MetalTraining {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> forward, feedback, learn, reduce;
    id<MTLBuffer> state, chunk;
};

static int fail(char *message, const char *description) {
    std::snprintf(message, 1024, "%s", description ? description : "Metal failed");
    return 0;
}

extern "C" void *elisa_gpu_create(const char *source, const float *initial_state,
                                   unsigned count, char *message) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fail(message, "no Metal compute device is available");
            return nullptr;
        }
        NSError *error = nil;
        auto options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
        id<MTLLibrary> library = [device newLibraryWithSource:@(source) options:options error:&error];
        if (!library) {
            fail(message, error.localizedDescription.UTF8String);
            return nullptr;
        }
        auto trainer = new MetalTraining{};
        trainer->device = device;
        trainer->queue = [device newCommandQueue];
        auto pipeline = [&](NSString *name) {
            return [device newComputePipelineStateWithFunction:[library newFunctionWithName:name]
                                                         error:&error];
        };
        trainer->forward = pipeline(@"forward");
        trainer->feedback = pipeline(@"feedback");
        trainer->learn = pipeline(@"learn");
        trainer->reduce = pipeline(@"reduce_loss");
        trainer->state = [device newBufferWithBytes:initial_state length:sizeof(float) * count
                                            options:MTLResourceStorageModeShared];
        if (!(trainer->queue && trainer->forward && trainer->feedback && trainer->learn &&
              trainer->reduce && trainer->state)) {
            auto description = error.localizedDescription ?: @"unable to allocate Metal training resources";
            fail(message, description.UTF8String);
            delete trainer;
            return nullptr;
        }
        return trainer;
    }
}

extern "C" void elisa_gpu_destroy(void *handle) {
    delete static_cast<MetalTraining *>(handle);
}

extern "C" int elisa_gpu_read(void *handle, float *destination, unsigned count, char *) {
    auto trainer = static_cast<MetalTraining *>(handle);
    std::memcpy(destination, trainer->state.contents, sizeof(float) * count);
    return 1;
}

static void dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
                     const void *arguments, size_t argument_size, unsigned count) {
    [encoder setComputePipelineState:pipeline];
    [encoder setBytes:arguments length:argument_size atIndex:2];
    unsigned group = std::min(count, static_cast<unsigned>(pipeline.threadExecutionWidth));
    [encoder dispatchThreads:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

extern "C" int elisa_gpu_run(void *handle, const LayerLayout *layers, unsigned layer_count,
                             const float *inputs, const float *signals, unsigned batch,
                             unsigned steps, unsigned record_layer, unsigned supervised,
                             float dt, float tau_m, float tau_r, float eta,
                             float *loss, float *trajectory, double *gpu_seconds,
                             unsigned long long *memory_bytes, double *phase_seconds, char *message) {
    auto trainer = static_cast<MetalTraining *>(handle);
    @autoreleasepool {
        const unsigned input_stride = batch * layers[0].inputs;
        const unsigned signal_stride = batch * layers[layer_count - 1].outputs;
        const unsigned signal_offset = steps * input_stride;
        const unsigned square_offset = signal_offset + steps * signal_stride;
        const unsigned loss_offset = square_offset + (supervised ? signal_stride : 0);
        const unsigned capture_offset = loss_offset + (supervised ? steps + 1 : 0);
        const unsigned capture_stride = record_layer < layer_count ? batch * layers[record_layer].outputs : 0;
        const size_t chunk_bytes = sizeof(float) * (capture_offset + steps * capture_stride);
        if (trainer->chunk.length < chunk_bytes) {
            trainer->chunk = [trainer->device newBufferWithLength:chunk_bytes
                                                          options:MTLResourceStorageModeShared];
            if (!trainer->chunk) return fail(message, "unable to allocate Metal training workspace");
        }
        float *staging = static_cast<float *>(trainer->chunk.contents);
        std::memcpy(staging, inputs, sizeof(float) * signal_offset);
        std::memcpy(staging + signal_offset, signals, sizeof(float) * steps * signal_stride);

        id<MTLCommandBuffer> buffer = [trainer->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [buffer computeCommandEncoder];
        if (!encoder) return fail(message, "unable to create a Metal compute command encoder");
        [encoder setBuffer:trainer->state offset:0 atIndex:0];
        [encoder setBuffer:trainer->chunk offset:0 atIndex:1];

        std::vector<id<MTLCommandBuffer>> profiled[3];
        auto submit = [&](id<MTLComputePipelineState> pipeline, const Dispatch &call,
                          unsigned count, unsigned phase, bool profile) {
            if (!profile) {
                dispatch(encoder, pipeline, &call, sizeof(call), count);
                return;
            }
            id<MTLCommandBuffer> measured = [trainer->queue commandBuffer];
            id<MTLComputeCommandEncoder> isolated = [measured computeCommandEncoder];
            [isolated setBuffer:trainer->state offset:0 atIndex:0];
            [isolated setBuffer:trainer->chunk offset:0 atIndex:1];
            dispatch(isolated, pipeline, &call, sizeof(call), count);
            [isolated endEncoding];
            [measured commit];
            profiled[phase].push_back(measured);
        };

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
                submit(trainer->forward, call, batch * layer.outputs, 0, profile);
                submit(trainer->feedback, call, batch * layer.inputs, 1, profile);
                if (eta != 0)
                    submit(trainer->learn, call, layer.outputs * (layer.inputs + 1), 2, profile);
            }
            if (supervised) {
                LossReduction reduction{square_offset, loss_offset + step, signal_stride, 1};
                dispatch(encoder, trainer->reduce, &reduction, sizeof(reduction), 1);
            }
        }
        if (supervised) {
            LossReduction reduction{loss_offset, loss_offset + steps, steps, 1};
            dispatch(encoder, trainer->reduce, &reduction, sizeof(reduction), 1);
        }
        [encoder endEncoding];
        [buffer commit];
        [buffer waitUntilCompleted];
        if (buffer.status != MTLCommandBufferStatusCompleted) {
            auto description = buffer.error.localizedDescription ?: @"Metal training failed";
            return fail(message, description.UTF8String);
        }
        if (phase_seconds) {
            for (unsigned phase = 0; phase < 3; ++phase) {
                for (id<MTLCommandBuffer> measured : profiled[phase]) {
                    if (measured.status != MTLCommandBufferStatusCompleted)
                        return fail(message, "Metal phase profiling failed");
                    phase_seconds[phase] += measured.GPUEndTime - measured.GPUStartTime;
                }
            }
        }
        if (supervised) *loss = staging[loss_offset + steps];
        if (capture_stride)
            std::memcpy(trajectory, staging + capture_offset, sizeof(float) * steps * capture_stride);
        *gpu_seconds = buffer.GPUEndTime - buffer.GPUStartTime;
        *memory_bytes = trainer->state.length + trainer->chunk.length;
        return 1;
    }
}
