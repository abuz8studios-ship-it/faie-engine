// FAIE numeric-format decoder, newly authored 2026-11-16.
// Arithmetic implementation from numeric encoding definitions; no lookup tables
// or implementation source taken from other inference engines.
// CUDA SDK/runtime remains an explicit platform dependency.
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <climits>

#define FAIE_EXPORT extern "C" __declspec(dllexport)

__device__ float faie_e4m3(unsigned v) {
    unsigned magnitude = v & 127u;
    if (magnitude == 127u) return nanf("");
    unsigned exponent = magnitude >> 3;
    unsigned fraction = magnitude & 7u;
    float value = exponent == 0 ? ldexpf(float(fraction), -9)
                               : ldexpf(1.0f + float(fraction) * 0.125f, int(exponent) - 7);
    return copysignf(value, (v & 128u) ? -1.0f : 1.0f);
}

__device__ float faie_e2m1(unsigned v) {
    unsigned exponent = (v >> 1) & 3u;
    unsigned fraction = v & 1u;
    float value = exponent == 0 ? float(fraction) * 0.5f
                               : ldexpf(1.0f + float(fraction) * 0.5f, int(exponent) - 1);
    return copysignf(value, (v & 8u) ? -1.0f : 1.0f);
}

// format 0=E4M3, 1=packed E2M1 (low nibble first), 2=E8M0.
// scale_rows/scale_cols are positive block dimensions, or zero for unscaled.
__global__ void faie_decode_kernel(const unsigned char* input, const unsigned char* scale,
                                   float* output, int rows, int columns, int format,
                                   int scale_rows, int scale_cols) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t count = size_t(rows) * columns;
    if (i >= count) return;
    unsigned byte = input[format == 1 ? i / 2 : i];
    float value;
    if (format == 1) value = faie_e2m1((byte >> ((i & 1u) * 4u)) & 15u);
    else if (format == 0) value = faie_e4m3(byte);
    else value = byte == 255u ? nanf("") : ldexpf(1.0f, int(byte) - 127);
    if (scale) {
        size_t row = i / columns, column = i % columns;
        size_t stride = (size_t(columns) + scale_cols - 1) / scale_cols;
        unsigned exponent = scale[(row / scale_rows) * stride + column / scale_cols];
        value *= exponent == 255u ? nanf("") : ldexpf(1.0f, int(exponent) - 127);
    }
    output[i] = value;
}

// Host-buffer test/loader ABI. Device integration will use the kernel without
// per-call allocation; this bounded adapter makes correctness independently testable.
// Returns negative admission codes, or a positive CUDA error. Never resets a GPU.
FAIE_EXPORT int faie_format_decode(int device, const unsigned char* input, size_t input_bytes,
    const unsigned char* scale, size_t scale_bytes, float* output, size_t output_count,
    int rows, int columns, int format, int scale_rows, int scale_cols) {
    if (!input || !output || rows < 1 || columns < 1 || format < 0 || format > 2) return -1;
    size_t count = size_t(rows) * size_t(columns);
    if (count > 16777216u || output_count != count) return -2;
    if (format == 1 && (columns & 1)) return -3;
    if (input_bytes != (format == 1 ? count / 2 : count)) return -4;
    if (scale) {
        if (scale_rows < 1 || scale_cols < 1 || format == 2) return -5;
        size_t expected = ((size_t(rows) + scale_rows - 1) / scale_rows)
                        * ((size_t(columns) + scale_cols - 1) / scale_cols);
        if (scale_bytes != expected) return -6;
    } else if (scale_bytes || scale_rows || scale_cols) return -7;
    int prior_device = -1;
    cudaError_t status = cudaGetDevice(&prior_device);
    if (status != cudaSuccess) return int(status);
    status = cudaSetDevice(device);
    if (status != cudaSuccess) return int(status);
    unsigned char* device_input = nullptr;
    unsigned char* device_scale = nullptr;
    float* device_output = nullptr;
    cudaStream_t stream = nullptr;
    // One owned stream; do not synchronize another process or reset its state.
    do {
        status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        if (status != cudaSuccess) break;
        status = cudaMalloc(&device_input, input_bytes);
        if (status != cudaSuccess) break;
        status = cudaMalloc(&device_output, count * sizeof(float));
        if (status != cudaSuccess) break;
        status = cudaMemcpyAsync(device_input, input, input_bytes, cudaMemcpyHostToDevice, stream);
        if (status != cudaSuccess) break;
        if (scale) {
            status = cudaMalloc(&device_scale, scale_bytes);
            if (status != cudaSuccess) break;
            status = cudaMemcpyAsync(device_scale, scale, scale_bytes, cudaMemcpyHostToDevice, stream);
            if (status != cudaSuccess) break;
        }
        faie_decode_kernel<<<unsigned((count + 255) / 256), 256, 0, stream>>>(
            device_input, device_scale, device_output, rows, columns, format, scale_rows, scale_cols);
        status = cudaGetLastError();
        if (status != cudaSuccess) break;
        status = cudaMemcpyAsync(output, device_output, count * sizeof(float), cudaMemcpyDeviceToHost, stream);
        if (status != cudaSuccess) break;
        status = cudaStreamSynchronize(stream);
    } while (false);
    if (stream) cudaStreamSynchronize(stream);
    if (device_scale) cudaFree(device_scale);
    if (device_output) cudaFree(device_output);
    if (device_input) cudaFree(device_input);
    if (stream) cudaStreamDestroy(stream);
    cudaError_t restored = cudaSetDevice(prior_device);
    return int(status != cudaSuccess ? status : restored);
}
