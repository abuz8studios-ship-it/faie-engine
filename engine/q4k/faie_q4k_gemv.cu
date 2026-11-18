// FAIE Q4_K decode GEMV — side-by-side building block for the 27B 4-bit path (2026-11-17, Grok Bot for Ahmad).
// Not wired into faie2.dll. y[rows] = W[rows x cols] (GGUF Q4_K, raw AoS 144-byte blocks) * x[cols] (fp32).
// Block layout (ggml block_q4_K): half d; half dmin; uint8 scales[12]; uint8 qs[128]  -> 256 weights.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define Q4K_BYTES 144
#define API extern "C" __declspec(dllexport)

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t * q, float & sc, float & m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// 8 warps per CTA, one row per warp. Per superblock each lane owns 4 consecutive qs bytes of one 64-value chunk:
// chunk c = lane/8, bytes (lane%8)*4..+3  -> low nibbles are values c*64 + (lane%8)*4 + 0..3,
//                                        high nibbles are values c*64 + 32 + (lane%8)*4 + 0..3.
__global__ void __launch_bounds__(256) k_q4k_gemv(const uint8_t * __restrict__ W, int rows, int cols,
                                                  const float * __restrict__ x, float * __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const int nb = cols / 256;
    const uint8_t * rowp = W + (size_t) row * nb * Q4K_BYTES;
    const int c = lane >> 3, o = (lane & 7) * 4;
    float acc = 0.f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t * b = rowp + (size_t) ib * Q4K_BYTES;
        const float d = __half2float(*(const __half *) b), dmin = __half2float(*(const __half *) (b + 2));
        float s1, m1, s2, m2;
        scale_min_k4(2 * c, b + 4, s1, m1);
        scale_min_k4(2 * c + 1, b + 4, s2, m2);
        const uint32_t q = *(const uint32_t *) (b + 16 + c * 32 + o);
        const float * xl = x + ib * 256 + c * 64 + o;
        const float4 xa = *(const float4 *) xl, xb = *(const float4 *) (xl + 32);
        const float lo = (q & 0xF) * xa.x + ((q >> 8) & 0xF) * xa.y + ((q >> 16) & 0xF) * xa.z + ((q >> 24) & 0xF) * xa.w;
        const float hi = ((q >> 4) & 0xF) * xb.x + ((q >> 12) & 0xF) * xb.y + ((q >> 20) & 0xF) * xb.z + ((q >> 28) & 0xF) * xb.w;
        const float sa = xa.x + xa.y + xa.z + xa.w, sb = xb.x + xb.y + xb.z + xb.w;
        acc += d * (s1 * lo + s2 * hi) - dmin * (m1 * sa + m2 * sb);
    }
    for (int off = 16; off; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

// Host test entry: copies W/x to the current device, runs once for y, then `iters` timed launches.
// Returns 0 on success; *ms = mean kernel time.
API int faie_q4k_gemv_test(const uint8_t * W, int rows, int cols, const float * x, float * y, int iters, float * ms) {
    if (cols % 256) return -1;
    const size_t wbytes = (size_t) rows * (cols / 256) * Q4K_BYTES;
    uint8_t * dW = nullptr; float * dx = nullptr, * dy = nullptr;
    if (cudaMalloc(&dW, wbytes) || cudaMalloc(&dx, cols * 4) || cudaMalloc(&dy, rows * 4)) return -2;
    cudaMemcpy(dW, W, wbytes, cudaMemcpyHostToDevice); cudaMemcpy(dx, x, cols * 4, cudaMemcpyHostToDevice);
    dim3 grid((rows + 7) / 8), blk(256);
    k_q4k_gemv<<<grid, blk>>>(dW, rows, cols, dx, dy);
    if (cudaDeviceSynchronize()) return -3;
    cudaMemcpy(y, dy, rows * 4, cudaMemcpyDeviceToHost);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) k_q4k_gemv<<<grid, blk>>>(dW, rows, cols, dx, dy);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float t = 0; cudaEventElapsedTime(&t, a, b); *ms = iters ? t / iters : 0;
    cudaFree(dW); cudaFree(dx); cudaFree(dy);
    return cudaGetLastError() ? -4 : 0;
}
