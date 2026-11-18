// FAIE native GGUF-quant decode GEMV, side-by-side building block for the 27B 4-bit path
// (Huihui-Qwen3.8-27B UD-DW Q4_K_S mixed-quant file). 2026-11-17, Grok Bot for Ahmad. NOT wired into faie2.dll.
// y[rows] = W[rows x cols] (raw GGUF blocks, AoS, row-major) * x[cols] (fp32).
// Formats: Q8_0 Q3_K Q4_K Q5_K Q6_K IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_NL IQ4_XS  (all formats present in the file).
// Layouts follow ggml block_* structs; decode follows gguf-py quants.py (the reference the gate checks against).
// One warp per row; each lane decodes 8 consecutive values of every 256-value super-block and dots them with x.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define API extern "C" __declspec(dllexport)

enum { T_Q8_0 = 8, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ2_XS = 17, T_IQ3_XXS = 18,
       T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ2_S = 22, T_IQ4_XS = 23 };

__device__ uint8_t g_iq3xxs[256 * 4], g_iq3s[512 * 4], g_iq2xs[512 * 8], g_iq2s[1024 * 8], g_ksigns[128];
__constant__ int8_t c_kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__shared__ int8_t g_skv[16];

__device__ __forceinline__ float h2f(const uint8_t * p) { return __half2float(*(const __half *) p); }

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t * q, float & sc, float & m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Decode values j0..j0+7 (j0 % 8 == 0) of a block. For 32-value formats `b` already points at the right block, j0 < 32.
template <int T> __device__ __forceinline__ void deq8(const uint8_t * b, int j0, float * v);

template <> __device__ __forceinline__ void deq8<T_Q8_0>(const uint8_t * b, int j0, float * v) {
    const float d = h2f(b); const int8_t * q = (const int8_t *) (b + 2) + j0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = d * q[t];
}
template <> __device__ __forceinline__ void deq8<T_IQ4_NL>(const uint8_t * b, int j0, float * v) {
    const float d = h2f(b); const uint8_t * qs = b + 2;
    #pragma unroll
    for (int t = 0; t < 8; ++t) { const int i = j0 + t; v[t] = d * g_skv[(qs[i & 15] >> (4 * (i >> 4))) & 0xF]; }
}
template <> __device__ __forceinline__ void deq8<T_Q4_K>(const uint8_t * b, int j0, float * v) {  // d dmin sc[12] qs[128]
    const float d = h2f(b), dmin = h2f(b + 2);
    const int c = j0 >> 6, w = j0 & 63, hi = w >= 32, l0 = w & 31;
    float sc, m; scale_min_k4(2 * c + hi, b + 4, sc, m);
    const uint8_t * qs = b + 16 + c * 32 + l0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = d * sc * ((qs[t] >> (4 * hi)) & 0xF) - dmin * m;
}
template <> __device__ __forceinline__ void deq8<T_Q5_K>(const uint8_t * b, int j0, float * v) {  // d dmin sc[12] qh[32] qs[128]
    const float d = h2f(b), dmin = h2f(b + 2);
    const int c = j0 >> 6, w = j0 & 63, hi = w >= 32, l0 = w & 31, k = 2 * c + hi;
    float sc, m; scale_min_k4(k, b + 4, sc, m);
    const uint8_t * qh = b + 16 + l0, * qs = b + 48 + c * 32 + l0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = d * sc * (((qs[t] >> (4 * hi)) & 0xF) | (((qh[t] >> k) & 1) << 4)) - dmin * m;
}
template <> __device__ __forceinline__ void deq8<T_Q6_K>(const uint8_t * b, int j0, float * v) {  // ql[128] qh[64] sc[16] d
    const float d = h2f(b + 208); const int8_t * sc = (const int8_t *) (b + 192);
    const int h = j0 >> 7, r = j0 & 127, g = r >> 5, l0 = r & 31;
    const float s = d * sc[8 * h + (l0 >> 4) + 2 * g];
    const uint8_t * ql = b + 64 * h + l0 + (g & 1) * 32, * qh = b + 128 + 32 * h + l0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = s * ((int) (((ql[t] >> (4 * (g >> 1))) & 0xF) | (((qh[t] >> (2 * g)) & 3) << 4)) - 32);
}
template <> __device__ __forceinline__ void deq8<T_Q3_K>(const uint8_t * b, int j0, float * v) {  // hmask[32] qs[64] sc[12] d
    const float d = h2f(b + 108); const uint8_t * hm = b, * qs = b + 32, * s = b + 96;
    const int j = j0 >> 4;  // 16-value scale group
    const int sc = (int) (((s[j & 7] >> (4 * (j >> 3))) & 0xF) | (((s[8 + (j & 3)] >> (2 * (j >> 2))) & 3) << 4)) - 32;
    const int hh = j0 >> 7, sg = (j0 & 127) >> 5, k = j0 >> 5, l0 = j0 & 31;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int l = l0 + t;
        const int q = (int) ((qs[hh * 32 + l] >> (2 * sg)) & 3) - ((((hm[l] >> k) & 1) ^ 1) << 2);
        v[t] = d * sc * q;
    }
}
template <> __device__ __forceinline__ void deq8<T_IQ4_XS>(const uint8_t * b, int j0, float * v) {  // d sh(u16) sl[4] qs[128]
    const float d = h2f(b); const uint16_t sh = *(const uint16_t *) (b + 2); const uint8_t * sl = b + 4, * qs = b + 8;
    const int j = j0 >> 5, t0 = j0 & 31;
    const float dl = d * (float) ((int) (((sl[j >> 1] >> (4 * (j & 1))) & 0xF) | (((sh >> (2 * j)) & 3) << 4)) - 32);
    #pragma unroll
    for (int t = 0; t < 8; ++t) { const int u = t0 + t; v[t] = dl * g_skv[(qs[j * 16 + (u & 15)] >> (4 * (u >> 4))) & 0xF]; }
}
template <> __device__ __forceinline__ void deq8<T_IQ3_XXS>(const uint8_t * b, int j0, float * v) {  // d qs[64] ss(u32)[8]
    const float d = h2f(b); const uint8_t * qs = b + 2; const uint8_t * ap = b + 66 + 4 * (j0 >> 5);  // 98-byte blocks: only 2-byte aligned, read bytewise
    const uint32_t aux = ap[0] | (ap[1] << 8) | (ap[2] << 16) | ((uint32_t) ap[3] << 24);
    const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;
    const int g = (j0 & 31) >> 3; const uint8_t sg = g_ksigns[(aux >> (7 * g)) & 127];
    const uint8_t * e0 = g_iq3xxs + 4 * qs[j0 >> 2], * e1 = g_iq3xxs + 4 * qs[(j0 >> 2) + 1];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) (t < 4 ? e0[t] : e1[t - 4]) * ((sg >> t) & 1 ? -1.f : 1.f);
}
template <> __device__ __forceinline__ void deq8<T_IQ3_S>(const uint8_t * b, int j0, float * v) {  // d qs[64] qh[8] signs[32] sc[4]
    const float d = h2f(b); const uint8_t * qs = b + 2, * qh = b + 66, * sgn = b + 74, * sc = b + 106;
    const int j = j0 >> 5; const float db = d * (float) (1 + 2 * ((sc[j >> 1] >> (4 * (j & 1))) & 0xF));
    const int k0 = j0 >> 2, k1 = k0 + 1;
    const uint8_t * e0 = g_iq3s + 4 * (qs[k0] | (((qh[k0 >> 3] >> (k0 & 7)) & 1) << 8));
    const uint8_t * e1 = g_iq3s + 4 * (qs[k1] | (((qh[k1 >> 3] >> (k1 & 7)) & 1) << 8));
    const uint8_t s8 = sgn[j0 >> 3];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) (t < 4 ? e0[t] : e1[t - 4]) * ((s8 >> t) & 1 ? -1.f : 1.f);
}
template <> __device__ __forceinline__ void deq8<T_IQ2_XS>(const uint8_t * b, int j0, float * v) {  // d qs(u16)[32] sc[8]
    const float d = h2f(b); const uint16_t q = ((const uint16_t *) (b + 2))[j0 >> 3]; const uint8_t * sc = b + 66;
    const int j = j0 >> 4; const float db = d * (0.5f + (float) ((sc[j >> 1] >> (4 * (j & 1))) & 0xF)) * 0.25f;
    const uint8_t * e = g_iq2xs + 8 * (q & 511); const uint8_t sg = g_ksigns[q >> 9];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) e[t] * ((sg >> t) & 1 ? -1.f : 1.f);
}
template <> __device__ __forceinline__ void deq8<T_IQ2_S>(const uint8_t * b, int j0, float * v) {  // d qs[32] signs[32] qh[8] sc[8]
    const float d = h2f(b); const uint8_t * qs = b + 2, * sgn = b + 34, * qh = b + 66, * sc = b + 74;
    const int e = j0 >> 3, j = j0 >> 4;
    const float db = d * (0.5f + (float) ((sc[j >> 1] >> (4 * (j & 1))) & 0xF)) * 0.25f;
    const uint8_t * g = g_iq2s + 8 * (qs[e] | (((qh[e >> 2] >> (2 * (e & 3))) & 3) << 8)); const uint8_t sg = sgn[e];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) g[t] * ((sg >> t) & 1 ? -1.f : 1.f);
}

template <int T> struct Fmt;
template <> struct Fmt<T_Q8_0>    { enum { QK = 32,  BB = 34 }; };
template <> struct Fmt<T_IQ4_NL>  { enum { QK = 32,  BB = 18 }; };
template <> struct Fmt<T_Q4_K>    { enum { QK = 256, BB = 144 }; };
template <> struct Fmt<T_Q5_K>    { enum { QK = 256, BB = 176 }; };
template <> struct Fmt<T_Q6_K>    { enum { QK = 256, BB = 210 }; };
template <> struct Fmt<T_Q3_K>    { enum { QK = 256, BB = 110 }; };
template <> struct Fmt<T_IQ4_XS>  { enum { QK = 256, BB = 136 }; };
template <> struct Fmt<T_IQ3_XXS> { enum { QK = 256, BB = 98 }; };
template <> struct Fmt<T_IQ3_S>   { enum { QK = 256, BB = 110 }; };
template <> struct Fmt<T_IQ2_XS>  { enum { QK = 256, BB = 74 }; };
template <> struct Fmt<T_IQ2_S>   { enum { QK = 256, BB = 82 }; };

template <int T> __global__ void __launch_bounds__(256) k_qgemv(const uint8_t * __restrict__ W, int rows, int cols,
                                                                 const float * __restrict__ x, float * __restrict__ y) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 8 + warp;
    if (threadIdx.x < 16) g_skv[threadIdx.x] = c_kv4[threadIdx.x];
    __syncthreads();
    if (row >= rows) return;
    const int QK = Fmt<T>::QK, BB = Fmt<T>::BB;
    const size_t row_bytes = (size_t) (cols / QK) * BB;
    const uint8_t * rp = W + (size_t) row * row_bytes;
    const int j0 = lane * 8;  // value offset inside each 256-value super-group
    float acc = 0.f;
    for (int base = 0; base < cols; base += 256) {
        const uint8_t * blk = QK == 256 ? rp + (size_t) (base >> 8) * BB : rp + (size_t) ((base + j0) / 32) * BB;
        float v[8]; deq8<T>(blk, QK == 256 ? j0 : (j0 & 31), v);
        const float4 xa = *(const float4 *) (x + base + j0), xb = *(const float4 *) (x + base + j0 + 4);
        acc += v[0] * xa.x + v[1] * xa.y + v[2] * xa.z + v[3] * xa.w + v[4] * xb.x + v[5] * xb.y + v[6] * xb.z + v[7] * xb.w;
    }
    for (int off = 16; off; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

static int block_info(int type, int & qk, int & bb) {
    switch (type) {
#define F(T) case T: qk = Fmt<T>::QK; bb = Fmt<T>::BB; return 0;
        F(T_Q8_0) F(T_IQ4_NL) F(T_Q4_K) F(T_Q5_K) F(T_Q6_K) F(T_Q3_K) F(T_IQ4_XS) F(T_IQ3_XXS) F(T_IQ3_S) F(T_IQ2_XS) F(T_IQ2_S)
#undef F
        default: return -1;
    }
}
static void launch(int type, const uint8_t * W, int rows, int cols, const float * x, float * y) {
    dim3 grid((rows + 7) / 8), blk(256);
    switch (type) {
#define L(T) case T: k_qgemv<T><<<grid, blk>>>(W, rows, cols, x, y); break;
        L(T_Q8_0) L(T_IQ4_NL) L(T_Q4_K) L(T_Q5_K) L(T_Q6_K) L(T_Q3_K) L(T_IQ4_XS) L(T_IQ3_XXS) L(T_IQ3_S) L(T_IQ2_XS) L(T_IQ2_S)
#undef L
    }
}

// Lookup tables come from gguf-py (the same tables the reference decode uses), uploaded once.
API int faie_qgemv_set_tables(const uint8_t * iq3xxs, const uint8_t * iq3s, const uint8_t * iq2xs, const uint8_t * iq2s, const uint8_t * ksigns) {
    if (cudaMemcpyToSymbol(g_iq3xxs, iq3xxs, sizeof g_iq3xxs) || cudaMemcpyToSymbol(g_iq3s, iq3s, sizeof g_iq3s) ||
        cudaMemcpyToSymbol(g_iq2xs, iq2xs, sizeof g_iq2xs) || cudaMemcpyToSymbol(g_iq2s, iq2s, sizeof g_iq2s) ||
        cudaMemcpyToSymbol(g_ksigns, ksigns, sizeof g_ksigns)) return -1;
    return 0;
}

// Test entry: y = W x once (correctness), then `iters` timed launches rotating over enough copies of W to exceed
// 256 MiB so the timing reflects DRAM, not L2 (RTX 5090 L2 = 96 MiB). *ms = mean kernel time; *bytes_out = W bytes.
API int faie_qgemv_test(int type, const uint8_t * W, int rows, int cols, const float * x, float * y, int iters, float * ms) {
    int qk, bb; if (block_info(type, qk, bb) || cols % 256) return -1;
    const size_t wbytes = (size_t) rows * (cols / qk) * bb;
    int copies = (int) ((256ull << 20) / wbytes) + 1; if (copies > 64) copies = 64;
    uint8_t * dW = nullptr; float * dx = nullptr, * dy = nullptr;
    if (cudaMalloc(&dW, wbytes * copies) || cudaMalloc(&dx, (size_t) cols * 4) || cudaMalloc(&dy, (size_t) rows * 4)) return -2;
    for (int c = 0; c < copies; ++c) cudaMemcpy(dW + c * wbytes, W, wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x, (size_t) cols * 4, cudaMemcpyHostToDevice);
    launch(type, dW, rows, cols, dx, dy);
    if (cudaDeviceSynchronize()) { cudaFree(dW); cudaFree(dx); cudaFree(dy); return -3; }
    cudaMemcpy(y, dy, (size_t) rows * 4, cudaMemcpyDeviceToHost);
    cudaEvent_t a, e; cudaEventCreate(&a); cudaEventCreate(&e);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) launch(type, dW + (size_t) (i % copies) * wbytes, rows, cols, dx, dy);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float t = 0; cudaEventElapsedTime(&t, a, e); *ms = iters ? t / iters : 0;
    cudaEventDestroy(a); cudaEventDestroy(e); cudaFree(dW); cudaFree(dx); cudaFree(dy);
    return cudaGetLastError() ? -4 : 0;
}
