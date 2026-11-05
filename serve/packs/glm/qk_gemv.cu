// S1-CUDA-4: QK-native GEMV — y[M] = W[M,N] @ x[N], W raw GGUF quants.
// Dequant in-register per super-block (transcribed from ggufx, which
// transcribes quants-b11960.c); activations stay fp32 (no q8_0 error).
// One thread per row, serial over super-blocks. Gate: 1e-4 vs fp32 GEMV.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <vector>

__device__ float dot_q8_0(const uint8_t* sb, const float* x) {
    float d = __half2float(((const __half*)sb)[0]);
    float acc = 0;
    for (int i = 0; i < 32; i++) acc += ((const int8_t*)(sb + 2))[i] * d * x[i];
    return acc;
}

__device__ void k4_scales_mins(const uint8_t* sc, uint8_t* scales, uint8_t* mins) {
    uint32_t u0 = ((const uint32_t*)sc)[0], u1 = ((const uint32_t*)sc)[1],
             u2 = ((const uint32_t*)sc)[2];
    uint32_t t3 = ((u2 >> 4) & 0x0F0F0F0F) | (((u1 >> 6) & 0x03030303) << 4);
    uint32_t t1 = (u2 & 0x0F0F0F0F) | (((u0 >> 6) & 0x03030303) << 4);
    uint32_t t0 = u0 & 0x3F3F3F3F, t2 = u1 & 0x3F3F3F3F;
    ((uint32_t*)scales)[0] = t0;
    ((uint32_t*)scales)[1] = t1;
    ((uint32_t*)mins)[0] = t2;
    ((uint32_t*)mins)[1] = t3;
}

__device__ float dot_q4_k(const uint8_t* sb, const float* x) {
    float d = __half2float(((const __half*)sb)[0]);
    float dmin = __half2float(((const __half*)sb)[1]);
    uint8_t scales[8], mins[8];
    k4_scales_mins(sb + 4, scales, mins);
    const uint8_t* qs = sb + 16;
    float acc = 0;
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 32; i++) {
            int v0 = qs[j * 32 + i] & 0xF, v1 = qs[j * 32 + i] >> 4;
            acc += (d * scales[(j * 64 + i) / 32] * v0 - dmin * mins[(j * 64 + i) / 32]) * x[j * 64 + i];
            acc += (d * scales[(j * 64 + 32 + i) / 32] * v1 - dmin * mins[(j * 64 + 32 + i) / 32]) *
                   x[j * 64 + 32 + i];
        }
    }
    return acc;
}

__device__ float dot_q5_k(const uint8_t* sb, const float* x) {
    float d = __half2float(((const __half*)sb)[0]);
    float dmin = __half2float(((const __half*)sb)[1]);
    const uint8_t* qs = sb + 4;
    const uint8_t* qh = sb + 132;
    uint8_t scales[8], mins[8];
    k4_scales_mins(sb + 164, scales, mins);
    float acc = 0;
    int m = 1;
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 32; i++) {
            int lo = (qs[j * 32 + i] & 0xF) + ((qh[i] & m) ? 16 : 0);
            acc += (d * scales[(j * 64 + i) / 32] * lo - dmin * mins[(j * 64 + i) / 32]) * x[j * 64 + i];
        }
        m <<= 1;
        for (int i = 0; i < 32; i++) {
            int hi = (qs[j * 32 + i] >> 4) + ((qh[i] & m) ? 16 : 0);
            acc += (d * scales[(j * 64 + 32 + i) / 32] * hi - dmin * mins[(j * 64 + 32 + i) / 32]) *
                   x[j * 64 + 32 + i];
        }
        m <<= 1;
    }
    return acc;
}

__device__ float dot_q3_k(const uint8_t* sb, const float* x) {
    const uint8_t* hm = sb;
    const uint8_t* qs = sb + 32;
    const uint8_t* sc = sb + 96;
    float d = __half2float(((const __half*)(sb + 108))[0]);
    // NB: 110B sblocks -> sc 2-mod-4 on odd blocks; sm_120 faults on
    // misaligned u32 loads (716). memcpy compiles to safe byte loads.
    uint32_t a0, a1, a2;
    memcpy(&a0, sc, 4);
    memcpy(&a1, sc + 4, 4);
    memcpy(&a2, sc + 8, 4);
    uint32_t n0 = (a0 & 0x0F0F0F0F) | (((a2 >> 0) & 0x03030303) << 4);
    uint32_t n1 = (a1 & 0x0F0F0F0F) | (((a2 >> 2) & 0x03030303) << 4);
    uint32_t n2 = ((a0 >> 4) & 0x0F0F0F0F) | (((a2 >> 4) & 0x03030303) << 4);
    uint32_t n3 = ((a1 >> 4) & 0x0F0F0F0F) | (((a2 >> 6) & 0x03030303) << 4);
    uint32_t s32[4];
    s32[0] = n0;
    s32[1] = n1;
    s32[2] = n2;
    s32[3] = n3;
    const int8_t* scl = (const int8_t*)s32;
    float acc = 0;
    int m = 1;
    for (int j = 0; j < 2; j++) {
        for (int k = 0; k < 4; k++) {
            int sh = k * 2, seg = j * 128 + k * 32;
            for (int i = 0; i < 32; i++) {
                int two = (qs[j * 32 + i] >> sh) & 3;
                int qv = (hm[i] & m) ? two : two - 4;
                acc += d * (scl[(seg + i) / 16] - 32.0f) * qv * x[seg + i];
            }
            m <<= 1;
        }
    }
    return acc;
}

__device__ float dot_q6_k(const uint8_t* sb, const float* x) {
    const uint8_t* ql = sb;
    const uint8_t* qh = sb + 128;
    const int8_t* scales = (const int8_t*)(sb + 192);
    float d = __half2float(((const __half*)(sb + 208))[0]);
    float acc = 0;
    for (int j = 0; j < 2; j++) {
        int o = j * 128;
        for (int i = 0; i < 32; i++) {
            int h = qh[j * 32 + i];
            int a0 = ql[j * 64 + i], a1 = ql[j * 64 + 32 + i];
            acc += d * scales[(o + i) / 16] * (((a0 & 0xF) | (((h >> 0) & 3) << 4)) - 32) * x[o + i];
            acc += d * scales[(o + 32 + i) / 16] * (((a1 & 0xF) | (((h >> 2) & 3) << 4)) - 32) *
                   x[o + 32 + i];
            acc += d * scales[(o + 64 + i) / 16] * (((a0 >> 4) | (((h >> 4) & 3) << 4)) - 32) *
                   x[o + 64 + i];
            acc += d * scales[(o + 96 + i) / 16] * (((a1 >> 4) | (((h >> 6) & 3) << 4)) - 32) *
                   x[o + 96 + i];
        }
    }
    return acc;
}

__global__ void k_qk_gemv(const uint8_t* __restrict__ W, const float* __restrict__ x,
                          float* __restrict__ y, int M, int NB, int SB_BYTES, int SB_ELEMS, int DT) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const uint8_t* wr = W + (size_t)row * NB * SB_BYTES;
    float acc = 0;
    for (int b = 0; b < NB; b++) {
        const uint8_t* sb = wr + (size_t)b * SB_BYTES;
        const float* xb = x + (size_t)b * SB_ELEMS;
        if (DT == 8) acc += dot_q8_0(sb, xb);
        else if (DT == 11) acc += dot_q3_k(sb, xb);
        else if (DT == 12) acc += dot_q4_k(sb, xb);
        else if (DT == 13) acc += dot_q5_k(sb, xb);
        else if (DT == 14) acc += dot_q6_k(sb, xb);
    }
    y[row] = acc;
}

int main(int argc, char** argv) {
    // Wraw.bin x.npy M N DT -> y.npy (raw bytes file, no header)
    if (argc != 7) {
        printf("usage: %s Wraw.bin x.npy M N DT y.npy\n", argv[0]);
        return 1;
    }
    const char* wpath = argv[1];
    FILE* f = fopen(wpath, "rb");
    fseek(f, 0, SEEK_END);
    size_t wn = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> W(wn);
    if (fread(W.data(), 1, wn, f) != wn) return 1;
    fclose(f);
    // x: skip .npy header (10 + hlen)
    FILE* fx = fopen(argv[2], "rb");
    fseek(fx, 8, SEEK_SET);
    uint16_t hlen = 0;
    if (fread(&hlen, 2, 1, fx) != 1) return 1;
    fseek(fx, 10 + hlen, SEEK_SET);
    int M = atoi(argv[3]), N = atoi(argv[4]), DT = atoi(argv[5]);
    std::vector<float> x(N);
    if (fread(x.data(), 4, N, fx) != (size_t)N) return 1;
    fclose(fx);
    int SB_BYTES = (DT == 8) ? 34 : (DT == 11) ? 110 : (DT == 12) ? 144 : (DT == 13) ? 176 : 210;
    int SB_ELEMS = (DT == 8) ? 32 : 256;
    int NB = N / SB_ELEMS;
    printf("trace: M=%d N=%d DT=%d NB=%d SBB=%d wn=%llu\n", M, N, DT, NB, SB_BYTES,
           (unsigned long long)wn);
    fflush(stdout);
#define CK(call, tag)                                                                                  \
    do {                                                                                               \
        cudaError_t e = (call);                                                                        \
        printf("trace: %s -> %d %s\n", tag, (int)e, cudaGetErrorString(e));                            \
        fflush(stdout);                                                                                \
    } while (0)
    uint8_t* d_W;
    float *d_x, *d_y;
    CK(cudaMalloc(&d_W, wn), "mallocW");
    CK(cudaMalloc(&d_x, (size_t)N * 4), "mallocx");
    CK(cudaMalloc(&d_y, (size_t)M * 4), "mallocy");
    CK(cudaMemcpy(d_W, W.data(), wn, cudaMemcpyHostToDevice), "cpyW");
    CK(cudaMemcpy(d_x, x.data(), (size_t)N * 4, cudaMemcpyHostToDevice), "cpyx");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    printf("trace: launching grid=%d\n", (M + 255) / 256);
    fflush(stdout);
    k_qk_gemv<<<(M + 255) / 256, 256>>>(d_W, d_x, d_y, M, NB, SB_BYTES, SB_ELEMS, DT);
    CK(cudaGetLastError(), "launch");
    cudaEventRecord(e1);
    CK(cudaEventSynchronize(e1), "sync");
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("M=%d N=%d DT=%d kernel_ms=%.4f\n", M, N, DT, ms);
    std::vector<float> y(M);
    cudaMemcpy(y.data(), d_y, (size_t)M * 4, cudaMemcpyDeviceToHost);
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(M) + ",), }";
    hdr += std::string(64 - (10 + hdr.size() + 1) % 64, ' ');
    hdr += '\n';
    std::ofstream fo(argv[6], std::ios::binary);
    fo.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)hdr.size();
    fo.write((char*)&hl, 2);
    fo.write(hdr.data(), hdr.size());
    fo.write((char*)y.data(), y.size() * 4);
    return 0;
}
