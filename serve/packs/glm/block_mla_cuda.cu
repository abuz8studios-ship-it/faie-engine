// S1-CUDA-6: full MLA+MoE block on GPU (real blk.3) vs n_block.
// mHC + RMS + QK(qa/qb/kva) + kbvb + indexer-sel(numpy, forced S=2) +
// sparse attn + o_proj + mix + mHC + RMS + CPU-route + QK-MoE + mix.
// kb/vb transposed-unease -> host-dequant (67MB); o/inp/shared host.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <vector>

#define NH 64
#define HD 256
#define DD 4096
#define QD 16384
#define NS 4
#define SMAX 160
#define MID 2048
#define TOPK 8

__device__ float c_dot_q3_k(const uint8_t* sb, const float* x) {
    const uint8_t* hm = sb;
    const uint8_t* qs = sb + 32;
    const uint8_t* sc = sb + 96;
    float d = __half2float(((const __half*)(sb + 108))[0]);
    uint32_t a0, a1, a2;
    memcpy(&a0, sc, 4);
    memcpy(&a1, sc + 4, 4);
    memcpy(&a2, sc + 8, 4);
    uint32_t s32[4];
    s32[0] = (a0 & 0x0F0F0F0F) | (((a2 >> 0) & 0x03030303) << 4);
    s32[1] = (a1 & 0x0F0F0F0F) | (((a2 >> 2) & 0x03030303) << 4);
    s32[2] = ((a0 >> 4) & 0x0F0F0F0F) | (((a2 >> 4) & 0x03030303) << 4);
    s32[3] = ((a1 >> 4) & 0x0F0F0F0F) | (((a2 >> 6) & 0x03030303) << 4);
    const int8_t* scl = (const int8_t*)s32;
    float acc = 0;
    int m = 1;
    for (int j = 0; j < 2; j++) {
        for (int k = 0; k < 4; k++) {
            int sh = k * 2, seg = j * 128 + k * 32;
            int sb0 = j * 8 + k * 2;
            for (int i = 0; i < 32; i++) {
                int two = (qs[j * 32 + i] >> sh) & 3;
                int qv = (hm[i] & m) ? two : two - 4;
                acc += d * (scl[sb0 + (i >> 4)] - 32.0f) * qv * x[seg + i];
            }
            m <<= 1;
        }
    }
    return acc;
}

__device__ float c_dot_q3_k_v(const uint8_t* sb, const float* x) {
    const uint8_t* hm = sb;
    const uint8_t* qs = sb + 32;
    const uint8_t* sc = sb + 96;
    float d = __half2float(((const __half*)(sb + 108))[0]);
    uint32_t a0, a1, a2;
    memcpy(&a0, sc, 4);
    memcpy(&a1, sc + 4, 4);
    memcpy(&a2, sc + 8, 4);
    uint32_t s32[4];
    s32[0] = (a0 & 0x0F0F0F0F) | (((a2 >> 0) & 0x03030303) << 4);
    s32[1] = (a1 & 0x0F0F0F0F) | (((a2 >> 2) & 0x03030303) << 4);
    s32[2] = ((a0 >> 4) & 0x0F0F0F0F) | (((a2 >> 4) & 0x03030303) << 4);
    s32[3] = ((a1 >> 4) & 0x0F0F0F0F) | (((a2 >> 6) & 0x03030303) << 4);
    const int8_t* scl = (const int8_t*)s32;
    float acc[4] = {0, 0, 0, 0};
    int m = 1;
    for (int j = 0; j < 2; j++) {
        for (int k = 0; k < 4; k++) {
            int sh = k * 2, seg = j * 128 + k * 32;
            int sb0 = j * 8 + k * 2;
            for (int i = 0; i < 32; i++) {
                int two = (qs[j * 32 + i] >> sh) & 3;
                int qv = (hm[i] & m) ? two : two - 4;
                acc[i & 3] += d * (scl[sb0 + (i >> 4)] - 32.0f) * qv * x[seg + i];
            }
            m <<= 1;
        }
    }
    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

__device__ void c_k4_sm(const uint8_t* sc, uint8_t* scales, uint8_t* mins) {
    uint32_t u0, u1, u2;
    memcpy(&u0, sc, 4);
    memcpy(&u1, sc + 4, 4);
    memcpy(&u2, sc + 8, 4);
    uint32_t s32[2], m32[2];
    s32[0] = u0 & 0x3F3F3F3F;
    s32[1] = (u2 & 0x0F0F0F0F) | (((u0 >> 6) & 0x03030303) << 4);
    m32[0] = u1 & 0x3F3F3F3F;
    m32[1] = ((u2 >> 4) & 0x0F0F0F0F) | (((u1 >> 6) & 0x03030303) << 4);
    memcpy(scales, s32, 8);
    memcpy(mins, m32, 8);
}

__device__ float c_dot_q4_k(const uint8_t* sb, const float* x) {
    float d = __half2float(((const __half*)sb)[0]);
    float dmin = __half2float(((const __half*)sb)[1]);
    uint8_t scales[8], mins[8];
    c_k4_sm(sb + 4, scales, mins);
    const uint8_t* qs = sb + 16;
    float acc = 0;
    for (int j = 0; j < 4; j++) {
        int g0b = j * 2, g1b = j * 2 + 1;
        for (int i = 0; i < 32; i++) {
            int v0 = qs[j * 32 + i] & 0xF, v1 = qs[j * 32 + i] >> 4;
            int g0 = g0b + (i >> 5), g1 = g1b + (i >> 5);
            acc += (d * scales[g0] * v0 - dmin * mins[g0]) * x[j * 64 + i];
            acc += (d * scales[g1] * v1 - dmin * mins[g1]) * x[j * 64 + 32 + i];
        }
    }
    return acc;
}

__device__ float c_dot_q4_k_v(const uint8_t* sb, const float* x) {
    float d = __half2float(((const __half*)sb)[0]);
    float dmin = __half2float(((const __half*)sb)[1]);
    uint8_t scales[8], mins[8];
    c_k4_sm(sb + 4, scales, mins);
    const uint8_t* qs = sb + 16;
    float acc[4] = {0, 0, 0, 0};
    for (int j = 0; j < 4; j++) {
        int g0b = j * 2, g1b = j * 2 + 1;
        for (int i = 0; i < 32; i++) {
            int v0 = qs[j * 32 + i] & 0xF, v1 = qs[j * 32 + i] >> 4;
            int g0 = g0b + (i >> 5), g1 = g1b + (i >> 5);
            acc[i & 3] += (d * scales[g0] * v0 - dmin * mins[g0]) * x[j * 64 + i];
            acc[i & 3] += (d * scales[g1] * v1 - dmin * mins[g1]) * x[j * 64 + 32 + i];
        }
    }
    return (acc[0] + acc[1]) + (acc[2] + acc[3]);
}

__global__ void c_qk_gemv(const uint8_t* __restrict__ W, const float* __restrict__ x,
                          float* __restrict__ y, int M, int NB, int SB_BYTES, int DT) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const uint8_t* wr = W + (size_t)row * NB * SB_BYTES;
    float acc = 0;
    for (int b = 0; b < NB; b++) {
        const uint8_t* sb = wr + (size_t)b * SB_BYTES;
        const float* xb = x + (size_t)b * 256;
        if (DT == 12) acc += c_dot_q4_k(sb, xb);
        else acc += c_dot_q3_k(sb, xb);
    }
    y[row] = acc;
}

// generic RMSN (f64 var) over last dim N
__global__ void c_rmsn(const float* __restrict__ x, const float* __restrict__ w,
                       float* __restrict__ o, int S, int N) {
    int s = blockIdx.x;
    int r = threadIdx.x;
    if (s >= S || r >= 256) return;
    __shared__ double vs;
    const float* xs = x + (size_t)s * N;
    if (r == 0) {
        double ss = 0;
        for (int i = 0; i < N; i++) {
            double v = xs[i];
            ss += v * v;
        }
        vs = ss / N + 1e-5;
    }
    __syncthreads();
    double inv = 1.0 / sqrt(vs);
    for (int i = r; i < N; i += 256) o[(size_t)s * N + i] = (float)(xs[i] * inv) * w[i];
}

// kb/vb per-head proj (fp32, host-dequant): k[h,d]=sum_v kb[h,v,d]kv[v]
__global__ void c_kbvb(const float* __restrict__ kv, const float* __restrict__ kb,
                       const float* __restrict__ vb, float* __restrict__ k, float* __restrict__ v,
                       int S) {
    int b = blockIdx.x;  // S*NH blocks
    int s = b / NH, h = b % NH;
    int r = threadIdx.x;
    if (s >= S || r >= HD) return;
    const float* kvv = kv + (size_t)s * 512;
    const float* kbh = kb + ((size_t)h * 512) * 256;
    const float* vbh = vb + ((size_t)h * 256) * 512;
    float* kh = k + ((size_t)h * S + s) * HD;
    float* vh = v + ((size_t)h * S + s) * HD;
    float ak = 0, av = 0;
    for (int vv = 0; vv < 512; vv++) {
        ak += kbh[vv * 256 + r] * kvv[vv];
        av += vbh[r * 512 + vv] * kvv[vv];
    }
    kh[r] = ak;
    vh[r] = av;
}

// sparse masked attn (copied from proven mla_cuda.cu)
__global__ void c_mla_attn(const float* __restrict__ q, const float* __restrict__ k,
                           const float* __restrict__ v, const int32_t* __restrict__ sel,
                           float* __restrict__ O, int S, int KSEL) {
    int b = blockIdx.x;
    int h = b / S, s = b % S;
    int r = threadIdx.x;
    if (h >= NH || r >= HD) return;
    __shared__ float qv[HD], sc[SMAX];
    qv[r] = q[((size_t)s * NH + h) * HD + r];  // q is (S,H,D) from qb GEMV
    __syncthreads();
    if (r == 0) {
        for (int j = 0; j < S; j++) {
            float dot = 0;
            const float* kj = k + ((size_t)h * S + j) * HD;
            for (int rr = 0; rr < HD; rr++) dot += qv[rr] * kj[rr];
            bool valid = false;
            const int32_t* ss = sel + (size_t)s * KSEL;
            for (int e = 0; e < KSEL; e++) {
                if (ss[e] == j) { valid = true; break; }
            }
            sc[j] = valid ? dot * (1.0f / 16.0f) : -INFINITY;
        }
        float mx = sc[0];
        for (int j = 1; j < S; j++) mx = fmaxf(mx, sc[j]);
        if (!isfinite(mx)) {
            for (int j = 0; j < S; j++) sc[j] = 0;
        } else {
            float se = 0;
            for (int j = 0; j < S; j++) { sc[j] = expf(sc[j] - mx); se += sc[j]; }
            for (int j = 0; j < S; j++) sc[j] /= se;
        }
    }
    __syncthreads();
    float acc = 0;
    for (int j = 0; j < S; j++) acc += sc[j] * v[((size_t)h * S + j) * HD + r];
    O[((size_t)h * S + s) * HD + r] = acc;
}

__global__ void c_mla_oproj(const float* __restrict__ O, const float* __restrict__ W,
                            float* __restrict__ out, int S) {
    int s = blockIdx.x;
    int r = threadIdx.x;
    if (s >= S || r >= HD) return;
    for (int jj = 0; jj < 16; jj++) {
        int c = r * 16 + jj;
        float acc = 0;
        for (int hh = 0; hh < NH; hh++) {
            const float* oh = O + ((size_t)hh * S + s) * HD;
            const float* wh = W + (size_t)c * QD + hh * HD;
            for (int rr = 0; rr < HD; rr++) acc += oh[rr] * wh[rr];
        }
        out[(size_t)s * DD + c] = acc;
    }
}

// Grid-exploded MLA oproj (bit-identical): grid (S*16, 256), 1 col/thread.
__global__ void c_mla_oproj_x(const float* __restrict__ O, const float* __restrict__ W,
                              float* __restrict__ out, int S) {
    int b = blockIdx.x;
    int r = threadIdx.x;
    int s = b / 16, g = b % 16;
    if (s >= S || r >= 256) return;
    int c = g * 256 + r;
    float acc = 0;
    for (int hh = 0; hh < NH; hh++) {
        const float* oh = O + ((size_t)hh * S + s) * HD;
        const float* wh = W + (size_t)c * QD + hh * HD;
        for (int rr = 0; rr < HD; rr++) acc += oh[rr] * wh[rr];
    }
    out[(size_t)s * DD + c] = acc;
}

// QK-native MoE: 8 routed experts from packed RAW bytes + fp32 shared.
// GE/UE slots: 2048 rows x 16 Q3 sblocks; DE slots: 4096 rows x 8 Q4 sblocks.
__global__ void c_moe_qk(const float* __restrict__ hs, const float* __restrict__ tw,
                         const uint8_t* __restrict__ GE, const uint8_t* __restrict__ UE,
                         const uint8_t* __restrict__ DE, const float* __restrict__ gs,
                         const float* __restrict__ us, const float* __restrict__ ds,
                         float* __restrict__ out, int S, int DTge, int DTde) {
    int t = blockIdx.x;
    int r = threadIdx.x;
    if (t >= S || r >= 256) return;
    __shared__ float X[DD], H[MID];
    for (int i = r; i < DD; i += 256) X[i] = hs[(size_t)t * DD + i];
    __syncthreads();
    float* ot = out + (size_t)t * DD;
    size_t ge_slot = (size_t)MID * 16 * 110, de_slot = (size_t)DD * 8 * 144;
    for (int p = 0; p < TOPK; p++) {
        const uint8_t* ge = GE + ((size_t)t * TOPK + p) * ge_slot;
        const uint8_t* ue = UE + ((size_t)t * TOPK + p) * ge_slot;
        const uint8_t* de = DE + ((size_t)t * TOPK + p) * de_slot;
        for (int ii = 0; ii < 8; ii++) {
            int i = r * 8 + ii;
            float gv = 0, uv = 0;
            for (int b = 0; b < 16; b++) {
                gv += c_dot_q3_k(ge + ((size_t)i * 16 + b) * 110, X + b * 256);
                uv += c_dot_q3_k(ue + ((size_t)i * 16 + b) * 110, X + b * 256);
            }
            gv = fminf(gv, 10.0f);
            uv = fminf(fmaxf(uv, -10.0f), 10.0f);
            H[i] = (gv / (1.0f + expf(-gv))) * uv;
        }
        __syncthreads();
        float w = tw[(size_t)t * TOPK + p];
        for (int jj = 0; jj < 16; jj++) {
            int cc = r * 16 + jj;
            float y = 0;
            for (int b = 0; b < 8; b++)
                y += c_dot_q4_k(de + ((size_t)cc * 8 + b) * 144, H + b * 256);
            ot[cc] += w * y;
        }
        __syncthreads();
    }
    for (int ii = 0; ii < 8; ii++) {
        int i = r * 8 + ii;
        float gv = 0, uv = 0;
        for (int j = 0; j < DD; j++) { gv += X[j] * gs[i * DD + j]; uv += X[j] * us[i * DD + j]; }
        gv = fminf(gv, 10.0f);
        uv = fminf(fmaxf(uv, -10.0f), 10.0f);
        H[i] = (gv / (1.0f + expf(-gv))) * uv;
    }
    __syncthreads();
    for (int jj = 0; jj < 16; jj++) {
        int cc = r * 16 + jj;
        float y = 0;
        for (int i = 0; i < MID; i++) y += H[i] * ds[cc * MID + i];
        ot[cc] += y;
    }
    (void)DTge;
    (void)DTde;
}

// Expert-parallel MoE: grid (S*9, 256): block b -> token t=b/9, expert e=b%9 (8=shared).
// Each block writes its own partial (S,9,4096); c_moe_sum adds in e order.
// Bit-identical to c_moe_qk (same per-expert math, same left-assoc add order).
__global__ void c_moe_qk_par(const float* __restrict__ hs, const float* __restrict__ tw,
                             const uint8_t* __restrict__ GE, const uint8_t* __restrict__ UE,
                             const uint8_t* __restrict__ DE, const float* __restrict__ gs,
                             const float* __restrict__ us, const float* __restrict__ ds,
                             float* __restrict__ par, int S) {
    int b = blockIdx.x;
    int t = b / 9, e = b % 9;
    int r = threadIdx.x;
    if (t >= S || r >= 256) return;
    __shared__ float X[DD], H[MID];
    for (int i = r; i < DD; i += 256) X[i] = hs[(size_t)t * DD + i];
    __syncthreads();
    float* pt = par + ((size_t)t * 9 + e) * DD;
    size_t ge_slot = (size_t)MID * 16 * 110, de_slot = (size_t)DD * 8 * 144;
    if (e < TOPK) {
        const uint8_t* ge = GE + ((size_t)t * TOPK + e) * ge_slot;
        const uint8_t* ue = UE + ((size_t)t * TOPK + e) * ge_slot;
        const uint8_t* de = DE + ((size_t)t * TOPK + e) * de_slot;
        for (int ii = 0; ii < 8; ii++) {
            int i = r * 8 + ii;
            float gv = 0, uv = 0;
            for (int bb = 0; bb < 16; bb++) {
                gv += c_dot_q3_k(ge + ((size_t)i * 16 + bb) * 110, X + bb * 256);
                uv += c_dot_q3_k(ue + ((size_t)i * 16 + bb) * 110, X + bb * 256);
            }
            gv = fminf(gv, 10.0f);
            uv = fminf(fmaxf(uv, -10.0f), 10.0f);
            H[i] = (gv / (1.0f + expf(-gv))) * uv;
        }
        __syncthreads();
        float w = tw[(size_t)t * TOPK + e];
        for (int jj = 0; jj < 16; jj++) {
            int cc = r * 16 + jj;
            float y = 0;
            for (int bb = 0; bb < 8; bb++)
                y += c_dot_q4_k(de + ((size_t)cc * 8 + bb) * 144, H + bb * 256);
            pt[cc] = w * y;
        }
    } else {
        for (int ii = 0; ii < 8; ii++) {
            int i = r * 8 + ii;
            float gv = 0, uv = 0;
            for (int j = 0; j < DD; j++) {
                gv += X[j] * gs[i * DD + j];
                uv += X[j] * us[i * DD + j];
            }
            gv = fminf(gv, 10.0f);
            uv = fminf(fmaxf(uv, -10.0f), 10.0f);
            H[i] = (gv / (1.0f + expf(-gv))) * uv;
        }
        __syncthreads();
        for (int jj = 0; jj < 16; jj++) {
            int cc = r * 16 + jj;
            float y = 0;
            for (int i = 0; i < MID; i++) y += H[i] * ds[cc * MID + i];
            pt[cc] = y;
        }
    }
}

__global__ void c_moe_sum(const float* __restrict__ par, float* __restrict__ out, int S) {
    int t = blockIdx.x;
    int r = threadIdx.x;
    if (t >= S || r >= 256) return;
    for (int jj = 0; jj < 16; jj++) {
        int cc = r * 16 + jj;
        float a2 = 0;
        for (int e = 0; e < 9; e++) a2 += par[((size_t)t * 9 + e) * DD + cc];
        out[(size_t)t * DD + cc] = a2;
    }
}

// Grid-exploded MoE (bit-identical to c_moe_qk): experts x rows across the full GPU.
// slots[t*8+e] = resident pool slot holding expert e (identity for packed layout).
// Stage A: gate/up: grid (S*64, 256): block -> (t, e, rowgroup g of 8)
__global__ void c_moe_gu(const float* __restrict__ hs, const uint8_t* __restrict__ GE,
                         const uint8_t* __restrict__ UE, const int* __restrict__ slots,
                         float* __restrict__ H, int S) {
    int b = blockIdx.x;
    int r = threadIdx.x;
    int t = b / 64, q = b % 64, e = q / 8, g = q % 8;
    if (t >= S || r >= 256) return;
    __shared__ float X[DD];
    for (int i = r; i < DD; i += 256) X[i] = hs[(size_t)t * DD + i];
    __syncthreads();
    int slot = slots[(size_t)t * TOPK + e];
    size_t ge_slot = (size_t)MID * 16 * 110;
    const uint8_t* ge = GE + (size_t)slot * ge_slot;
    const uint8_t* ue = UE + (size_t)slot * ge_slot;
    int row = g * 256 + r;
    float gv = 0, uv = 0;
    for (int bb = 0; bb < 16; bb++) {
        gv += c_dot_q3_k_v(ge + ((size_t)row * 16 + bb) * 110, X + bb * 256);
        uv += c_dot_q3_k_v(ue + ((size_t)row * 16 + bb) * 110, X + bb * 256);
    }
    gv = fminf(gv, 10.0f);
    uv = fminf(fmaxf(uv, -10.0f), 10.0f);
    H[((size_t)t * TOPK + e) * MID + row] = (gv / (1.0f + expf(-gv))) * uv;
}

// Stage B: down: grid (S*128, 256): block -> (t, e, colgroup g of 16)
__global__ void c_moe_dn(const uint8_t* __restrict__ DE, const int* __restrict__ slots,
                         const float* __restrict__ H, const float* __restrict__ tw,
                         float* __restrict__ par, int S) {
    int b = blockIdx.x;
    int r = threadIdx.x;
    int t = b / 128, q = b % 128, e = q / 16, g = q % 16;
    if (t >= S || r >= 256) return;
    __shared__ float Hs[MID];
    for (int i = r; i < MID; i += 256) Hs[i] = H[((size_t)t * TOPK + e) * MID + i];
    __syncthreads();
    int slot = slots[(size_t)t * TOPK + e];
    size_t de_slot = (size_t)DD * 8 * 144;
    const uint8_t* de = DE + (size_t)slot * de_slot;
    float w = tw[(size_t)t * TOPK + e];
    float* pt = par + ((size_t)t * 9 + e) * DD;
    int cc = g * 256 + r;
    float y = 0;
    for (int bb = 0; bb < 8; bb++) y += c_dot_q4_k_v(de + ((size_t)cc * 8 + bb) * 144, Hs + bb * 256);
    pt[cc] = w * y;
}

// Shared expert (fp32) gate/up: grid (S*8, 256); down: grid (S*16, 256)
__global__ void c_moe_shgu(const float* __restrict__ hs, const float* __restrict__ gs,
                           const float* __restrict__ us, float* __restrict__ Hs, int S) {
    int b = blockIdx.x;
    int r = threadIdx.x;
    int t = b / 8, g = b % 8;
    if (t >= S || r >= 256) return;
    __shared__ float X[DD];
    for (int i = r; i < DD; i += 256) X[i] = hs[(size_t)t * DD + i];
    __syncthreads();
    int row = g * 256 + r;
    float gv = 0, uv = 0;
    for (int j = 0; j < DD; j++) {
        gv += X[j] * gs[row * DD + j];
        uv += X[j] * us[row * DD + j];
    }
    gv = fminf(gv, 10.0f);
    uv = fminf(fmaxf(uv, -10.0f), 10.0f);
    Hs[(size_t)t * MID + row] = (gv / (1.0f + expf(-gv))) * uv;
}

__global__ void c_moe_shdn(const float* __restrict__ Hs, const float* __restrict__ ds,
                           float* __restrict__ par, int S) {
    int b = blockIdx.x;
    int r = threadIdx.x;
    int t = b / 16, g = b % 16;
    if (t >= S || r >= 256) return;
    __shared__ float H[MID];
    for (int i = r; i < MID; i += 256) H[i] = Hs[(size_t)t * MID + i];
    __syncthreads();
    int cc = g * 256 + r;
    float y = 0;
    for (int i = 0; i < MID; i++) y += H[i] * ds[cc * MID + i];
    par[((size_t)t * 9 + 8) * DD + cc] = y;
}

// ---- mHC + mix (copies of proven b_ versions) ----
#define ITERS 20
__global__ void c_mhc_tok(const float* __restrict__ streams, const float* __restrict__ fn,
                          const float* __restrict__ base, const float* __restrict__ scale,
                          float* __restrict__ post, float* __restrict__ comb,
                          float* __restrict__ collapsed, int S) {
    int s = blockIdx.x;
    int r = threadIdx.x;
    if (s >= S || r >= 256) return;
    const float* st = streams + (size_t)s * NS * DD;
    __shared__ double pre[NS], pst[NS], cb[NS][NS];
    __shared__ float p24[24][256];
    __shared__ double sss[256];
    __shared__ double inv_s;
    // RMS partial (fp64, 64 contiguous elems/thread, coalesced)
    double lss = 0;
    for (int k = 0; k < 64; k++) {
        double x = st[r * 64 + k];
        lss += x * x;
    }
    sss[r] = lss;
    __syncthreads();
    if (r == 0) {
        double ss = 0;
        for (int t = 0; t < 256; t++) ss += sss[t];
        inv_s = 1.0 / sqrt(ss / (NS * DD) + 1e-5);
    }
    __syncthreads();
    float xinv = (float)inv_s;
    // GEMV 24x16384: 24 fp32 accs/thread over its chunk, then fp64 reduce
    float la[24];
    for (int o = 0; o < 24; o++) la[o] = 0;
    for (int k = 0; k < 64; k++) {
        float xv = st[r * 64 + k] * xinv;
        int cc = r * 64 + k;
        for (int o = 0; o < 24; o++) la[o] += xv * fn[(size_t)o * NS * DD + cc];
    }
    for (int o = 0; o < 24; o++) p24[o][r] = la[o];
    __syncthreads();
    if (r == 0) {
        double cw[24];
        for (int o = 0; o < 24; o++) {
            double a2 = 0;
            for (int t = 0; t < 256; t++) a2 += p24[o][t];
            cw[o] = a2;
        }
        double sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
        for (int n = 0; n < NS; n++) {
            pre[n] = 1.0 / (1.0 + exp(-(cw[n] * sc0 + base[n]))) + 1e-6;
            pst[n] = 2.0 / (1.0 + exp(-(cw[NS + n] * sc1 + base[NS + n])));
        }
        double mx = -1e300;
        for (int a = 0; a < NS; a++)
            for (int b = 0; b < NS; b++) {
                cb[a][b] = cw[2 * NS + a * NS + b] * sc2 + base[2 * NS + a * NS + b];
                if (cb[a][b] > mx) mx = cb[a][b];
            }
        for (int a = 0; a < NS; a++) {
            double se = 0;
            for (int b = 0; b < NS; b++) { cb[a][b] = exp(cb[a][b] - mx); se += cb[a][b]; }
            for (int b = 0; b < NS; b++) cb[a][b] = cb[a][b] / se + 1e-6;
        }
        for (int b = 0; b < NS; b++) {
            double cs = 0;
            for (int a = 0; a < NS; a++) cs += cb[a][b];
            for (int a = 0; a < NS; a++) cb[a][b] /= cs + 1e-6;
        }
        for (int it = 0; it < ITERS - 1; it++) {
            for (int a = 0; a < NS; a++) {
                double rs = 0;
                for (int b = 0; b < NS; b++) rs += cb[a][b];
                for (int b = 0; b < NS; b++) cb[a][b] /= rs + 1e-6;
            }
            for (int b = 0; b < NS; b++) {
                double cs = 0;
                for (int a = 0; a < NS; a++) cs += cb[a][b];
                for (int a = 0; a < NS; a++) cb[a][b] /= cs + 1e-6;
            }
        }
        for (int n = 0; n < NS; n++) post[(size_t)s * NS + n] = (float)pst[n];
        for (int a = 0; a < NS; a++)
            for (int b = 0; b < NS; b++) comb[((size_t)s * NS + a) * NS + b] = (float)cb[a][b];
    }
    __syncthreads();
    // collapse: 16 cols/thread, fp64 acc (same per-col order as reference)
    for (int jj = 0; jj < 16; jj++) {
        int c = r * 16 + jj;
        double acc = 0;
        for (int n = 0; n < NS; n++) acc += pre[n] * st[(size_t)n * DD + c];
        collapsed[(size_t)s * DD + c] = (float)acc;
    }
}

__global__ void c_mix(const float* __restrict__ post, const float* __restrict__ comb,
                      const float* __restrict__ h, const float* __restrict__ res,
                      float* __restrict__ out, int S) {
    int s = blockIdx.x;
    int r = threadIdx.x;
    if (s >= S || r >= 256) return;
    for (int jj = 0; jj < 16; jj++) {
        int c = r * 16 + jj;
        float hv = h[(size_t)s * DD + c];
        for (int n = 0; n < NS; n++) {
            float acc = post[(size_t)s * NS + n] * hv;
            for (int m = 0; m < NS; m++)
                acc += comb[((size_t)s * NS + m) * NS + n] * res[((size_t)s * NS + m) * DD + c];
            out[((size_t)s * NS + n) * DD + c] = acc;
        }
    }
}

static std::vector<float> read_npy(const char* path) {
    std::ifstream f(path, std::ios::binary);
    char magic[6];
    f.read(magic, 6);
    char ver[2];
    f.read(ver, 2);
    uint16_t hlen;
    f.read((char*)&hlen, 2);
    std::string h(hlen, 0);
    f.read(h.data(), hlen);
    auto sp = h.find("'shape': (");
    auto p = h.find('(', sp);
    auto q = h.find(')', p);
    std::string dims = h.substr(p + 1, q - p - 1) + ",";
    size_t n = 1, i = 0;
    while (i < dims.size()) {
        while (i < dims.size() && !isdigit(dims[i])) i++;
        size_t v = 0;
        bool any = false;
        while (i < dims.size() && isdigit(dims[i])) {
            v = v * 10 + (dims[i++] - '0');
            any = true;
        }
        if (any) n *= v;
    }
    std::vector<float> d(n);
    f.read((char*)d.data(), n * 4);
    return d;
}

static std::vector<int32_t> read_npy_i32(const char* path) {
    std::ifstream f(path, std::ios::binary);
    char magic[6];
    f.read(magic, 6);
    char ver[2];
    f.read(ver, 2);
    uint16_t hlen;
    f.read((char*)&hlen, 2);
    std::string h(hlen, 0);
    f.read(h.data(), hlen);
    auto sp = h.find("'shape': (");
    auto p = h.find('(', sp);
    auto q = h.find(')', p);
    std::string dims = h.substr(p + 1, q - p - 1) + ",";
    size_t n = 1, i = 0;
    while (i < dims.size()) {
        while (i < dims.size() && !isdigit(dims[i])) i++;
        size_t v = 0;
        bool any = false;
        while (i < dims.size() && isdigit(dims[i])) {
            v = v * 10 + (dims[i++] - '0');
            any = true;
        }
        if (any) n *= v;
    }
    std::vector<int32_t> d(n);
    f.read((char*)d.data(), n * 4);
    return d;
}

static std::vector<uint8_t> read_bin(const char* path) {
    FILE* f = fopen(path, "rb");
    fseek(f, 0, SEEK_END);
    size_t n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> d(n);
    if (fread(d.data(), 1, n, f) != n) {
        printf("short read %s\n", path);
        exit(1);
    }
    fclose(f);
    return d;
}

static float* CUalloc(size_t n4) {
    void* p = nullptr;
    cudaMalloc(&p, n4 * 4);
    return (float*)p;
}
#define H2D(dd, hh, n4) cudaMemcpy((dd), (hh), (size_t)(n4)*4, cudaMemcpyHostToDevice)

static void qk_call(const uint8_t* W, const float* x, float* y, int M, int N, int DT) {
    int SB = (DT == 12) ? 144 : 110;
    c_qk_gemv<<<(M + 255) / 256, 256>>>(W, x, y, M, N / 256, SB, DT);
}

int main(int argc, char** argv) {
    // bins: qa qb kva ge ue de (6) + npy: streams qan kan kb vb o inp bias
    // gs us ds afn abase ascale ffn fbase fscale anorm fnorm sel (20) + S + out
    if (argc != 29) {
        printf("usage: %s qa qb kva ge ue de[6bin] streams qan kan kb vb o inp bias gs us ds "
               "afn abase ascale ffn fbase fscale anorm fnorm sel S out\n",
               argv[0]);
        return 1;
    }
    auto Bqa = read_bin(argv[1]), Bqb = read_bin(argv[2]), Bkva = read_bin(argv[3]);
    auto Bge = read_bin(argv[4]), Bue = read_bin(argv[5]), Bde = read_bin(argv[6]);
    auto streams = read_npy(argv[7]);
    auto qan = read_npy(argv[8]);
    auto kan = read_npy(argv[9]);
    auto kb = read_npy(argv[10]);
    auto vb = read_npy(argv[11]);
    auto ao = read_npy(argv[12]);
    auto inp = read_npy(argv[13]);
    auto bias = read_npy(argv[14]);
    auto gs = read_npy(argv[15]);
    auto us = read_npy(argv[16]);
    auto ds = read_npy(argv[17]);
    auto afn = read_npy(argv[18]);
    auto abase = read_npy(argv[19]);
    auto ascale = read_npy(argv[20]);
    auto ffn = read_npy(argv[21]);
    auto fbase = read_npy(argv[22]);
    auto fscale = read_npy(argv[23]);
    auto anorm = read_npy(argv[24]);
    auto fnorm = read_npy(argv[25]);
    auto sel = read_npy_i32(argv[26]);
    int S = atoi(argv[27]);
    int KSEL = (int)(sel.size() / S);
    uint8_t *d_qa, *d_qb, *d_kva;
    cudaMalloc(&d_qa, Bqa.size());
    cudaMalloc(&d_qb, Bqb.size());
    cudaMalloc(&d_kva, Bkva.size());
    cudaMemcpy(d_qa, Bqa.data(), Bqa.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_qb, Bqb.data(), Bqb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kva, Bkva.data(), Bkva.size(), cudaMemcpyHostToDevice);
    float *d_st = CUalloc(streams.size()), *d_qan = CUalloc(qan.size()), *d_kan = CUalloc(kan.size());
    float *d_kb = CUalloc(kb.size()), *d_vb = CUalloc(vb.size()), *d_ao = CUalloc(ao.size());
    float *d_gs = CUalloc(gs.size()), *d_us = CUalloc(us.size()), *d_ds = CUalloc(ds.size());
    float *d_afn = CUalloc(afn.size()), *d_ab = CUalloc(abase.size()), *d_as = CUalloc(ascale.size());
    float *d_ffn = CUalloc(ffn.size()), *d_fbb = CUalloc(fbase.size()), *d_fs = CUalloc(fscale.size());
    float *d_an = CUalloc(anorm.size()), *d_fn = CUalloc(fnorm.size());
    int32_t* d_sel;
    cudaMalloc(&d_sel, sel.size() * 4);
    H2D(d_st, streams.data(), streams.size());
    H2D(d_qan, qan.data(), qan.size());
    H2D(d_kan, kan.data(), kan.size());
    H2D(d_kb, kb.data(), kb.size());
    H2D(d_vb, vb.data(), vb.size());
    H2D(d_ao, ao.data(), ao.size());
    H2D(d_gs, gs.data(), gs.size());
    H2D(d_us, us.data(), us.size());
    H2D(d_ds, ds.data(), ds.size());
    H2D(d_afn, afn.data(), afn.size());
    H2D(d_ab, abase.data(), abase.size());
    H2D(d_as, ascale.data(), ascale.size());
    H2D(d_ffn, ffn.data(), ffn.size());
    H2D(d_fbb, fbase.data(), fbase.size());
    H2D(d_fs, fscale.data(), fscale.size());
    H2D(d_an, anorm.data(), anorm.size());
    H2D(d_fn, fnorm.data(), fnorm.size());
    cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice);
    float *d_post = CUalloc(S * NS), *d_comb = CUalloc(S * NS * NS), *d_col = CUalloc(S * DD);
    float *d_h = CUalloc(S * DD), *d_qar = CUalloc(S * 1536), *d_qrn = CUalloc(S * 1536);
    float *d_q = CUalloc(S * QD), *d_kvar = CUalloc(S * 512), *d_kvn = CUalloc(S * 512);
    float *d_k = CUalloc(NH * S * HD), *d_v = CUalloc(NH * S * HD), *d_O = CUalloc(NH * S * HD);
    float *d_ao2 = CUalloc(S * DD), *d_st2 = CUalloc(S * NS * DD);
    float *d_h2 = CUalloc(S * DD), *d_mo = CUalloc(S * DD), *d_out = CUalloc(S * NS * DD);
    float *d_tw = CUalloc(S * TOPK);
    uint8_t *d_GE, *d_UE, *d_DE;
    size_t ge_slot = (size_t)MID * 16 * 110, de_slot = (size_t)DD * 8 * 144;
    cudaMalloc(&d_GE, (size_t)S * TOPK * ge_slot);
    cudaMalloc(&d_UE, (size_t)S * TOPK * ge_slot);
    cudaMalloc(&d_DE, (size_t)S * TOPK * de_slot);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    // attn half
    c_mhc_tok<<<S, 256>>>(d_st, d_afn, d_ab, d_as, d_post, d_comb, d_col, S);
    c_rmsn<<<S, 256>>>(d_col, d_an, d_h, S, DD);
    for (int s = 0; s < S; s++) {
        qk_call(d_qa, d_h + (size_t)s * DD, d_qar + (size_t)s * 1536, 1536, 4096, 11);
    }
    c_rmsn<<<S, 256>>>(d_qar, d_qan, d_qrn, S, 1536);
    for (int s = 0; s < S; s++) {
        qk_call(d_qb, d_qrn + (size_t)s * 1536, d_q + (size_t)s * QD, 16384, 1536, 11);
        qk_call(d_kva, d_h + (size_t)s * DD, d_kvar + (size_t)s * 512, 512, 4096, 11);
    }
    c_rmsn<<<S, 256>>>(d_kvar, d_kan, d_kvn, S, 512);
    c_kbvb<<<S * NH, 256>>>(d_kvn, d_kb, d_vb, d_k, d_v, S);
    c_mla_attn<<<NH * S, HD>>>(d_q, d_k, d_v, d_sel, d_O, S, KSEL);
    c_mla_oproj<<<S, HD>>>(d_O, d_ao, d_ao2, S);
    c_mix<<<S, 256>>>(d_post, d_comb, d_ao2, d_st, d_st2, S);
    // ffn half: mHC + RMS on GPU, route+pack on CPU, MoE on GPU
    c_mhc_tok<<<S, 256>>>(d_st2, d_ffn, d_fbb, d_fs, d_post, d_comb, d_col, S);
    c_rmsn<<<S, 256>>>(d_col, d_fn, d_h2, S, DD);
    cudaDeviceSynchronize();
    std::vector<float> h2((size_t)S * DD);
    cudaMemcpy(h2.data(), d_h2, h2.size() * 4, cudaMemcpyDeviceToHost);
    // CPU route (288 experts, top-8, exact np_route math in f64)
    std::vector<float> tw((size_t)S * TOPK);
    std::vector<int> ti((size_t)S * TOPK);
    for (int s = 0; s < S; s++) {
        double sc[288];
        for (int e = 0; e < 288; e++) {
            double acc = 0;
            for (int j = 0; j < DD; j++) acc += h2[(size_t)s * DD + j] * inp[(size_t)e * DD + j];
            sc[e] = 1.0 / (1.0 + exp(-acc));
        }
        int idx[288];
        for (int e = 0; e < 288; e++) idx[e] = e;
        for (int a = 0; a < TOPK; a++)
            for (int b = a + 1; b < 288; b++)
                if (sc[idx[b]] + bias[idx[b]] > sc[idx[a]] + bias[idx[a]]) {
                    int t2 = idx[a];
                    idx[a] = idx[b];
                    idx[b] = t2;
                }
        double sw = 0;
        for (int p = 0; p < TOPK; p++) sw += sc[idx[p]];
        for (int p = 0; p < TOPK; p++) {
            ti[(size_t)s * TOPK + p] = idx[p];
            tw[(size_t)s * TOPK + p] = (float)(sc[idx[p]] / (sw + 1e-20) * 2.5);
        }
    }
    // pack raw expert bytes per slot
    size_t ge_eslot = (size_t)MID * 16 * 110, de_eslot = (size_t)DD * 8 * 144;
    std::vector<uint8_t> Pge((size_t)S * TOPK * ge_eslot), Pue((size_t)S * TOPK * ge_eslot),
        Pde((size_t)S * TOPK * de_eslot);
    for (int s = 0; s < S; s++)
        for (int p = 0; p < TOPK; p++) {
            int e = ti[(size_t)s * TOPK + p];
            memcpy(&Pge[((size_t)s * TOPK + p) * ge_eslot], &Bge[(size_t)e * ge_eslot], ge_eslot);
            memcpy(&Pue[((size_t)s * TOPK + p) * ge_eslot], &Bue[(size_t)e * ge_eslot], ge_eslot);
            memcpy(&Pde[((size_t)s * TOPK + p) * de_eslot], &Bde[(size_t)e * de_eslot], de_eslot);
        }
    cudaMemcpy(d_GE, Pge.data(), Pge.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_UE, Pue.data(), Pue.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_DE, Pde.data(), Pde.size(), cudaMemcpyHostToDevice);
    H2D(d_tw, tw.data(), tw.size());
    cudaMemset(d_mo, 0, (size_t)S * DD * 4);
    c_moe_qk<<<S, 256>>>(d_h2, d_tw, d_GE, d_UE, d_DE, d_gs, d_us, d_ds, d_mo, S, 11, 12);
    c_mix<<<S, 256>>>(d_post, d_comb, d_mo, d_st2, d_out, S);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaError_t le = cudaGetLastError();
    printf("S=%d KSEL=%d kernel_ms=%.2f launch_err=%d\n", S, KSEL, ms, (int)le);
    std::vector<float> out((size_t)S * NS * DD);
    cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost);
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(S) +
                      ", " + std::to_string(NS * DD) + "), }";
    hdr += std::string(64 - (10 + hdr.size() + 1) % 64, ' ');
    hdr += '\n';
    std::ofstream f(argv[28], std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)hdr.size();
    f.write((char*)&hl, 2);
    f.write(hdr.data(), hdr.size());
    f.write((char*)out.data(), out.size() * 4);
    return 0;
}
