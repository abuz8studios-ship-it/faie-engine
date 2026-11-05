// S1-CUDA-5: full KDA+dense block on GPU (real blk.0) vs n_block.
// Composition: mHC + RMS + QK-projections + conv + KDA recurrence +
// mix + mHC + RMS + dense + mix. QK used for standalone projections;
// fused weights (oproj/dense/mHC) host-dequantized (small).
// Gate: allclose 1e-3 vs n_block (composition honest bar).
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
#define HD 128
#define DD 4096
#define QD 8192
#define NS 4
#define MD 12288

// ---- QK dots (copied from proven qk_gemv.cu, incl. sm_120 memcpy fix) ----
__device__ float b_dot_q8_0(const uint8_t* sb, const float* x) {
    float d = __half2float(((const __half*)sb)[0]);
    float acc = 0;
    for (int i = 0; i < 32; i++) acc += ((const int8_t*)(sb + 2))[i] * d * x[i];
    return acc;
}

__device__ float b_dot_q3_k(const uint8_t* sb, const float* x) {
    const uint8_t* hm = sb;
    const uint8_t* qs = sb + 32;
    const uint8_t* sc = sb + 96;
    float d = __half2float(((const __half*)(sb + 108))[0]);
    uint32_t a0, a1, a2;
    memcpy(&a0, sc, 4);
    memcpy(&a1, sc + 4, 4);
    memcpy(&a2, sc + 8, 4);
    uint32_t n0 = (a0 & 0x0F0F0F0F) | (((a2 >> 0) & 0x03030303) << 4);
    uint32_t n1 = (a1 & 0x0F0F0F0F) | (((a2 >> 2) & 0x03030303) << 4);
    uint32_t n2 = ((a0 >> 4) & 0x0F0F0F0F) | (((a2 >> 4) & 0x03030303) << 4);
    uint32_t n3 = ((a1 >> 4) & 0x0F0F0F0F) | (((a2 >> 6) & 0x03030303) << 4);
    uint32_t s32[4] = {n0, n1, n2, n3};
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

__device__ void b_k4_scales_mins(const uint8_t* sc, uint8_t* scales, uint8_t* mins) {
    uint32_t u0, u1, u2;
    memcpy(&u0, sc, 4);
    memcpy(&u1, sc + 4, 4);
    memcpy(&u2, sc + 8, 4);
    uint32_t t3 = ((u2 >> 4) & 0x0F0F0F0F) | (((u1 >> 6) & 0x03030303) << 4);
    uint32_t t1 = (u2 & 0x0F0F0F0F) | (((u0 >> 6) & 0x03030303) << 4);
    uint32_t t0 = u0 & 0x3F3F3F3F, t2 = u1 & 0x3F3F3F3F;
    uint32_t* s32 = (uint32_t*)scales;
    uint32_t* m32 = (uint32_t*)mins;
    s32[0] = t0;
    s32[1] = t1;
    m32[0] = t2;
    m32[1] = t3;
}

__device__ float b_dot_q5_k(const uint8_t* sb, const float* x) {
    float d = __half2float(((const __half*)sb)[0]);
    float dmin = __half2float(((const __half*)sb)[1]);
    const uint8_t* qs = sb + 4;
    const uint8_t* qh = sb + 132;
    uint8_t scales[8], mins[8];
    b_k4_scales_mins(sb + 164, scales, mins);
    float acc = 0;
    int m = 1;
    for (int j = 0; j < 4; j++) {
        int g0b = j * 2, g1b = j * 2 + 1;
        for (int i = 0; i < 32; i++) {
            int lo = (qs[j * 32 + i] & 0xF) + ((qh[i] & m) ? 16 : 0);
            int g0 = g0b + (i >> 5);
            acc += (d * scales[g0] * lo - dmin * mins[g0]) * x[j * 64 + i];
        }
        m <<= 1;
        for (int i = 0; i < 32; i++) {
            int hi = (qs[j * 32 + i] >> 4) + ((qh[i] & m) ? 16 : 0);
            int g1 = g1b + (i >> 5);
            acc += (d * scales[g1] * hi - dmin * mins[g1]) * x[j * 64 + 32 + i];
        }
        m <<= 1;
    }
    return acc;
}

__device__ float b_dot_q6_k(const uint8_t* sb, const float* x) {
    const uint8_t* ql = sb;
    const uint8_t* qh = sb + 128;
    const int8_t* scales = (const int8_t*)(sb + 192);
    float d = __half2float(((const __half*)(sb + 208))[0]);
    float acc = 0;
    for (int j = 0; j < 2; j++) {
        int o = j * 128;
        int sb0 = j * 8;
        for (int i = 0; i < 32; i++) {
            int h = qh[j * 32 + i];
            int a0 = ql[j * 64 + i], a1 = ql[j * 64 + 32 + i];
            int ii = i >> 4;
            acc += d * scales[sb0 + ii] * (((a0 & 0xF) | (((h >> 0) & 3) << 4)) - 32) * x[o + i];
            acc += d * scales[sb0 + 2 + ii] * (((a1 & 0xF) | (((h >> 2) & 3) << 4)) - 32) *
                   x[o + 32 + i];
            acc += d * scales[sb0 + 4 + ii] * (((a0 >> 4) | (((h >> 4) & 3) << 4)) - 32) *
                   x[o + 64 + i];
            acc += d * scales[sb0 + 6 + ii] * (((a1 >> 4) | (((h >> 6) & 3) << 4)) - 32) *
                   x[o + 96 + i];
        }
    }
    return acc;
}

__device__ float b_dot_q4_k(const uint8_t* sb, const float* x) {
    float d = __half2float(((const __half*)sb)[0]);
    float dmin = __half2float(((const __half*)sb)[1]);
    uint8_t scales[8], mins[8];
    b_k4_scales_mins(sb + 4, scales, mins);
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

__global__ void b_qk_gemv(const uint8_t* __restrict__ W, const float* __restrict__ x,
                          float* __restrict__ y, int M, int NB, int SB_BYTES, int SB_ELEMS, int DT) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const uint8_t* wr = W + (size_t)row * NB * SB_BYTES;
    float acc = 0;
    for (int b = 0; b < NB; b++) {
        const uint8_t* sb = wr + (size_t)b * SB_BYTES;
        const float* xb = x + (size_t)b * SB_ELEMS;
        if (DT == 8) acc += b_dot_q8_0(sb, xb);
        else if (DT == 12) acc += b_dot_q4_k(sb, xb);
        else if (DT == 13) acc += b_dot_q5_k(sb, xb);
        else if (DT == 14) acc += b_dot_q6_k(sb, xb);
        else acc += b_dot_q3_k(sb, xb);
    }
    y[row] = acc;
}

// ---- RMS (f64 var, matches n_rms) ----
__global__ void b_rms(const float* __restrict__ x, const float* __restrict__ w,
                      float* __restrict__ o, int S) {
    int s = blockIdx.x;
    int r = threadIdx.x;
    if (s >= S || r >= 256) return;
    __shared__ double vs;
    const float* xs = x + (size_t)s * DD;
    if (r == 0) {
        double ss = 0;
        for (int i = 0; i < DD; i++) {
            double v = xs[i];
            ss += v * v;
        }
        vs = ss / DD + 1e-5;
    }
    __syncthreads();
    double inv = 1.0 / sqrt(vs);
    for (int i = r; i < DD; i += 256) o[(size_t)s * DD + i] = (float)(xs[i] * inv) * w[i];
}

// ---- KDA conv+silu+l2norm (streams Q,K + V passthrough) ----
__global__ void b_kda_conv(const float* __restrict__ P, const float* __restrict__ cw,
                           float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ vv,
                           int S) {
    // grid: S*3 blocks (s, stream 0=Q 1=K 2=V), 256 threads.
    int b = blockIdx.x;
    int s = b / 3, st = b % 3;
    int r = threadIdx.x;
    if (s >= S || r >= 256) return;
    __shared__ float cv[QD], nm[NH];
    const float* Ps = P + ((size_t)s * 3 + st) * QD;
    const float* cws = cw + (size_t)st * QD * 4;
    // causal conv k=4 over time (S steps available: index s2 = s-3+p)
    for (int ii = 0; ii < 32; ii++) {
        int c = r * 32 + ii;
        float acc = 0;
        for (int p = 0; p < 4; p++) {
            int s2 = s - 3 + p;
            float xv = 0;
            if (s2 >= 0) xv = P[(((size_t)s2 * 3 + st) * QD) + c];
            acc += cws[c * 4 + p] * xv;
        }
        cv[c] = acc / (1.0f + expf(-acc));
    }
    __syncthreads();
    if (st == 2) {
        for (int i = r; i < QD; i += 256) vv[(size_t)s * QD + i] = cv[i];
        return;
    }
    if (r < NH) {
        double ss = 0;
        for (int d = 0; d < HD; d++) {
            double v = cv[r * HD + d];
            ss += v * v;
        }
        nm[r] = 1.0f / sqrtf((float)(ss + 1e-6));
    }
    __syncthreads();
    float* out = (st == 0) ? qn : kn;
    float sc = (st == 0) ? 0.08838834734637419f : 1.0f;  // DH**-0.5 for Q
    for (int i = r; i < QD; i += 256) out[(size_t)s * QD + i] = cv[i] * nm[i / HD] * sc;
}

// ---- KDA elem: beta sigmoid + gfin assembly ----
__global__ void b_kda_elem(const float* __restrict__ beta_raw, const float* __restrict__ fb_out,
                           const float* __restrict__ dt, const float* __restrict__ A,
                           float* __restrict__ beta, float* __restrict__ gfin, int S) {
    int s = blockIdx.x;
    int r = threadIdx.x;
    if (s >= S || r >= 128) return;
    if (r < NH) beta[(size_t)s * NH + r] = 1.0f / (1.0f + expf(-beta_raw[(size_t)s * NH + r]));
    for (int ii = 0; ii < 64; ii++) {
        int i = r * 64 + ii;
        int h = i / HD;
        float dec = expf(A[h]);
        float g = dec * (fb_out[(size_t)s * QD + i] + dt[i]);
        gfin[(size_t)s * QD + i] = -5.0f / (1.0f + expf(-g));
    }
}

// ---- KDA recurrence + gated norm + o_proj (copied from proven kda_cuda.cu) ----
__global__ void b_glm_kda(const float* __restrict__ q, const float* __restrict__ k,
                          const float* __restrict__ v, const float* __restrict__ beta,
                          const float* __restrict__ gg, const float* __restrict__ gate,
                          const float* __restrict__ onorm, const float* __restrict__ oproj,
                          float* __restrict__ out, float* __restrict__ state, int T) {
    int h = blockIdx.x;
    int r = threadIdx.x;
    if (h >= NH || r >= HD) return;
    __shared__ float kv[HD], dv[HD], ov[HD], red[HD];
    float* S = state + (size_t)h * HD * HD;
    for (int t = 0; t < T; t++) {
        const float* kh = k + ((size_t)t * NH + h) * HD;
        const float* qh = q + ((size_t)t * NH + h) * HD;
        const float* vh = v + ((size_t)t * NH + h) * HD;
        float b = beta[(size_t)t * NH + h];
        const float* gh = gg + ((size_t)t * NH + h) * HD;
        for (int c = 0; c < HD; c++) S[c * HD + r] *= expf(gh[c]);
        __syncthreads();
        float acc = 0;
        for (int c = 0; c < HD; c++) acc += S[c * HD + r] * kh[c];
        kv[r] = acc;
        __syncthreads();
        float dl = (vh[r] - kv[r]) * b;
        dv[r] = dl;
        __syncthreads();
        for (int c = 0; c < HD; c++) S[c * HD + r] += kh[c] * dv[r];
        __syncthreads();
        acc = 0;
        for (int c = 0; c < HD; c++) acc += S[c * HD + r] * qh[c];
        ov[r] = acc;
        __syncthreads();
        float sq = ov[r] * ov[r];
        red[r] = sq;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (r < s) red[r] += red[r + s];
            __syncthreads();
        }
        float inv = 1.0f / sqrtf(red[0] / HD + 1e-5f);
        float gsig = 1.0f / (1.0f + expf(-gate[((size_t)t * NH + h) * HD + r]));
        float on = ov[r] * inv * onorm[r] * gsig;
        ov[r] = on;
        __syncthreads();
        float* ot = out + (size_t)t * DD;
        for (int j = 0; j < 32; j++) {
            int c = r * 32 + j;
            float acc_o = 0;
            for (int rr = 0; rr < HD; rr++) acc_o += ov[rr] * oproj[(size_t)c * QD + h * HD + rr];
            atomicAdd(&ot[c], acc_o);
        }
        __syncthreads();
    }
}

// ---- mHC (copied from proven mhc_cuda.cu, outputs only) ----
#define ITERS 20
__global__ void b_mhc_tok(const float* __restrict__ streams, const float* __restrict__ fn,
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

// ---- dense (copied from proven dense_cuda.cu) ----
__global__ void b_dense_gu(const float* __restrict__ hs, const float* __restrict__ g,
                           const float* __restrict__ u, float* __restrict__ H, int S) {
    int t = blockIdx.x;
    int r = threadIdx.x;
    if (t >= S || r >= 256) return;
    const float* x = hs + (size_t)t * DD;
    float* h = H + (size_t)t * MD;
    for (int ii = 0; ii < 48; ii++) {
        int i = r * 48 + ii;
        float gv = 0, uv = 0;
        const float* gr = g + (size_t)i * DD;
        const float* ur = u + (size_t)i * DD;
        for (int j = 0; j < DD; j++) { gv += x[j] * gr[j]; uv += x[j] * ur[j]; }
        gv = fminf(gv, 10.0f);
        uv = fminf(fmaxf(uv, -10.0f), 10.0f);
        h[i] = (gv / (1.0f + expf(-gv))) * uv;
    }
}

__global__ void b_dense_dn(const float* __restrict__ H, const float* __restrict__ d,
                           float* __restrict__ out, int S) {
    int t = blockIdx.x;
    int r = threadIdx.x;
    if (t >= S || r >= 256) return;
    const float* h = H + (size_t)t * MD;
    float* ot = out + (size_t)t * DD;
    for (int jj = 0; jj < 16; jj++) {
        int c = r * 16 + jj;
        float acc = 0;
        const float* dc = d + (size_t)c * MD;
        for (int i = 0; i < MD; i++) acc += h[i] * dc[i];
        ot[c] = acc;
    }
}

// Grid-exploded dense (bit-identical): rows/cols across the full GPU.
// gu: grid (S*48, 256): block -> (t, rowgroup g of 48); dn: grid (S*16, 256).
__global__ void b_dense_gu_x(const float* __restrict__ hs, const float* __restrict__ g,
                             const float* __restrict__ u, float* __restrict__ H, int S) {
    int b = blockIdx.x;
    int r = threadIdx.x;
    int t = b / 48, gg = b % 48;
    if (t >= S || r >= 256) return;
    __shared__ float X[DD];
    for (int i = r; i < DD; i += 256) X[i] = hs[(size_t)t * DD + i];
    __syncthreads();
    int i = gg * 256 + r;
    float gv = 0, uv = 0;
    const float* gr = g + (size_t)i * DD;
    const float* ur = u + (size_t)i * DD;
    for (int j = 0; j < DD; j++) { gv += X[j] * gr[j]; uv += X[j] * ur[j]; }
    gv = fminf(gv, 10.0f);
    uv = fminf(fmaxf(uv, -10.0f), 10.0f);
    H[(size_t)t * MD + i] = (gv / (1.0f + expf(-gv))) * uv;
}

__global__ void b_dense_dn_x(const float* __restrict__ H, const float* __restrict__ d,
                             float* __restrict__ out, int S) {
    int b = blockIdx.x;
    int r = threadIdx.x;
    int t = b / 16, gg = b % 16;
    if (t >= S || r >= 256) return;
    int c = gg * 256 + r;
    float acc = 0;
    const float* dc = d + (size_t)c * MD;
    const float* h = H + (size_t)t * MD;
    for (int i = 0; i < MD; i++) acc += h[i] * dc[i];
    out[(size_t)t * DD + c] = acc;
}

// ---- hyper-connection mix: out = post*h + comb^T @ res ----
__global__ void b_mix(const float* __restrict__ post, const float* __restrict__ comb,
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
#define CU(p, n4) CUalloc(n4)
#define H2D(dd, hh, n4) cudaMemcpy((dd), (hh), (size_t)(n4)*4, cudaMemcpyHostToDevice)

static void qk_call(const uint8_t* W, const float* x, float* y, int M, int N, int DT) {
    int SB = (DT == 8) ? 34 : (DT == 12) ? 144 : (DT == 13) ? 176 : 110;
    int SE = (DT == 8) ? 32 : 256;
    b_qk_gemv<<<(M + 255) / 256, 256>>>(W, x, y, M, N / SE, SB, SE, DT);
}

int main(int argc, char** argv) {
    // 8 .bin (q k v beta fa fb ga gb) + 20 .npy + S + out = 31 args
    // npy order: streams conv A dt onorm oproj afn abase ascale ffn fbase
    //            fscale anorm fnorm g u d gate_dummy(0) x2 x3
    if (argc != 36) {
        printf("usage: %s q.k.v.beta.fa.fb.ga.gb[8bin] streams conv A dt onorm oproj afn abase "
               "ascale ffn fbase fscale anorm fnorm g u d DTq DTk DTv DTb DTfa DTfb DTga DTgb S out\n",
               argv[0]);
        return 1;
    }
    auto b_q = read_bin(argv[1]);
    auto b_k = read_bin(argv[2]);
    auto b_v = read_bin(argv[3]);
    auto b_beta = read_bin(argv[4]);
    auto b_fa = read_bin(argv[5]);
    auto b_fb = read_bin(argv[6]);
    auto b_ga = read_bin(argv[7]);
    auto b_gb = read_bin(argv[8]);
    auto streams = read_npy(argv[9]);
    auto conv = read_npy(argv[10]);
    auto fA = read_npy(argv[11]);
    auto fdt = read_npy(argv[12]);
    auto onorm = read_npy(argv[13]);
    auto oproj = read_npy(argv[14]);
    auto afn = read_npy(argv[15]);
    auto abase = read_npy(argv[16]);
    auto ascale = read_npy(argv[17]);
    auto ffn = read_npy(argv[18]);
    auto fbase = read_npy(argv[19]);
    auto fscale = read_npy(argv[20]);
    auto anorm = read_npy(argv[21]);
    auto fnorm = read_npy(argv[22]);
    auto dg = read_npy(argv[23]);
    auto du = read_npy(argv[24]);
    auto dd = read_npy(argv[25]);
    int DTq = atoi(argv[26]), DTk = atoi(argv[27]), DTv = atoi(argv[28]), DTb = atoi(argv[29]);
    int DTfa = atoi(argv[30]), DTfb = atoi(argv[31]), DTga = atoi(argv[32]), DTgb = atoi(argv[33]);
    int S = atoi(argv[34]);
    // push weights
    uint8_t *d_qW, *d_kW, *d_vW, *d_betaW, *d_faW, *d_fbW, *d_gaW, *d_gbW;
    cudaMalloc(&d_qW, b_q.size());
    cudaMalloc(&d_kW, b_k.size());
    cudaMalloc(&d_vW, b_v.size());
    cudaMalloc(&d_betaW, b_beta.size());
    cudaMalloc(&d_faW, b_fa.size());
    cudaMalloc(&d_fbW, b_fb.size());
    cudaMalloc(&d_gaW, b_ga.size());
    cudaMalloc(&d_gbW, b_gb.size());
    cudaMemcpy(d_qW, b_q.data(), b_q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kW, b_k.data(), b_k.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vW, b_v.data(), b_v.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_betaW, b_beta.data(), b_beta.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_faW, b_fa.data(), b_fa.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fbW, b_fb.data(), b_fb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gaW, b_ga.data(), b_ga.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gbW, b_gb.data(), b_gb.size(), cudaMemcpyHostToDevice);
    float *d_st = (float*)CU(0, streams.size()), *d_conv = (float*)CU(0, conv.size());
    float *d_A = (float*)CU(0, fA.size()), *d_dt = (float*)CU(0, fdt.size());
    float *d_on = (float*)CU(0, onorm.size()), *d_op = (float*)CU(0, oproj.size());
    float *d_afn = (float*)CU(0, afn.size()), *d_ab = (float*)CU(0, abase.size()),
          *d_as = (float*)CU(0, ascale.size());
    float *d_ffn = (float*)CU(0, ffn.size()), *d_fbb = (float*)CU(0, fbase.size()),
          *d_fs = (float*)CU(0, fscale.size());
    float *d_an = (float*)CU(0, anorm.size()), *d_fn = (float*)CU(0, fnorm.size());
    float *d_dg = (float*)CU(0, dg.size()), *d_du = (float*)CU(0, du.size()),
          *d_dd = (float*)CU(0, dd.size());
    H2D(d_st, streams.data(), streams.size());
    H2D(d_conv, conv.data(), conv.size());
    H2D(d_A, fA.data(), fA.size());
    H2D(d_dt, fdt.data(), fdt.size());
    H2D(d_on, onorm.data(), onorm.size());
    H2D(d_op, oproj.data(), oproj.size());
    H2D(d_afn, afn.data(), afn.size());
    H2D(d_ab, abase.data(), abase.size());
    H2D(d_as, ascale.data(), ascale.size());
    H2D(d_ffn, ffn.data(), ffn.size());
    H2D(d_fbb, fbase.data(), fbase.size());
    H2D(d_fs, fscale.data(), fscale.size());
    H2D(d_an, anorm.data(), anorm.size());
    H2D(d_fn, fnorm.data(), fnorm.size());
    H2D(d_dg, dg.data(), dg.size());
    H2D(d_du, du.data(), du.size());
    H2D(d_dd, dd.data(), dd.size());
    // activations
    float *d_post = (float*)CU(0, S * NS), *d_comb = (float*)CU(0, S * NS * NS),
          *d_col = (float*)CU(0, S * DD);
    float *d_h = (float*)CU(0, S * DD), *d_P = (float*)CU(0, S * 3 * QD);
    float *d_braw = (float*)CU(0, S * NH), *d_fa = (float*)CU(0, S * 128),
          *d_fbo = (float*)CU(0, S * QD);
    float *d_gao = (float*)CU(0, S * 128), *d_gbo = (float*)CU(0, S * QD);
    float *d_qn = (float*)CU(0, S * QD), *d_kn = (float*)CU(0, S * QD), *d_vv = (float*)CU(0, S * QD);
    float *d_bet = (float*)CU(0, S * NH), *d_gfin = (float*)CU(0, S * QD);
    float *d_ko = (float*)CU(0, S * DD), *d_state = (float*)CU(0, NH * HD * HD);
    float *d_st2 = (float*)CU(0, S * NS * DD), *d_dH = (float*)CU(0, S * MD);
    float *d_do = (float*)CU(0, S * DD), *d_out = (float*)CU(0, S * NS * DD);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    // attn half
    b_mhc_tok<<<S, 256>>>(d_st, d_afn, d_ab, d_as, d_post, d_comb, d_col, S);
    b_rms<<<S, 256>>>(d_col, d_an, d_h, S);
    for (int s = 0; s < S; s++) {
        const float* h = d_h + (size_t)s * DD;
        qk_call(d_qW, h, d_P + ((size_t)s * 3 + 0) * QD, 8192, 4096, DTq);
        qk_call(d_kW, h, d_P + ((size_t)s * 3 + 1) * QD, 8192, 4096, DTk);
        qk_call(d_vW, h, d_P + ((size_t)s * 3 + 2) * QD, 8192, 4096, DTv);
        qk_call(d_betaW, h, d_braw + (size_t)s * NH, 64, 4096, DTb);
        qk_call(d_faW, h, d_fa + (size_t)s * 128, 128, 4096, DTfa);
        qk_call(d_fbW, d_fa + (size_t)s * 128, d_fbo + (size_t)s * QD, 8192, 128, DTfb);
        qk_call(d_gaW, h, d_gao + (size_t)s * 128, 128, 4096, DTga);
        qk_call(d_gbW, d_gao + (size_t)s * 128, d_gbo + (size_t)s * QD, 8192, 128, DTgb);
    }
    b_kda_conv<<<S * 3, 256>>>(d_P, d_conv, d_qn, d_kn, d_vv, S);
    b_kda_elem<<<S, 128>>>(d_braw, d_fbo, d_dt, d_A, d_bet, d_gfin, S);
    cudaMemset(d_ko, 0, (size_t)S * DD * 4);
    cudaMemset(d_state, 0, (size_t)NH * HD * HD * 4);
    b_glm_kda<<<NH, HD>>>(d_qn, d_kn, d_vv, d_bet, d_gfin, d_gbo, d_on, d_op, d_ko, d_state, S);
    b_mix<<<S, 256>>>(d_post, d_comb, d_ko, d_st, d_st2, S);
    // ffn half
    b_mhc_tok<<<S, 256>>>(d_st2, d_ffn, d_fbb, d_fs, d_post, d_comb, d_col, S);
    b_rms<<<S, 256>>>(d_col, d_fn, d_h, S);
    b_dense_gu<<<S, 256>>>(d_h, d_dg, d_du, d_dH, S);
    b_dense_dn<<<S, 256>>>(d_dH, d_dd, d_do, S);
    b_mix<<<S, 256>>>(d_post, d_comb, d_do, d_st2, d_out, S);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaError_t le = cudaGetLastError();
    printf("S=%d kernel_ms=%.2f launch_err=%d\n", S, ms, (int)le);
    std::vector<float> out((size_t)S * NS * DD);
    cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost);
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(S) +
                      ", " + std::to_string(NS * DD) + "), }";
    hdr += std::string(64 - (10 + hdr.size() + 1) % 64, ' ');
    hdr += '\n';
    std::ofstream f(argv[35], std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)hdr.size();
    f.write((char*)&hl, 2);
    f.write(hdr.data(), hdr.size());
    f.write((char*)out.data(), out.size() * 4);
    return 0;
}
