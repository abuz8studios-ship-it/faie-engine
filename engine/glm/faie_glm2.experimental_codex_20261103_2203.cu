// FAIE-GLM stage 2: GLM-5.3-Flash Q3_K_M decode on FAIE2-FN's skeleton (Windows native, RTX 5090, sm_120).
//
// Math: FAIE-GLM v0 (serve/packs/glm/faie_glm.cu, every kernel gated against numpy; chain 13041 -> 220 16 198 16 13
// 154822 54445 8607). Machinery: FAIE2-FN's tiled quantized GEMV, split-K and PDL launches (faie_core.cuh, copied by
// line range), Q3_K added. What v0 did on the CPU now runs on the GPU: mHC coefficients + Sinkhorn, router top-8,
// RMS norms. MLA runs absorbed (q_hat = k_b^T q against the 512-wide latent cache; ctx through v_b), so the cache is
// 512 floats per token per MLA layer. Every non-expert weight stays quantized in VRAM, tiled.
// Routed experts (stage 1): all computed by the CPU lane in place from the mapped GGUF (glm_cpu.cpp), handed off
// through a pinned, mapped job block with system-scope release/acquire counters (FN's HopSync pattern).
// Stage 2 adds the VRAM expert slots (FN's pointer-table expert kernels); stage 3 the second GPU.
//
// Contexts up to 2051 tokens only: the DSA indexer keeps 512 pools of 4 + 3 tail tokens, so below that it selects
// every visible token and attention is plain causal attention (faie_indexer.h). The GPU indexer is a later stage.
//
//   faie_glm2.exe <ids.csv> <new_tokens>        greedy; prints ids and decode tok/s
//   env G2_DUMP=1   residual streams after every layer of the first position -> _g2_Lxx.npy (vs v0's _fg_Lxx.npy)
//   env G2_GRAPH=0  launch kernels directly instead of replaying one CUDA graph per forward
//   env G2_ZC       f0[,f1]: GPU i computes the share f_i of the cold experts straight from RAM (zero-copy)
//   env G2_CHUNK    prompt tokens per forward (default 8 = batched prefill; 1 = the token-by-token path)
//   env G2_THREADS  CPU lane threads (default 24: 8 -> 24 took the 368-token prefill 22.0 -> 29.9 tok/s, 2026-11-03)

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "fn_tables.cuh"

constexpr int D = 4096;     // hidden
constexpr int FFE = 2048;   // routed / shared expert hidden
constexpr int NEU = 8;      // experts per token
constexpr int GW = 8;       // tokens per GEMV launch (FN plan constant)
constexpr int MAXT = 8;     // tokens per forward (FN plan constant)
constexpr int MAXR = 2 * MAXT;  // rows of one forward: prompt chunks and one decode token of each running lane
                                // (a GEMV launch takes MAXT rows; more rows run as a second launch)

#include "faie_core.cuh"
#include "faie_glm_loader.h"
#include "glm_cpu.h"
static_assert(MAXR <= GLM_CPU_ROWS, "the CPU lane's job carries every row of a forward");

constexpr int NL = 45, NS = 4, HCD = NS * D, NE = 288, NMIX = 24;
constexpr int KH = 64, KHD = 128, KQD = KH * KHD;                     // KDA heads
constexpr int MH = 64, MHD = 256, MQ = MH * MHD, QA = 1536, KVL = 512;  // MLA
constexpr int DFF = 12288, VOCAB = 154880;
constexpr int MAXCTX = 2051;    // indexer-free limit (see above)
constexpr int SCORE_BLOCKS = 128;

static bool is_mla(int il) { return il % 4 == 3; }
// Rows: one forward carries n <= MAXR rows; row r is token tok[r] of lane row_lane[r] at position row_pos[r]. Rows of one
// lane are consecutive positions in row order (a prompt chunk); the recurrent (KDA) state is scanned row by row and the
// MLA cache row of every row is written before any row attends, so a row sees exactly the positions <= its own.
constexpr size_t S_LANE = (size_t) KH * KHD * KHD, HIST_LANE = (size_t) 3 * KQD * 3, CACHE_LANE = (size_t) MAXCTX * KVL;
static int g_lanes = 1;
static bool is_dense(int il) { return il < 3; }

// ---------------------------------------------------------------------------------------------
// kernels

// st[row][n][c] = embedding row of the row's token (all four streams), Q3_K row dequantized; tok is host-mapped
__global__ void k_embed(const uint8_t * __restrict__ E, const int * tok, float * __restrict__ st) {
    const int g = threadIdx.x;  // 128 groups of 32; one block per row
    const uint8_t * row = E + (size_t) (((volatile const int *) tok)[blockIdx.x]) * (D / 256 * 110);
    st += (size_t) blockIdx.x * HCD;
    float v[32];
    dq32<T_Q3_K>(row, g, v);
#pragma unroll
    for (int j = 0; j < 32; ++j)
#pragma unroll
        for (int n = 0; n < NS; ++n) st[n * D + g * 32 + j] = v[j];
}

template <int NW> __device__ double block_sum_d(double v, double * red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    double r = l < NW ? red[l] : 0.0;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
    return r;
}

// mHC read (v0's fg_mhc_cpu on the GPU, fp64 like v0): inv = rsqrt(mean st^2 + 1e-5); cw = (fn . st) * inv;
// pre = sigmoid(cw[0:4] s0 + b) + 1e-6, post = 2 sigmoid(cw[4:8] s1 + b), comb = Sinkhorn(softmax rows of cw[8:24] s2 + b);
// h = rms(sum_n pre[n] st[n]) * w.   One block of 1024 threads per row.
__global__ void __launch_bounds__(1024) k_mhc(const float * __restrict__ st, const float * __restrict__ cwraw,
                                              const float * __restrict__ base, const float * __restrict__ scale,
                                              const float * __restrict__ nw, float * __restrict__ post,
                                              float * __restrict__ comb, float * __restrict__ h) {
    __shared__ double red[32];
    __shared__ double pre_s[NS];
    __shared__ double inv_s;
    const int t = threadIdx.x, rw = blockIdx.x;   // one block per row
    st += (size_t) rw * HCD;
    cwraw += (size_t) rw * NMIX;
    post += (size_t) rw * NS;
    comb += (size_t) rw * NS * NS;
    h += (size_t) rw * D;
    double ss = 0;
    for (int i = t; i < HCD; i += 1024) {
        const double x = st[i];
        ss += x * x;
    }
    ss = block_sum_d<32>(ss, red);
    if (t == 0) {
        const double inv = 1.0 / sqrt(ss / HCD + 1e-5);
        double cw[NMIX];
        for (int o = 0; o < NMIX; ++o) cw[o] = (double) cwraw[o] * inv;
        const double s0 = scale[0], s1 = scale[1], s2 = scale[2];
        double cb[4][4], mx = -1e300;
        for (int n = 0; n < 4; ++n) {
            pre_s[n] = 1.0 / (1.0 + exp(-(cw[n] * s0 + base[n]))) + 1e-6;
            post[n] = (float) (2.0 / (1.0 + exp(-(cw[4 + n] * s1 + base[4 + n]))));
        }
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                cb[a][b] = cw[8 + a * 4 + b] * s2 + base[8 + a * 4 + b];
                if (cb[a][b] > mx) mx = cb[a][b];
            }
        for (int a = 0; a < 4; ++a) {
            double se = 0;
            for (int b = 0; b < 4; ++b) { cb[a][b] = exp(cb[a][b] - mx); se += cb[a][b]; }
            for (int b = 0; b < 4; ++b) cb[a][b] = cb[a][b] / se + 1e-6;
        }
        for (int b = 0; b < 4; ++b) {
            double cs = 0;
            for (int a = 0; a < 4; ++a) cs += cb[a][b];
            for (int a = 0; a < 4; ++a) cb[a][b] /= cs + 1e-6;
        }
        for (int it = 0; it < 19; ++it) {
            for (int a = 0; a < 4; ++a) {
                double rs = 0;
                for (int b = 0; b < 4; ++b) rs += cb[a][b];
                for (int b = 0; b < 4; ++b) cb[a][b] /= rs + 1e-6;
            }
            for (int b = 0; b < 4; ++b) {
                double cs = 0;
                for (int a = 0; a < 4; ++a) cs += cb[a][b];
                for (int a = 0; a < 4; ++a) cb[a][b] /= cs + 1e-6;
            }
        }
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) comb[a * 4 + b] = (float) cb[a][b];
    }
    __syncthreads();
    float colv[4];
    double ss2 = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = t + k * 1024;
        double acc = 0;
        for (int n = 0; n < NS; ++n) acc += pre_s[n] * st[n * D + c];
        colv[k] = (float) acc;
        ss2 += (double) colv[k] * colv[k];
    }
    ss2 = block_sum_d<32>(ss2, red);
    if (t == 0) inv_s = 1.0 / sqrt(ss2 / D + 1e-5);
    __syncthreads();
    const double inv2 = inv_s;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = t + k * 1024;
        h[c] = (float) (colv[k] * inv2) * nw[c];
    }
}

// out[n][c] = post[n] o[c] + sum_m comb[m][n] res[m][c]   (v0's b_mix)
__global__ void k_mix(const float * __restrict__ post, const float * __restrict__ comb, const float * __restrict__ o,
                      const float * __restrict__ res, float * __restrict__ out) {
    const int c = blockIdx.x * 256 + threadIdx.x, rw = blockIdx.y;   // grid (D / 256, rows)
    post += rw * NS;
    comb += rw * NS * NS;
    o += (size_t) rw * D;
    res += (size_t) rw * HCD;
    out += (size_t) rw * HCD;
    const float hv = o[c];
#pragma unroll
    for (int n = 0; n < NS; ++n) {
        float acc = post[n] * hv;
#pragma unroll
        for (int m = 0; m < NS; ++m) acc += comb[m * NS + n] * res[m * D + c];
        out[n * D + c] = acc;
    }
}

// y = (x * rsqrt(mean x^2 + 1e-5)) * w, fp64 variance (v0's c_rmsn), one block per row (x and y row strides xs, ys);
// with pos, y is the latent cache: the row lands at lane[r] * lstride + pos[r] * ys
__global__ void k_rmsn(const float * __restrict__ x, int xs, const float * __restrict__ w, float * __restrict__ y, int ys,
                       int n, const int * lane, const int * pos, size_t lstride) {
    x += (size_t) blockIdx.x * xs;
    __shared__ double red[8];
    __shared__ double inv_s;
    double ss = 0;
    for (int i = threadIdx.x; i < n; i += 256) {
        const double v = x[i];
        ss += v * v;
    }
    ss = block_sum_d<8>(ss, red);
    if (threadIdx.x == 0) inv_s = 1.0 / sqrt(ss / n + 1e-5);
    __syncthreads();
    float * yo = pos ? y + (size_t) lane[blockIdx.x] * lstride + (size_t) pos[blockIdx.x] * ys : y + (size_t) blockIdx.x * ys;
    for (int i = threadIdx.x; i < n; i += 256) yo[i] = (float) (x[i] * inv_s) * w[i];
}

// ---- KDA (v0's kda_decode.cu, gated S1-CUDA-6b): conv step, elementwise, recurrence ----
// a lane's rows are consecutive: block (st, r) takes the run of rows of one lane that starts at row r (other blocks
// exit), scanned in order (each thread owns its 32 channels' history); runs of different lanes go in parallel.
// cur is [row][3][KQD]
__device__ __forceinline__ int lane_run(const int * lane, int r, int nrow) {
    if (r >= nrow || (r > 0 && lane[r - 1] == lane[r])) return 0;
    int e = r + 1;
    while (e < nrow && lane[e] == lane[r]) ++e;
    return e - r;
}
__global__ void k_kda_conv(const float * __restrict__ cur, const float * __restrict__ cw, float * __restrict__ hist,
                           float * __restrict__ qn, float * __restrict__ kn, float * __restrict__ vv, int nrow,
                           const int * __restrict__ lane) {
    const int st = blockIdx.x, r = threadIdx.x;  // grid (3 (Q K V), rows), 256 threads
    __shared__ float cv[KQD], nm[KH];
    const float * cws = cw + (size_t) st * KQD * 4;
    const int r0 = blockIdx.y, nr = lane_run(lane, r0, nrow);
    for (int rw = r0; rw < r0 + nr; ++rw) {
    const float * Pc = cur + (size_t) rw * 3 * KQD + (size_t) st * KQD;
    float * hs = hist + (size_t) lane[rw] * HIST_LANE + (size_t) st * KQD * 3;
    __syncthreads();
    for (int ii = 0; ii < 32; ii++) {
        const int c = r * 32 + ii;
        const float w0 = hs[c * 3 + 0], w1 = hs[c * 3 + 1], w2 = hs[c * 3 + 2], w3 = Pc[c];
        const float acc = cws[c * 4 + 0] * w0 + cws[c * 4 + 1] * w1 + cws[c * 4 + 2] * w2 + cws[c * 4 + 3] * w3;
        cv[c] = acc / (1.0f + expf(-acc));
        hs[c * 3 + 0] = w1;
        hs[c * 3 + 1] = w2;
        hs[c * 3 + 2] = w3;
    }
    __syncthreads();
    if (st == 2) {
        for (int i = r; i < KQD; i += 256) vv[(size_t) rw * KQD + i] = cv[i];
        continue;
    }
    if (r < KH) {
        double ss = 0;
        for (int d = 0; d < KHD; d++) {
            const double v = cv[r * KHD + d];
            ss += v * v;
        }
        nm[r] = 1.0f / sqrtf((float) (ss + 1e-6));
    }
    __syncthreads();
    float * out = ((st == 0) ? qn : kn) + (size_t) rw * KQD;
    const float sc = (st == 0) ? 0.08838834734637419f : 1.0f;
    for (int i = r; i < KQD; i += 256) out[i] = cv[i] * nm[i / KHD] * sc;
    }
}

__global__ void k_kda_elem(const float * __restrict__ beta_raw, const float * __restrict__ fb_out,
                           const float * __restrict__ dt, const float * __restrict__ A, float * __restrict__ beta,
                           float * __restrict__ gfin) {
    const int r = threadIdx.x;  // 128; one block per row
    beta_raw += blockIdx.x * KH;
    beta += blockIdx.x * KH;
    fb_out += (size_t) blockIdx.x * KQD;
    gfin += (size_t) blockIdx.x * KQD;
    // decay g1 = lb * sigmoid(-(f + dt) * A), lb = kda.gate_lower_bound = -5; ssm_a holds -exp(A_log)
    // (upstream glm5-next.cpp, Maya's ref/glm.py). v0 had exp(A) * (f + dt): invisible at position 0 (zero state).
    if (r < KH) beta[r] = 1.0f / (1.0f + expf(-beta_raw[r]));
    for (int ii = 0; ii < 64; ii++) {
        const int i = r * 64 + ii;
        const float g = -(fb_out[i] + dt[i]) * A[i / KHD];
        gfin[i] = -5.0f / (1.0f + expf(-g));
    }
}

// one recurrence step per head (state carried); writes the gated, normalized head output (the o-projection follows
// as a tiled GEMV)
__global__ void k_kda_step(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
                           const float * __restrict__ beta, const float * __restrict__ gg, const float * __restrict__ gate,
                           const float * __restrict__ onorm, float * __restrict__ o, float * __restrict__ state,
                           int nrow, const int * __restrict__ lane) {
    const int h = blockIdx.x, r = threadIdx.x;  // grid (64, rows) x 128: block (h, r0) scans the run of one lane's rows
    __shared__ float kv[KHD], ov[KHD], red[KHD];       // that starts at r0, in order (thread r owns column r of S)
    const int r0 = blockIdx.y, nr = lane_run(lane, r0, nrow);
    for (int rw = r0; rw < r0 + nr; ++rw) {
    const size_t ro = (size_t) rw * KQD;
    float * S = state + (size_t) lane[rw] * S_LANE + (size_t) h * KHD * KHD;
    const float * kh = k + ro + (size_t) h * KHD;
    const float * qh = q + ro + (size_t) h * KHD;
    const float * vh = v + ro + (size_t) h * KHD;
    const float b = beta[rw * KH + h];
    const float * gh = gg + ro + (size_t) h * KHD;
    __syncthreads();
    for (int c = 0; c < KHD; c++) S[c * KHD + r] *= expf(gh[c]);
    __syncthreads();
    float acc = 0;
    for (int c = 0; c < KHD; c++) acc += S[c * KHD + r] * kh[c];
    kv[r] = acc;
    __syncthreads();
    const float dl = (vh[r] - kv[r]) * b;
    __syncthreads();
    for (int c = 0; c < KHD; c++) S[c * KHD + r] += kh[c] * dl;
    __syncthreads();
    acc = 0;
    for (int c = 0; c < KHD; c++) acc += S[c * KHD + r] * qh[c];
    ov[r] = acc;
    __syncthreads();
    red[r] = ov[r] * ov[r];
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (r < s) red[r] += red[r + s];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(red[0] / KHD + 1e-5f);
    const float gsig = 1.0f / (1.0f + expf(-gate[ro + (size_t) h * KHD + r]));
    o[ro + (size_t) h * KHD + r] = ov[r] * inv * onorm[r] * gsig;
    }
}

// ---- MLA, absorbed ----
// y[r] = W[r] . x[r / rows_per_head] for a stack of per-head matrices (k_b: 64 x 512 rows of 256; v_b: 64 x 256 rows
// of 512). A row's 32-value groups go to gpr consecutive lanes (gpr = cols / 32), merged by shfl_xor.
template <uint32_t TY>
__global__ void k_headgemv(const uint8_t * __restrict__ W, int rows, int rows_per_head, int cols,
                           const float * __restrict__ x, int xstride, float * __restrict__ y, int xrow, int yrow) {
    x += (size_t) blockIdx.y * xrow;   // one grid row per batch row
    y += (size_t) blockIdx.y * yrow;
    const int gpr = cols / 32, rpw = 32 / gpr;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int r = warp * rpw + lane / gpr, g = lane % gpr;
    const size_t rb = (size_t) cols / QT<TY>::qk * QT<TY>::bytes;
    float a = 0.0f;
    if (r < rows) {
        const float * xr = x + (size_t) (r / rows_per_head) * xstride + g * 32;
        float c[4] = {};
        DQ<TY>::run(W + (size_t) r * rb, g, [&](int j, float v0, float v1, float v2, float v3) {
            fma4(c, xr + j, v0, v1, v2, v3);
        }, gtab<TY>());
        a = chains(c);
    }
    for (int o = gpr / 2; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (r < rows && g == 0) y[r] = a;
}

// sc[row][h][j] = q_hat[row][h] . kv[j] / 16 for j <= pos[row] (all 64 heads per latent row read); grid (blocks, rows)
__global__ void k_mla_scores(const float * __restrict__ qhat, const float * __restrict__ cache, const int * rlane,
                             const int * pos, float * __restrict__ sc, int maxctx) {
    __shared__ float kvj[KVL];
    const int rw = blockIdx.y, C = pos[rw] + 1, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    qhat += (size_t) rw * MH * KVL;
    cache += (size_t) rlane[rw] * CACHE_LANE;
    sc += (size_t) rw * MH * maxctx;
    for (int j = blockIdx.x; j < C; j += gridDim.x) {
        __syncthreads();
        for (int i = threadIdx.x; i < KVL; i += 256) kvj[i] = cache[(size_t) j * KVL + i];
        __syncthreads();
        for (int hh = warp; hh < MH; hh += 8) {
            const float * qh = qhat + (size_t) hh * KVL;
            float a = 0.0f;
            for (int i = lane; i < KVL; i += 32) a += qh[i] * kvj[i];
            a = warp_sum(a);
            if (lane == 0) sc[(size_t) hh * maxctx + j] = a * (1.0f / 16.0f);
        }
    }
}

// softmax over j <= pos[row] per head, in place.  grid (MH, rows), 256 threads
__global__ void k_mla_softmax(float * __restrict__ sc, const int * pos, int maxctx) {
    __shared__ float red[8];
    const int C = pos[blockIdx.y] + 1;
    float * s = sc + ((size_t) blockIdx.y * MH + blockIdx.x) * maxctx;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < C; j += 256) mx = fmaxf(mx, s[j]);
    mx = block_max<8>(mx, red);
    float se = 0.0f;
    for (int j = threadIdx.x; j < C; j += 256) {
        const float e = expf(s[j] - mx);
        s[j] = e;
        se += e;
    }
    se = block_sum<8>(se, red);
    const float inv = 1.0f / se;
    for (int j = threadIdx.x; j < C; j += 256) s[j] *= inv;
}

// ctx[row][h][d] = sum_j p[h][j] kv[j][d].  grid (MH, 2, rows), 256 threads (one latent dim each)
__global__ void k_mla_ctx(const float * __restrict__ sc, const float * __restrict__ cache, const int * rlane,
                          const int * pos, float * __restrict__ ctx, int maxctx) {
    const int h = blockIdx.x, d = blockIdx.y * 256 + threadIdx.x, rw = blockIdx.z, C = pos[rw] + 1;
    const float * p = sc + ((size_t) rw * MH + h) * maxctx;
    cache += (size_t) rlane[rw] * CACHE_LANE;
    ctx += (size_t) rw * MH * KVL;
    float a = 0.0f;
    for (int j = 0; j < C; ++j) a += p[j] * cache[(size_t) j * KVL + d];
    ctx[(size_t) h * KVL + d] = a;
}

// ---- MoE ----
// logits[e] = W[e] . x (fp32 router), one warp per expert
__global__ void k_router(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ lg) {
    const int e = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (e >= NE) return;
    x += (size_t) blockIdx.y * D;   // grid (NE / 8, rows)
    lg += (size_t) blockIdx.y * NE;
    const float4 * w4 = (const float4 *) (W + (size_t) e * D);
    const float4 * x4 = (const float4 *) x;
    float a = 0.0f;
    for (int i = lane; i < D / 4; i += 32) {
        const float4 w = w4[i], v = x4[i];
        a += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
    }
    a = warp_sum(a);
    if (lane == 0) lg[e] = a;
}

// top-8 of sigmoid(logit) + bias (ties: lower id); weights = sigmoid / sum * 2.5; slot k's expert without a VRAM copy
// on this card (ptab null) sets miss bit k (the CPU lane computes it), or zmiss bit k when zcm marks the expert as this
// GPU's to read from RAM; routing counts and hit/miss totals for the expert-slot policy.
// one block of 320 threads per row
__global__ void k_topk(const float * __restrict__ lg, const float * __restrict__ bias, int * __restrict__ sel,
                       float * __restrict__ wsel, const uint8_t * const * __restrict__ ptab, unsigned * miss,
                       int * rstat, unsigned long long * hm, unsigned * cdone, const uint8_t * __restrict__ zcm,
                       unsigned * zmiss) {
    __shared__ float sv[10];
    __shared__ int si[10];
    __shared__ int pick[NEU];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5, rw = blockIdx.x;   // one block per row
    lg += (size_t) rw * NE;
    sel += rw * NEU;
    wsel += rw * NEU;
    miss += rw;
    const float s = t < NE ? 1.0f / (1.0f + expf(-lg[t])) : 0.0f;
    float key = t < NE ? s + bias[t] : -INFINITY;
    for (int k = 0; k < NEU; ++k) {
        float bv = key;
        int bi = t;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[w] = bv; si[w] = bi; }
        __syncthreads();
        if (t == 0) {
            float b = sv[0];
            int i = si[0];
            for (int q = 1; q < 10; ++q)
                if (sv[q] > b || (sv[q] == b && si[q] < i)) { b = sv[q]; i = si[q]; }
            pick[k] = i;
        }
        __syncthreads();
        if (t == pick[k]) key = -INFINITY;
        __syncthreads();
    }
    if (t == 0) {
        double sw = 0;
        float sp[NEU];
        for (int k = 0; k < NEU; ++k) {
            sp[k] = 1.0f / (1.0f + expf(-lg[pick[k]]));
            sw += sp[k];
        }
        unsigned m = 0, z = 0;
        for (int k = 0; k < NEU; ++k) {
            sel[k] = pick[k];
            wsel[k] = (float) (sp[k] / (sw + 1e-20) * 2.5);
            if (!ptab[pick[k]]) {
                if (zcm && zcm[pick[k]]) z |= 1u << k;   // computed by this GPU from RAM (k_zgu / k_zdown)
                else m |= 1u << k;                       // computed by the CPU lane
            }
            atomicAdd(&rstat[pick[k]], 1);
        }
        *miss = m;
        zmiss[rw] = z;
        if (rw == 0) *cdone = 0;
        atomicAdd(&hm[0], (unsigned long long) (NEU - __popc(m | z)));
        atomicAdd(&hm[1], (unsigned long long) __popc(m | z));
    }
}

// act = silu(min(g, 10)) * clamp(u, -10, 10)   (GLM's swiglu limit, v0's b_dense_gu_x / c_moe_gu)
__global__ void k_swiglu(const float * __restrict__ g, const float * __restrict__ u, float * __restrict__ act, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float gv = fminf(g[i], 10.0f), uv = fminf(fmaxf(u[i], -10.0f), 10.0f);
    act[i] = gv / (1.0f + expf(-gv)) * uv;
}

// post the rows' FFN inputs and missed experts to the CPU lane, one job for the forward (nothing when every routed
// expert of every row is resident). The job
// number is the lane's last finished one + 1, so either card can post (they run one after another).
__global__ void __launch_bounds__(1024) k_cpu_post(const float * __restrict__ h2, const int * __restrict__ sel,
                                                   const float * __restrict__ wsel, const unsigned * miss, int nrow,
                                                   int layer, GlmCpuJob * job, unsigned * posted) {
    unsigned any = 0;
    for (int r = 0; r < nrow; ++r) any |= miss[r];
    if (!any) return;
    for (int r = 0; r < nrow; ++r)
        if (miss[r])
            for (int i = threadIdx.x; i < D; i += 1024) job->h[r][i] = h2[(size_t) r * D + i];
    if (threadIdx.x < nrow * NEU) {
        const int r = threadIdx.x / NEU, k = threadIdx.x % NEU;
        job->sel[r][k] = sel[threadIdx.x];
        job->w[r][k] = wsel[threadIdx.x];
    }
    if (threadIdx.x < nrow) job->miss[threadIdx.x] = miss[threadIdx.x];
    if (threadIdx.x == 0) {
        job->layer = layer;
        job->nrows = nrow;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned s = ld_acquire_sys(&job->seq_done) + 1;
        *posted = s;
        st_release_sys(&job->seq_req, s);
    }
}


// Conditional graph bodies retain the original wait budget and stop launching once ready.
__global__ void k_cpu_cond_wait(GlmCpuJob * job, const unsigned * posted, const unsigned * miss, int nrow,
                               unsigned * done, unsigned * state, cudaGraphConditionalHandle handle) {
    if (threadIdx.x) return;
    unsigned any = 0;
    for (int r = 0; r < nrow; ++r) any |= miss[r];
    if (!any || *done) { cudaGraphSetConditional(handle, 0); return; }
    unsigned want = *posted;
    if (state[0] != want) { state[0] = want; state[1] = 0; }
    const unsigned long long start = global_ns();
    while ((int)(ld_acquire_sys(&job->seq_done) - want) < 0) {
        __nanosleep(64);
        if (global_ns() - start > 600000000ull) {
            cudaGraphSetConditional(handle, ++state[1] < 32 ? 1 : 0);
            return;
        }
    }
    *done = 1;
    cudaGraphSetConditional(handle, 0);
}
__global__ void k_hop_cond_wait(const unsigned * flag, const unsigned * seq, unsigned * done,
                               unsigned * state, cudaGraphConditionalHandle handle) {
    if (threadIdx.x) return;
    if (*done) { cudaGraphSetConditional(handle, 0); return; }
    unsigned want = *seq;
    if (state[0] != want) { state[0] = want; state[1] = 0; }
    const unsigned long long start = global_ns();
    while ((int)(ld_acquire_sys(flag) - want) < 0) {
        __nanosleep(64);
        if (global_ns() - start > 600000000ull) {
            cudaGraphSetConditional(handle, ++state[1] < 64 ? 1 : 0);
            return;
        }
    }
    *done = 1;
    cudaGraphSetConditional(handle, 0);
}
static bool g_cond_wait = getenv("G2_COND_WAIT") && atoi(getenv("G2_COND_WAIT"));
static void cond_check(cudaError_t error) {
    if (error == cudaSuccess) return;
    printf("FAIL conditional wait graph: %s\n", cudaGetErrorString(error));
    fflush(stdout);
    std::_Exit(2);
}
template<class Launch> static bool conditional_wait(cudaStream_t stream, cudaStream_t body_stream, Launch launch) {
    if (!g_cond_wait) return false;
    cudaStreamCaptureStatus status; cudaGraph_t graph;
    const cudaGraphNode_t * deps = nullptr; const cudaGraphEdgeData * edges = nullptr; size_t count = 0;
    cond_check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, &edges, &count));
    if (status != cudaStreamCaptureStatusActive) return false;
    cudaGraphConditionalHandle handle;
    cond_check(cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams params = {};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle; params.conditional.type = cudaGraphCondTypeWhile; params.conditional.size = 1;
    cudaGraphNode_t node;
    cond_check(cudaGraphAddNode(&node, graph, deps, edges, count, &params));
    cond_check(cudaStreamBeginCaptureToGraph(body_stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                             cudaStreamCaptureModeThreadLocal));
    launch(handle, body_stream);
    cond_check(cudaStreamEndCapture(body_stream, nullptr));
    cond_check(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, 0));
    return true;
}

// mo = shared + the resident experts' weighted outputs + (if any missed) the CPU lane's sum once it is published
// (err records a timeout).  grid 16 x 256
// one link of the wait chain for the CPU lane's result: spins at most 0.6 s (each kernel stays far under the 2 s
// Windows GPU watchdog); the first link that sees the result sets *cdone, the later ones return at once
__global__ void k_cpu_wait(GlmCpuJob * job, const unsigned * posted, const unsigned * miss, int nrow, unsigned * cdone) {
    unsigned any = 0;
    for (int r = 0; r < nrow; ++r) any |= miss[r];
    if (!any || *(volatile unsigned *) cdone) return;
    const unsigned want = *posted;
    const unsigned long long t0 = global_ns();
    while ((int) (ld_acquire_sys(&job->seq_done) - want) < 0) {
        __nanosleep(64);
        if (global_ns() - t0 > 600000000ull) return;
    }
    *cdone = 1;
}

__global__ void k_moe_combine(const float * __restrict__ ysh, const float * __restrict__ dpart,
                              const float * __restrict__ wsel, const unsigned * miss, GlmCpuJob * job,
                              const unsigned * cdone, float * __restrict__ mo, unsigned * err) {
    __shared__ int ok;
    const int rw = blockIdx.y;   // grid (D / 256, rows)
    const unsigned m = miss[rw];
    ysh += (size_t) rw * D;
    dpart += (size_t) rw * NEU * D;
    wsel += rw * NEU;
    mo += (size_t) rw * D;
    if (threadIdx.x == 0) {
        ok = m ? (int) *(volatile const unsigned *) cdone : 1;
        if (!ok) atomicExch(err, 1u);
    }
    __syncthreads();
    const int c = blockIdx.x * 256 + threadIdx.x;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < NEU; ++k)
        if (!((m >> k) & 1u)) acc += wsel[k] * dpart[(size_t) k * D + c];
    if (m && ok) acc += __ldcv((float *) &job->y[rw][c]);
    mo[c] = acc + ysh[c];
}

// routed experts in VRAM slots, gate and up: FN's k_tmoe_gu8 (8-row half tiles, tile_dot arithmetic) for D x FFE
// experts found only through the layer's pointer table; a slot whose expert is not resident returns at once
template <uint32_t TY>
__global__ void __launch_bounds__(160, 5) k_xgu(const uint8_t * const * __restrict__ Pg,
                                               const uint8_t * const * __restrict__ Pu, const int * __restrict__ sel,
                                               const float * __restrict__ x, float * __restrict__ act, int wpt) {
    constexpr int CB = qcb<TY, 256>(), HB = 8 * CB, NCH = D / 256, TPE = FFE / 8;
    extern __shared__ __align__(16) uint8_t sm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int tl = warp / wpt, wk = warp % wpt, te = blockIdx.x * (nw / wpt) + tl;
    const int pair = blockIdx.y, t = pair / NEU;
    const int nbuf = (NCH + wpt - 1) / wpt > 1 ? 2 : 1;
    const int r8 = lane & 7, m = (lane >> 3) & 1, h = lane >> 4;
    uint8_t * buf = sm + (size_t) warp * nbuf * 2 * HB;
    float * red = (float *) (sm + (size_t) nw * nbuf * 2 * HB);
    const uint32_t * tab = stage_grid<TY>((uint32_t *) (red + nw * 16));
    pdl_wait();  // sel comes from k_topk, earlier in this layer
    const int e = after_wait(sel)[pair];
    const uint8_t * pg = Pg[e];
    if (!pg) return;
    x = after_wait(x);
    const int c0 = wk * NCH / wpt, n = te < TPE ? (wk + 1) * NCH / wpt - c0 : 0;
    const size_t u0 = ((size_t) (te >> 1) * NCH + c0) * (16 * CB) + (size_t) (te & 1) * HB;
    const uint8_t * src[2] = {pg + u0, Pu[e] + u0};
    auto stage = [&](int j, int sb) {
#pragma unroll
        for (int mm = 0; mm < 2; ++mm)
            for (int p = lane; p < HB / 16; p += 32) cp16(buf + (sb * 2 + mm) * HB + 16 * p, src[mm] + (size_t) j * (16 * CB) + 16 * p);
        cp_commit();
    };
    if (n > 0) stage(0, 0);
    pdl_trigger();
    const float * xt = x + (size_t) t * D + c0 * 256;
    float a = 0.0f;
    for (int j = 0; j < n; ++j) {
        const int cur = nbuf > 1 ? (j & 1) : 0;
        if (nbuf > 1 && j + 1 < n) {
            stage(j + 1, cur ^ 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();
        const uint8_t * rp = buf + (cur * 2 + m) * HB + r8 * CB;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            const int g = h * 4 + q;
            const float * xg = xt + j * 256 + g * 32;
            float c[1][4] = {};
            DQ<TY>::run(rp, g, [&](int jj, float v0, float v1, float v2, float v3) {
                fma4n<1>(c, xg + jj, 0, 1, v0, v1, v2, v3);
            }, tab);
            a = __fadd_rn(a, chains(c[0]));
        }
        __syncwarp();
        if (nbuf == 1 && j + 1 < n) stage(j + 1, 0);
    }
    a += __shfl_xor_sync(0xffffffffu, a, 16);
    float g = a, u = 0.0f;
    if (wpt > 1) {
        if (lane < 16) red[warp * 16 + lane] = a;  // lane = m * 8 + r8
        __syncthreads();
        if (wk != 0 || lane >= 8) return;
        g = red[tl * wpt * 16 + lane];
        u = red[tl * wpt * 16 + 8 + lane];
        for (int k = 1; k < wpt; ++k) {
            g += red[(tl * wpt + k) * 16 + lane];
            u += red[(tl * wpt + k) * 16 + 8 + lane];
        }
    } else {
        u = __shfl_sync(0xffffffffu, a, lane + 8);
    }
    if (lane < 8 && te < TPE) {   // GLM's clamped SwiGLU
        const float gv = fminf(g, 10.0f), uv = fminf(fmaxf(u, -10.0f), 10.0f);
        act[(size_t) pair * FFE + te * 8 + lane] = gv / (1.0f + expf(-gv)) * uv;
    }
}

// routed experts in VRAM slots, down: FN's k_tmoe_down with 256-value chunks (K-quant blocks): dpart[pair] = down_e . act
template <uint32_t TY>
__global__ void __launch_bounds__(256, 2) k_xdown(const uint8_t * const * __restrict__ Pd, const int * __restrict__ sel,
                                                 const float * __restrict__ act, float * __restrict__ dpart, int wpt) {
    constexpr int UB = 16 * qcb<TY, 256>(), NCH = FFE / 256, TPE = D / 16;
    extern __shared__ __align__(16) uint8_t sm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int tl = warp / wpt, wk = warp % wpt, te = blockIdx.x * (nw / wpt) + tl;
    const int pair = blockIdx.y, e = sel[pair];   // k_topk is several kernels back (complete)
    const uint8_t * pd = Pd[e];
    if (!pd) return;
    const int nbuf = (NCH + wpt - 1) / wpt > 1 ? 2 : 1;
    const int c0 = wk * NCH / wpt, n = te < TPE ? (wk + 1) * NCH / wpt - c0 : 0;
    const uint8_t * src = pd + ((size_t) te * NCH + c0) * UB;
    float a[1][1] = {};
    tile_dot<TY, 256, 1, 1>(&src, n, sm + (size_t) warp * nbuf * UB, nbuf, act + (size_t) pair * FFE + c0 * 256, 0, 1, a,
                            lane, nullptr);
    float s = a[0][0] + __shfl_xor_sync(0xffffffffu, a[0][0], 16);
    if (wpt > 1) {
        float * red = (float *) (sm + (size_t) nw * nbuf * UB);
        if (lane < 16) red[warp * 16 + lane] = s;
        __syncthreads();
        if (wk != 0 || lane >= 16) return;
        s = red[tl * wpt * 16 + lane];
        for (int k = 1; k < wpt; ++k) s += red[(tl * wpt + k) * 16 + lane];
    }
    if (lane < 16 && te < TPE) dpart[(size_t) pair * D + te * 16 + lane] = s;
}

// card-to-card hand-off of the residual streams through pinned, mapped memory (FN's HopSync pattern)
__global__ void __launch_bounds__(1024) k_hop_out(const float * __restrict__ st, float * box, unsigned * flag,
                                                  unsigned * seq, int nrow) {
    for (int i = threadIdx.x; i < nrow * HCD; i += 1024) box[i] = st[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned s = *seq + 1;
        *seq = s;
        st_release_sys(flag, s);
    }
}
// GPU1 side: the token's sequence number first (k_hop_next), then a chain of waits of at most 0.6 s each (far under
// the 2 s Windows GPU watchdog), then the copy, which flags a hand-off that never came
__global__ void k_hop_next(unsigned * seq, unsigned * hdone) {
    *seq += 1;
    *hdone = 0;
}
__global__ void k_hop_wait(const unsigned * flag, const unsigned * seq, unsigned * hdone) {
    if (*(volatile unsigned *) hdone) return;
    const unsigned want = *seq;
    const unsigned long long t0 = global_ns();
    while ((int) (ld_acquire_sys(flag) - want) < 0) {
        __nanosleep(64);
        if (global_ns() - t0 > 600000000ull) return;
    }
    *hdone = 1;
}
__global__ void __launch_bounds__(1024) k_hop_in(const float * box, const unsigned * hdone, float * __restrict__ st,
                                                 unsigned * err, int nrow) {
    if (!*(volatile const unsigned *) hdone) {
        if (threadIdx.x == 0) atomicExch(err, 2u);
        return;
    }
    for (int i = threadIdx.x; i < nrow * HCD; i += 1024) st[i] = __ldcv((float *) &box[i]);
}

// ---- head ----
// hn = rms(mean of the four streams) * w   (v0's k_dec_qk norm path)
__global__ void __launch_bounds__(1024) k_head_norm(const float * __restrict__ st, const float * __restrict__ w,
                                                    float * __restrict__ hn, int h0) {
    __shared__ double red[32];
    __shared__ float inv_s;
    float m[4];
    st += (size_t) (h0 + blockIdx.x) * HCD;   // one block per output row (rows h0..)
    hn += (size_t) blockIdx.x * D;
    double ss = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = threadIdx.x + k * 1024;
        m[k] = (st[c] + st[D + c] + st[2 * D + c] + st[3 * D + c]) * 0.25f;
        ss += (double) m[k] * m[k];
    }
    ss = block_sum_d<32>(ss, red);
    if (threadIdx.x == 0) inv_s = (float) (1.0 / sqrt(ss / D + 1e-5));
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = threadIdx.x + k * 1024;
        hn[c] = m[k] * inv_s * w[c];
    }
}

// argmax over the vocabulary (ties: lower id) -> am and the mapped host token slot of the row
__global__ void __launch_bounds__(1024) k_argmax(const float * __restrict__ lg, int * am, int * host_tok, int h0) {
    __shared__ float bv[32];
    lg += (size_t) blockIdx.x * VOCAB;   // one block per output row: row h0 + blockIdx.x
    am += blockIdx.x;
    host_tok += h0 + blockIdx.x;
    __shared__ int bi[32];
    float v = -INFINITY;
    int i = 0;
    for (int c = threadIdx.x; c < VOCAB; c += 1024)
        if (lg[c] > v) { v = lg[c]; i = c; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int q = 1; q < 32; ++q)
            if (bv[q] > v || (bv[q] == v && bi[q] < i)) { v = bv[q]; i = bi[q]; }
        *am = i;
        *(volatile int *) host_tok = i;
    }
}

// the forward's rows (lane, position) from the host-mapped block into this card's memory
__global__ void k_rows(const int * hl, const int * hp, int * dl, int * dp, int nrow) {
    if (threadIdx.x < nrow) {
        dl[threadIdx.x] = ((volatile const int *) hl)[threadIdx.x];
        dp[threadIdx.x] = ((volatile const int *) hp)[threadIdx.x];
    }
}

// ---------------------------------------------------------------------------------------------
// host

constexpr size_t XG_BYTES = (size_t) FFE * (D / 256) * 110;   // one expert's gate (or up): Q3_K 2048 x 4096
constexpr size_t XD_BYTES = (size_t) D * (FFE / 256) * 144;   // one expert's down: Q4_K 4096 x 2048
constexpr size_t X_BYTES = 2 * XG_BYTES + XD_BYTES;           // 11.93 MB a slot

// ---- zero-copy experts (G2_ZC) ----
// A fixed share of the cold experts (zcm[e] = 1, a hash of (layer, expert), so a row's math never depends on the other
// rows of its forward) is computed by the GPU straight from the memory-mapped GGUF over PCIe (the file view is
// registered with cudaHostRegister; probe_zerocopy: 27.0 GB/s GPU0, 13.4 GB/s GPU1), beside the CPU lane working on
// the rest. Each warp stages one raw row in shared memory with 16-byte loads (the decoders' 2- and 4-byte loads would
// each cross PCIe), decodes it there and dots it with every row routed to the expert. Results land where the VRAM
// kernels put theirs (xact / dpart by pair), so k_moe_combine is unchanged.
// zp, the forward's plan (k_zplan): zp[0] = distinct experts; per distinct d at 1 + d * ZP_STRIDE: expert, pair count,
// pairs (row * NEU + slot; a row routes an expert at most once, so at most MAXR pairs).
constexpr int ZP_STRIDE = 2 + MAXR;

__global__ void k_zplan(const int * __restrict__ sel, const unsigned * __restrict__ zmiss, int nrow, int * zp) {
    if (threadIdx.x) return;
    int nd = 0;
    for (int r = 0; r < nrow; ++r)
        for (int k = 0; k < NEU; ++k)
            if ((zmiss[r] >> k) & 1u) {
                const int e = sel[r * NEU + k];
                int d = 0;
                while (d < nd && zp[1 + d * ZP_STRIDE] != e) ++d;
                int * q = zp + 1 + d * ZP_STRIDE;
                if (d == nd) {
                    q[0] = e;
                    q[1] = 0;
                    ++nd;
                }
                q[2 + q[1]++] = r * NEU + k;
            }
    zp[0] = nd;
}

// gate and up (FFE rows of D, Q3_K): act[pair][i] = silu(min(g, 10)) * clamp(u, -10, 10).  grid (FFE / 8, max distinct)
__global__ void __launch_bounds__(256) k_zgu(const uint8_t * __restrict__ G, const uint8_t * __restrict__ U,
                                             const int * __restrict__ zp, const float * __restrict__ x,
                                             float * __restrict__ act) {
    constexpr int RB = D / 256 * 110;
    __shared__ __align__(16) uint8_t sm[8][2][RB];
    if ((int) blockIdx.y >= zp[0]) return;
    const int * q = zp + 1 + blockIdx.y * ZP_STRIDE;
    const int e = q[0], np = q[1], warp = threadIdx.x >> 5, lane = threadIdx.x & 31, i = blockIdx.x * 8 + warp;
    const uint4 * g4 = (const uint4 *) (G + (size_t) e * XG_BYTES + (size_t) i * RB);
    const uint4 * u4 = (const uint4 *) (U + (size_t) e * XG_BYTES + (size_t) i * RB);
    for (int p = lane; p < RB / 16; p += 32) {
        ((uint4 *) sm[warp][0])[p] = g4[p];
        ((uint4 *) sm[warp][1])[p] = u4[p];
    }
    __syncwarp();
    for (int t = 0; t < np; ++t) {
        const int pair = q[2 + t];
        const float * xr = x + (size_t) (pair / NEU) * D;
        float ag = 0.0f, au = 0.0f;
        for (int gg = lane; gg < D / 32; gg += 32) {
            float cg[4] = {}, cu[4] = {};
            DQ<T_Q3_K>::run(sm[warp][0], gg, [&](int j, float v0, float v1, float v2, float v3) {
                fma4(cg, xr + gg * 32 + j, v0, v1, v2, v3);
            });
            DQ<T_Q3_K>::run(sm[warp][1], gg, [&](int j, float v0, float v1, float v2, float v3) {
                fma4(cu, xr + gg * 32 + j, v0, v1, v2, v3);
            });
            ag = __fadd_rn(ag, chains(cg));
            au = __fadd_rn(au, chains(cu));
        }
        ag = warp_sum(ag);
        au = warp_sum(au);
        if (lane == 0) {
            const float gv = fminf(ag, 10.0f), uv = fminf(fmaxf(au, -10.0f), 10.0f);
            act[(size_t) pair * FFE + i] = gv / (1.0f + expf(-gv)) * uv;
        }
    }
}

// down (D rows of FFE, Q4_K): dpart[pair][o] = down_e[o] . act[pair].  grid (D / 8, max distinct)
__global__ void __launch_bounds__(256) k_zdown(const uint8_t * __restrict__ Dn, const int * __restrict__ zp,
                                               const float * __restrict__ act, float * __restrict__ dpart) {
    constexpr int RB = FFE / 256 * 144;
    __shared__ __align__(16) uint8_t sm[8][RB];
    if ((int) blockIdx.y >= zp[0]) return;
    const int * q = zp + 1 + blockIdx.y * ZP_STRIDE;
    const int e = q[0], np = q[1], warp = threadIdx.x >> 5, lane = threadIdx.x & 31, o = blockIdx.x * 8 + warp;
    const uint4 * d4 = (const uint4 *) (Dn + (size_t) e * XD_BYTES + (size_t) o * RB);
    for (int p = lane; p < RB / 16; p += 32) ((uint4 *) sm[warp])[p] = d4[p];
    __syncwarp();
    for (int t = 0; t < np; ++t) {
        const int pair = q[2 + t];
        const float * ar = act + (size_t) pair * FFE;
        float a = 0.0f;
        for (int gg = lane; gg < FFE / 32; gg += 32) {
            float cc[4] = {};
            DQ<T_Q4_K>::run(sm[warp], gg, [&](int j, float v0, float v1, float v2, float v3) {
                fma4(cc, ar + gg * 32 + j, v0, v1, v2, v3);
            });
            a = __fadd_rn(a, chains(cc));
        }
        a = warp_sum(a);
        if (lane == 0) dpart[(size_t) pair * D + o] = a;
    }
}

struct Dev {                     // one card: its stream, workspace, staging and expert slabs
    int id = 0;
    cudaStream_t s = nullptr;
    size_t bytes = 0, xbytes = 0;
    uint8_t *stage = nullptr;
    size_t stage_n = 0;
    float *st = nullptr, *st2 = nullptr, *cw = nullptr, *post = nullptr, *comb = nullptr, *h = nullptr, *h2 = nullptr;
    float *P = nullptr, *braw = nullptr, *fa = nullptr, *fbo = nullptr, *gao = nullptr, *gbo = nullptr;
    float *qn = nullptr, *kn = nullptr, *vv = nullptr, *bet = nullptr, *gfin = nullptr, *o8k = nullptr, *o4k = nullptr;
    float *qar = nullptr, *qrn = nullptr, *qq = nullptr, *kvar = nullptr, *qhat = nullptr, *sc = nullptr, *ctx = nullptr, *O = nullptr;
    float *rlog = nullptr, *wsel = nullptr, *fgb = nullptr, *fub = nullptr, *act = nullptr, *xact = nullptr, *dpart = nullptr;
    float *ysh = nullptr, *mo = nullptr, *hn = nullptr, *logits = nullptr;
    int *sel = nullptr, *am = nullptr, *rlane = nullptr, *rpos = nullptr, *rstat = nullptr;
    unsigned *zmiss = nullptr;   // per row: slots computed by this GPU from RAM (G2_ZC)
    int *zp = nullptr;           // the forward's zero-copy plan (k_zplan)
    unsigned *miss = nullptr, *cdone = nullptr, *hdone = nullptr, *posted = nullptr, *hseq = nullptr, *d_err = nullptr;
    unsigned *cpu_wait_state = nullptr, *hop_wait_state = nullptr;
    cudaStream_t wait_capture = nullptr;
    unsigned long long *hm = nullptr;
    std::vector<uint8_t *> slabs;
    cudaGraphExec_t gx[MAXR + 1][2] = {};   // one graph per row count n (and head on the last row / on every row)
    struct Slot { uint8_t * p; int il, e; };
    std::vector<Slot> slots;             // every VRAM expert slot of this card and the expert it holds
    cudaStream_t cs = nullptr;           // promotions: copies + repacks beside the forward
    uint8_t * cstage = nullptr;          // device staging of one promoted expert
    uint8_t * hstage = nullptr;          // pinned host staging of one promoted expert
    std::vector<int> rprev;              // routing counts at the last token (the per-token diff = experts used)
};

struct GLayer {
    int dev = 0;
    bool mla = false, dense = false;
    QW hca, hcf;
    float *hca_base = nullptr, *hca_scale = nullptr, *hcf_base = nullptr, *hcf_scale = nullptr;
    float *anorm = nullptr, *fnorm = nullptr;
    QW q, k, v, beta, fa, fb, ga, gb, oproj;                 // KDA
    float *conv = nullptr, *A = nullptr, *dt = nullptr, *onorm = nullptr;
    float *S = nullptr, *hist = nullptr;
    QW qa, qb, kva, ao;                                      // MLA
    float *qan = nullptr, *kan = nullptr, *cache = nullptr;
    uint8_t *kb = nullptr, *vb = nullptr;
    QW fg, fu, fd;                                           // dense FFN, or the shared expert
    float *router = nullptr, *rbias = nullptr;
    const uint8_t **pg = nullptr, **pu = nullptr, **pd = nullptr;   // device slot tables [NE] (null: not resident)
    std::vector<const uint8_t *> hg, hu, hd;                        // host copies
    int nres = 0;
    int shg = 0, shu = 0, shd = 0;                                  // shards of the expert tensors
    GlmCpuLayer cpu;
    uint8_t *zcm = nullptr;                                         // device [NE]: 1 = this GPU reads it from RAM (G2_ZC)
};

struct Glm {
    FgModel m;
    int ndev = 2, split = 23;
    Dev dv[2];
    GLayer L[NL];
    uint8_t *tok_embd = nullptr;            // first card
    float *out_norm = nullptr;              // last card
    QW head;
    GlmCpuJob *job = nullptr;               // pinned, portable, mapped (UVA: the same pointer on every card)
    float *hbox = nullptr;                  // residual hand-off box GPU0 -> GPU1
    unsigned *hflag = nullptr;
    int *tok = nullptr, *ntok = nullptr;    // host-mapped rows: tokens fed to k_embed; the argmax of each row written back
    int *hlane = nullptr, *hpos = nullptr;  // host-mapped rows: lane and position of each row
    GlmCpuLayer cpu_layers[NL];
    std::vector<double> counts;             // routing counts [NL][NE] that place the expert slots
    std::vector<HANDLE> ub;                 // the shards opened unbuffered (slot loads bypass the file cache)
};

template <typename T> static int dmalloc(Dev & d, T ** p, size_t n) {
    CK(cudaSetDevice(d.id));
    CK(cudaMalloc((void **) p, n * sizeof(T) + 16));
    CK(cudaMemset(*p, 0, n * sizeof(T) + 16));
    d.bytes += n * sizeof(T);
    return 0;
}

static const FgTensor * need(Glm & g, const std::string & name) {
    const FgTensor * t = g.m.find(name);
    if (!t) g_err = "missing tensor " + name;
    return t;
}

static int load_qw(Glm & g, Dev & d, const std::string & name, QW & w) {
    const FgTensor * t = need(g, name);
    if (!t) return -1;
    const int cols = (int) t->dims[0], rows = (int) (t->n / t->dims[0]);
    if (!plan_qw(w, t->dt, rows, cols)) FAIL(name + ": unsupported type/shape " + std::to_string(t->dt));
    const size_t nb = (size_t) w.rb * rows;
    if (nb > d.stage_n) FAIL(name + ": larger than the staging buffer");
    if (dmalloc(d, &w.d, tiled_bytes(w))) return -1;
    CK(cudaMemcpy(d.stage, g.m.bytes(t), nb, cudaMemcpyHostToDevice));
    repack(w, d.stage);
    CK(cudaGetLastError());
    if (w.ks > 1 && dmalloc(d, &w.part, (size_t) w.ks * MAXT * w.ntiles * 16)) return -1;
    return 0;
}

static int load_f32(Glm & g, Dev & d, const std::string & name, size_t n, float ** out) {
    const FgTensor * t = need(g, name);
    if (!t) return -1;
    if (t->dt != T_F32 || t->n != n) FAIL(name + ": expected f32 x " + std::to_string(n));
    if (dmalloc(d, out, n)) return -1;
    CK(cudaMemcpy(*out, g.m.bytes(t), n * 4, cudaMemcpyHostToDevice));
    return 0;
}

static int load_raw(Glm & g, Dev & d, const std::string & name, uint32_t type, uint8_t ** out) {
    const FgTensor * t = need(g, name);
    if (!t) return -1;
    if (t->dt != type) FAIL(name + ": unexpected type " + std::to_string(t->dt));
    const size_t nb = row_bytes(type, t->dims[0]) * (t->n / t->dims[0]);
    if (dmalloc(d, out, nb)) return -1;
    CK(cudaMemcpy(*out, g.m.bytes(t), nb, cudaMemcpyHostToDevice));
    return 0;
}

static int load_layer(Glm & g, int il) {
    GLayer & L = g.L[il];
    L.dev = (g.ndev > 1 && il >= g.split) ? 1 : 0;
    Dev & d = g.dv[L.dev];
    auto nm = [&](const char * s) { return "blk." + std::to_string(il) + "." + s; };
    L.mla = is_mla(il);
    L.dense = is_dense(il);
    if (load_qw(g, d, nm("hc_attn_fn.weight"), L.hca) || load_qw(g, d, nm("hc_ffn_fn.weight"), L.hcf) ||
        load_f32(g, d, nm("hc_attn_base.weight"), NMIX, &L.hca_base) || load_f32(g, d, nm("hc_attn_scale.weight"), 3, &L.hca_scale) ||
        load_f32(g, d, nm("hc_ffn_base.weight"), NMIX, &L.hcf_base) || load_f32(g, d, nm("hc_ffn_scale.weight"), 3, &L.hcf_scale) ||
        load_f32(g, d, nm("attn_norm.weight"), D, &L.anorm) || load_f32(g, d, nm("ffn_norm.weight"), D, &L.fnorm))
        return -1;
    if (!L.mla) {
        if (load_qw(g, d, nm("attn_q.weight"), L.q) || load_qw(g, d, nm("attn_k.weight"), L.k) || load_qw(g, d, nm("attn_v.weight"), L.v) ||
            load_qw(g, d, nm("ssm_beta.weight"), L.beta) || load_qw(g, d, nm("ssm_f_a.weight"), L.fa) ||
            load_qw(g, d, nm("ssm_f_b.weight"), L.fb) || load_qw(g, d, nm("ssm_g_a.weight"), L.ga) ||
            load_qw(g, d, nm("ssm_g_b.weight"), L.gb) || load_qw(g, d, nm("attn_output.weight"), L.oproj) ||
            load_f32(g, d, nm("ssm_a"), KH, &L.A) || load_f32(g, d, nm("ssm_dt.bias"), KQD, &L.dt) ||
            load_f32(g, d, nm("ssm_norm.weight"), KHD, &L.onorm))
            return -1;
        std::vector<float> cv((size_t) 3 * KQD * 4);   // conv taps (KQD, 1, 4) per q/k/v -> [3][KQD][4]
        const char * cn[3] = {"ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"};
        for (int i = 0; i < 3; ++i) {
            const FgTensor * t = need(g, nm(cn[i]));
            if (!t) return -1;
            if (t->dt != T_F32 || t->n != (uint64_t) KQD * 4) FAIL(nm(cn[i]) + ": unexpected shape");
            memcpy(&cv[(size_t) i * KQD * 4], g.m.bytes(t), (size_t) KQD * 4 * 4);
        }
        if (dmalloc(d, &L.conv, cv.size())) return -1;
        CK(cudaMemcpy(L.conv, cv.data(), cv.size() * 4, cudaMemcpyHostToDevice));
        if (dmalloc(d, &L.S, S_LANE * g_lanes) || dmalloc(d, &L.hist, HIST_LANE * g_lanes)) return -1;
    } else {
        if (load_qw(g, d, nm("attn_q_a.weight"), L.qa) || load_qw(g, d, nm("attn_q_b.weight"), L.qb) ||
            load_qw(g, d, nm("attn_kv_a_mqa.weight"), L.kva) || load_qw(g, d, nm("attn_output.weight"), L.ao) ||
            load_f32(g, d, nm("attn_q_a_norm.weight"), QA, &L.qan) || load_f32(g, d, nm("attn_kv_a_norm.weight"), KVL, &L.kan) ||
            load_raw(g, d, nm("attn_k_b.weight"), T_Q3_K, &L.kb) || load_raw(g, d, nm("attn_v_b.weight"), T_Q3_K, &L.vb))
            return -1;
        if (dmalloc(d, &L.cache, CACHE_LANE * g_lanes)) return -1;
    }
    if (L.dense) {
        if (load_qw(g, d, nm("ffn_gate.weight"), L.fg) || load_qw(g, d, nm("ffn_up.weight"), L.fu) ||
            load_qw(g, d, nm("ffn_down.weight"), L.fd))
            return -1;
    } else {
        if (load_qw(g, d, nm("ffn_gate_shexp.weight"), L.fg) || load_qw(g, d, nm("ffn_up_shexp.weight"), L.fu) ||
            load_qw(g, d, nm("ffn_down_shexp.weight"), L.fd) ||
            load_f32(g, d, nm("ffn_gate_inp.weight"), (size_t) NE * D, &L.router) || load_f32(g, d, nm("exp_probs_b.bias"), NE, &L.rbias))
            return -1;
        const FgTensor *tg = need(g, nm("ffn_gate_exps.weight")), *tu = need(g, nm("ffn_up_exps.weight")),
                       *td = need(g, nm("ffn_down_exps.weight"));
        if (!tg || !tu || !td) return -1;
        if (tg->dt != T_Q3_K || tu->dt != T_Q3_K || td->dt != T_Q4_K) FAIL(nm("ffn_*_exps") + ": expected Q3_K/Q3_K/Q4_K");
        L.shg = tg->shard;
        L.shu = tu->shard;
        L.shd = td->shard;
        L.cpu.gate = g.m.bytes(tg);
        L.cpu.up = g.m.bytes(tu);
        L.cpu.down = g.m.bytes(td);
        g.cpu_layers[il] = L.cpu;
        L.hg.assign(NE, nullptr);
        L.hu.assign(NE, nullptr);
        L.hd.assign(NE, nullptr);
        if (dmalloc(d, (uint8_t ***) &L.pg, NE) || dmalloc(d, (uint8_t ***) &L.pu, NE) || dmalloc(d, (uint8_t ***) &L.pd, NE))
            return -1;
    }
    return 0;
}

static int alloc_work(Glm & g, Dev & d) {
#define A(p, n) if (dmalloc(d, &d.p, (size_t) (n))) return -1
#define AR(p, n) if (dmalloc(d, &d.p, (size_t) (n) * MAXR)) return -1   // one per row
    AR(st, HCD); AR(st2, HCD); AR(cw, NMIX); AR(post, NS); AR(comb, NS * NS); AR(h, D); AR(h2, D);
    AR(P, 3 * KQD); AR(braw, KH); AR(fa, 128); AR(fbo, KQD); AR(gao, 128); AR(gbo, KQD);
    AR(qn, KQD); AR(kn, KQD); AR(vv, KQD); AR(bet, KH); AR(gfin, KQD); AR(o8k, KQD); AR(o4k, D);
    AR(qar, QA); AR(qrn, QA); AR(qq, MQ); AR(kvar, KVL); AR(qhat, MH * KVL); AR(sc, (size_t) MH * MAXCTX); AR(ctx, MH * KVL); AR(O, MQ);
    AR(rlog, NE); AR(wsel, NEU); AR(fgb, DFF); AR(fub, DFF); AR(act, DFF); AR(xact, NEU * FFE); AR(dpart, NEU * D);
    AR(ysh, D); AR(mo, D); AR(hn, D); AR(logits, VOCAB);
    AR(sel, NEU); AR(am, 1); AR(rlane, 1); AR(rpos, 1); AR(miss, 1); AR(zmiss, 1);
    A(zp, 1 + (size_t) MAXR * NEU * ZP_STRIDE);
    A(cpu_wait_state, 2); A(hop_wait_state, 2);
    if (g_cond_wait) CK(cudaStreamCreateWithFlags(&d.wait_capture, cudaStreamNonBlocking));
    A(rstat, NL * NE); A(cdone, 1); A(hdone, 1); A(posted, 1); A(hseq, 1); A(d_err, 1); A(hm, 2);
#undef AR
#undef A
    return 0;
}

// ---- expert slots ----
// Each card's free VRAM (less a reserve) holds the most-routed experts of its own layers, ranked by the routing counts
// (the engine's own, route_counts.bin, once collected; else FAIE-GLM v0's profile, route_seed_v0.bin). Tiled layout
// (FN's repack): gate and up as 2048 x 4096 Q3_K, down as 4096 x 2048 Q4_K, back to back in one 11.93 MB slot.
static void load_counts(Glm & g) {
    g.counts.assign((size_t) NL * NE, 0.0);
    const char * own = "E:\\ABU\\FAIE2\\engine\\glm\\route_counts.bin";
    const char * seed = "E:\\ABU\\FAIE2\\engine\\glm\\route_seed_v0.bin";
    const char * src = getenv("G2_SEED") ? getenv("G2_SEED") : (GetFileAttributesA(own) != INVALID_FILE_ATTRIBUTES ? own : seed);
    FILE * f = fopen(src, "rb");
    if (f) {
        const size_t n = fread(g.counts.data(), sizeof(double), g.counts.size(), f);
        fclose(f);
        printf("expert placement from %s (%zu counts)\n", src, n);
    } else {
        printf("expert placement: no counts (%s), layer order\n", src);
    }
}

// read n bytes of a tensor (p points into the shard's mapping) straight from the file, past the file cache: sector-
// aligned span into scr, then the wanted bytes to out (falls back to the mapping when no unbuffered handle)
static bool read_unbuffered(Glm & g, int shard, const uint8_t * p, size_t n, uint8_t * scr, uint8_t * out) {
    if (shard >= (int) g.ub.size() || g.ub[shard] == INVALID_HANDLE_VALUE) {
        memcpy(out, p, n);
        return true;
    }
    const uint64_t fo = (uint64_t) (p - g.m.shards[shard].base);
    const uint64_t a0 = fo & ~4095ull, a1 = (fo + n + 4095) & ~4095ull;
    OVERLAPPED ov = {};
    ov.Offset = (DWORD) a0;
    ov.OffsetHigh = (DWORD) (a0 >> 32);
    DWORD got = 0;
    if (!ReadFile(g.ub[shard], scr, (DWORD) (a1 - a0), &got, &ov) || got < fo + n - a0) return false;
    memcpy(out, scr + (fo - a0), n);
    return true;
}

static int place_experts(Glm & g, Dev & d) {
    CK(cudaSetDevice(d.id));
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const size_t reserve = (size_t) (getenv("G2_RESERVE_MB") ? atoi(getenv("G2_RESERVE_MB")) : 1536) << 20;
    size_t nslots = fr > reserve ? (fr - reserve) / X_BYTES : 0;
    if (getenv("G2_SLOTS")) nslots = std::min(nslots, (size_t) atoll(getenv("G2_SLOTS")));
    std::vector<std::tuple<double, int, int>> cand;
    for (int il = 0; il < NL; ++il)
        if (g.L[il].dev == d.id && !g.L[il].dense)
            for (int e = 0; e < NE; ++e) cand.emplace_back(g.counts[(size_t) il * NE + e] + 1e-6 * (NE - e), il, e);
    std::sort(cand.begin(), cand.end(), [](auto & a, auto & b) { return std::get<0>(a) > std::get<0>(b); });
    nslots = std::min(nslots, cand.size());
    QW wg, wd;   // repack plans (rows padded to tiles: 2048 and 4096 are multiples of 16)
    if (!plan_qw(wg, T_Q3_K, FFE, D) || !plan_qw(wd, T_Q4_K, D, FFE) || wg.cv != 256 || wd.cv != 256)
        FAIL("expert repack plans");
    if (tiled_bytes(wg) != XG_BYTES || tiled_bytes(wd) != XD_BYTES) FAIL("expert slot size");
    uint8_t * hst = nullptr;
    CK(cudaHostAlloc((void **) &hst, X_BYTES, cudaHostAllocDefault));
    uint8_t * scr = nullptr;   // sector-aligned scratch for one unbuffered piece
    CK(cudaHostAlloc((void **) &scr, XD_BYTES + 16384, cudaHostAllocDefault));
    const size_t per_slab = 64;
    size_t done = 0;
    uint8_t * slab = nullptr;
    for (size_t k = 0; k < nslots; ++k) {
        if (k % per_slab == 0) {
            const size_t n = std::min(per_slab, nslots - k);
            if (cudaMalloc((void **) &slab, n * X_BYTES) != cudaSuccess) {
                cudaGetLastError();
                break;
            }
            d.slabs.push_back(slab);
        }
        uint8_t * dst = slab + (k % per_slab) * X_BYTES;
        const int il = std::get<1>(cand[k]), e = std::get<2>(cand[k]);
        GLayer & L = g.L[il];
        if (!read_unbuffered(g, L.shg, L.cpu.gate + (size_t) e * XG_BYTES, XG_BYTES, scr, hst) ||
            !read_unbuffered(g, L.shu, L.cpu.up + (size_t) e * XG_BYTES, XG_BYTES, scr, hst + XG_BYTES) ||
            !read_unbuffered(g, L.shd, L.cpu.down + (size_t) e * XD_BYTES, XD_BYTES, scr, hst + 2 * XG_BYTES))
            FAIL("expert read (unbuffered)");
        CK(cudaMemcpy(d.stage, hst, X_BYTES, cudaMemcpyHostToDevice));
        QW a = wg;
        a.d = dst;
        repack(a, d.stage);
        a.d = dst + XG_BYTES;
        repack(a, d.stage + XG_BYTES);
        QW b = wd;
        b.d = dst + 2 * XG_BYTES;
        repack(b, d.stage + 2 * XG_BYTES);
        CK(cudaGetLastError());
        d.slots.push_back({dst, il, e});
        L.hg[e] = dst;
        L.hu[e] = dst + XG_BYTES;
        L.hd[e] = dst + 2 * XG_BYTES;
        ++L.nres;
        ++done;
    }
    CK(cudaDeviceSynchronize());
    cudaFreeHost(hst);
    cudaFreeHost(scr);
    for (int il = 0; il < NL; ++il) {
        GLayer & L = g.L[il];
        if (L.dev != d.id || L.dense) continue;
        CK(cudaMemcpy(L.pg, L.hg.data(), NE * sizeof(void *), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(L.pu, L.hu.data(), NE * sizeof(void *), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(L.pd, L.hd.data(), NE * sizeof(void *), cudaMemcpyHostToDevice));
    }
    d.xbytes = done * X_BYTES;
    printf("GPU%d: %zu expert slots (%.1f GB, %.1f%% of its layers' experts)\n", d.id, done, d.xbytes / 1e9,
           100.0 * done / std::max<size_t>(1, cand.size()));
    return 0;
}

// ---- adaptive expert cache ----
// After every token the host reads each card's routing counts (k_topk), so it knows which experts were used: a resident
// one refreshes its last-use tick; a missed one gains a miss count (halved every 64 tokens). An expert missed at least
// PROMOTE_MIN times takes the slot of the card's least recently used expert, at most PROMOTE_MAX a token per card.
// The swap: the victim's table entries go null first (synchronously, between tokens, so no kernel can still read the
// slot), then a promoter thread copies the new expert (RAM -> pinned -> VRAM, repacked) on the card's copy stream and
// writes its table entries last; a token that runs meanwhile finds null and the CPU lane computes the expert. RAM
// follows: the promoted expert's pages are unlocked (VRAM has it), the victim's are locked (the CPU lane will need them).
struct Cache {
    bool on = false;
    int promote_min = 2, promote_max = 8;
    bool relock = false;
    bool guard = false;
    std::vector<float> recent;  // routed uses, whether resident or not; admission hysteresis prevents churn
    uint64_t tick = 0;
    std::vector<int> slot_of;            // [NL][NE] -> slot index on its card, -1 if not resident
    std::vector<uint64_t> last;          // [NL][NE] last token it was routed
    std::vector<float> misses;           // [NL][NE] recent miss count
    std::vector<uint8_t> pending;        // [NL][NE] promotion in flight
    unsigned long long promoted = 0;
    struct Job { int dev, slot, il, e, oil, oe; };
    std::mutex mu;
    std::condition_variable cv;
    std::vector<Job> q;
    bool quit = false;
    std::vector<std::thread> th;
};
static Cache g_cache;

static void lock_expert(const GLayer & L, int e, bool lock) {
    const uint8_t * r[3] = {L.cpu.gate + (size_t) e * XG_BYTES, L.cpu.up + (size_t) e * XG_BYTES, L.cpu.down + (size_t) e * XD_BYTES};
    const size_t n[3] = {XG_BYTES, XG_BYTES, XD_BYTES};
    for (int i = 0; i < 3; ++i) {
        const uintptr_t a = (uintptr_t) r[i] & ~(uintptr_t) 4095;
        const size_t len = (((uintptr_t) r[i] + n[i] + 4095) & ~(uintptr_t) 4095) - a;
        if (lock) VirtualLock((void *) a, len);
        else VirtualUnlock((void *) a, len);
    }
}

static void promoter(Glm & g, int dev) {
    Dev & d = g.dv[dev];
    cudaSetDevice(d.id);
    QW wg, wd;
    plan_qw(wg, T_Q3_K, FFE, D);
    plan_qw(wd, T_Q4_K, D, FFE);
    for (;;) {
        Cache::Job j;
        {
            std::unique_lock<std::mutex> lk(g_cache.mu);
            g_cache.cv.wait(lk, [&] {
                if (g_cache.quit) return true;
                for (auto & x : g_cache.q) if (x.dev == dev) return true;
                return false;
            });
            if (g_cache.quit) return;
            auto it = std::find_if(g_cache.q.begin(), g_cache.q.end(), [&](auto & x) { return x.dev == dev; });
            j = *it;
            g_cache.q.erase(it);
        }
        GLayer & L = g.L[j.il];
        uint8_t * dst = d.slots[j.slot].p;
        memcpy(d.hstage, L.cpu.gate + (size_t) j.e * XG_BYTES, XG_BYTES);
        memcpy(d.hstage + XG_BYTES, L.cpu.up + (size_t) j.e * XG_BYTES, XG_BYTES);
        memcpy(d.hstage + 2 * XG_BYTES, L.cpu.down + (size_t) j.e * XD_BYTES, XD_BYTES);
        cudaMemcpyAsync(d.cstage, d.hstage, X_BYTES, cudaMemcpyHostToDevice, d.cs);
        const uint64_t ug = (uint64_t) wg.ntiles * wg.nch, ud = (uint64_t) wd.ntiles * wd.nch;
        k_repack<<<(unsigned) ((ug + 7) / 8), 256, 0, d.cs>>>(d.cstage, dst, wg.rows, wg.rb, wg.cb, wg.nch, ug, 0);
        k_repack<<<(unsigned) ((ug + 7) / 8), 256, 0, d.cs>>>(d.cstage + XG_BYTES, dst + XG_BYTES, wg.rows, wg.rb, wg.cb, wg.nch, ug, 0);
        k_repack<<<(unsigned) ((ud + 7) / 8), 256, 0, d.cs>>>(d.cstage + 2 * XG_BYTES, dst + 2 * XG_BYTES, wd.rows, wd.rb, wd.cb, wd.nch, ud, 0);
        cudaStreamSynchronize(d.cs);
        const uint8_t * pv[3] = {dst, dst + XG_BYTES, dst + 2 * XG_BYTES};
        L.hg[j.e] = pv[0];
        L.hu[j.e] = pv[1];
        L.hd[j.e] = pv[2];
        cudaMemcpyAsync(L.pu + j.e, &pv[1], sizeof(void *), cudaMemcpyHostToDevice, d.cs);
        cudaMemcpyAsync(L.pd + j.e, &pv[2], sizeof(void *), cudaMemcpyHostToDevice, d.cs);
        cudaMemcpyAsync(L.pg + j.e, &pv[0], sizeof(void *), cudaMemcpyHostToDevice, d.cs);   // gate last: the kernels test it
        cudaStreamSynchronize(d.cs);
        if (g_cache.relock) {
            lock_expert(L, j.e, false);
            lock_expert(g.L[j.oil], j.oe, true);
        }
        {
            std::lock_guard<std::mutex> lk(g_cache.mu);
            g_cache.pending[(size_t) j.il * NE + j.e] = 0;
            ++g_cache.promoted;
        }
    }
}

static int cache_init(Glm & g) {
    Cache & c = g_cache;
    c.on = !(getenv("G2_ADAPT") && atoi(getenv("G2_ADAPT")) == 0);
    if (getenv("G2_PROMOTE_MIN")) c.promote_min = atoi(getenv("G2_PROMOTE_MIN"));
    if (getenv("G2_PROMOTE_MAX")) c.promote_max = atoi(getenv("G2_PROMOTE_MAX"));
    c.guard = getenv("G2_CACHE_GUARD") && atoi(getenv("G2_CACHE_GUARD"));
    c.recent.assign((size_t) NL * NE, 0.0f);
    c.relock = getenv("G2_RELOCK") && atoi(getenv("G2_RELOCK"));
    c.slot_of.assign((size_t) NL * NE, -1);
    c.last.assign((size_t) NL * NE, 0);
    c.misses.assign((size_t) NL * NE, 0.0f);
    c.pending.assign((size_t) NL * NE, 0);
    for (int i = 0; i < g.ndev; ++i) {
        Dev & d = g.dv[i];
        for (size_t k = 0; k < d.slots.size(); ++k) c.slot_of[(size_t) d.slots[k].il * NE + d.slots[k].e] = (int) k;
        d.rprev.assign((size_t) NL * NE, 0);
        if (!c.on) continue;
        CK(cudaSetDevice(d.id));
        CK(cudaStreamCreateWithFlags(&d.cs, cudaStreamNonBlocking));
        CK(cudaMalloc(&d.cstage, X_BYTES));
        CK(cudaHostAlloc((void **) &d.hstage, X_BYTES, cudaHostAllocDefault));
    }
    if (c.on)
        for (int i = 0; i < g.ndev; ++i) c.th.emplace_back(promoter, std::ref(g), i);
    return 0;
}

static void cache_stop() {
    {
        std::lock_guard<std::mutex> lk(g_cache.mu);
        g_cache.quit = true;
    }
    g_cache.cv.notify_all();
    for (auto & t : g_cache.th) t.join();
    g_cache.th.clear();
}

// after a token (all cards idle): update use/miss records from the routing-count diff, then queue promotions
static void cache_step(Glm & g) {
    Cache & c = g_cache;
    ++c.tick;
    std::vector<int> r((size_t) NL * NE);
    for (int i = 0; i < g.ndev; ++i) {
        Dev & d = g.dv[i];
        cudaSetDevice(d.id);
        cudaMemcpy(r.data(), d.rstat, r.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<std::pair<float, int>> cand;
        for (int il = 0; il < NL; ++il) {
            if (g.L[il].dev != i || g.L[il].dense) continue;
            for (int e = 0; e < NE; ++e) {
                const size_t k = (size_t) il * NE + e;
                const int used = r[k] - d.rprev[k];
                d.rprev[k] = r[k];
                if (!used) continue;
                c.last[k] = c.tick;
                if (c.guard) c.recent[k] += used;
                if (c.slot_of[k] < 0) {
                    c.misses[k] += used;
                    if (c.on && !c.pending[k] && c.misses[k] >= c.promote_min) cand.push_back({c.misses[k], (int) k});
                }
            }
        }
        if (!c.on || cand.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto & a, auto & b) { return a.first > b.first; });
        int np = 0;
        for (auto & [score, k] : cand) {
            if (np >= c.promote_max) break;
            // the card's least recently used, non-pending slot not used this token
            int vs = -1;
            uint64_t best = UINT64_MAX;
            for (size_t si = 0; si < d.slots.size(); ++si) {
                const size_t vk = (size_t) d.slots[si].il * NE + d.slots[si].e;
                if (c.pending[vk] || c.last[vk] >= c.tick) continue;
                if (c.guard && c.recent[k] <= c.recent[vk] * 1.10f) continue;
                if (c.last[vk] < best) { best = c.last[vk]; vs = (int) si; }
            }
            if (vs < 0) break;
            auto & sl = d.slots[vs];
            GLayer & VL = g.L[sl.il];
            const int oil = sl.il, oe = sl.e;
            const void * nul = nullptr;   // the victim leaves the tables before its slot is overwritten
            VL.hg[oe] = VL.hu[oe] = VL.hd[oe] = nullptr;
            cudaMemcpy(VL.pg + oe, &nul, sizeof(void *), cudaMemcpyHostToDevice);
            cudaMemcpy(VL.pu + oe, &nul, sizeof(void *), cudaMemcpyHostToDevice);
            cudaMemcpy(VL.pd + oe, &nul, sizeof(void *), cudaMemcpyHostToDevice);
            c.slot_of[(size_t) oil * NE + oe] = -1;
            const int il = k / NE, e = k % NE;
            sl.il = il;
            sl.e = e;
            c.slot_of[k] = vs;
            c.misses[k] = 0;
            {
                std::lock_guard<std::mutex> lk(c.mu);
                c.pending[k] = 1;
                c.q.push_back({i, vs, il, e, oil, oe});
            }
            ++np;
        }
        if (np) c.cv.notify_all();
    }
    if (c.tick % 64 == 0) {
        for (auto & m : c.misses) m *= 0.5f;
        if (c.guard) for (auto & f : c.recent) f *= 0.5f;
    }
}

static void save_counts(Glm & g) {
    std::vector<double> c((size_t) NL * NE, 0.0);
    const char * own = "E:\\ABU\\FAIE2\\engine\\glm\\route_counts.bin";
    if (FILE * f = fopen(own, "rb")) {
        if (fread(c.data(), sizeof(double), c.size(), f) != c.size()) std::fill(c.begin(), c.end(), 0.0);
        fclose(f);
    }
    std::vector<int> r((size_t) NL * NE);
    for (int i = 0; i < g.ndev; ++i) {
        cudaSetDevice(g.dv[i].id);
        cudaMemcpy(r.data(), g.dv[i].rstat, r.size() * 4, cudaMemcpyDeviceToHost);
        for (size_t k = 0; k < r.size(); ++k) c[k] += r[k];
    }
    if (FILE * f = fopen(own, "wb")) {
        fwrite(c.data(), sizeof(double), c.size(), f);
        fclose(f);
        printf("routing counts added to %s\n", own);
    }
}

// ---- the forward ----
// n rows of y = W x: a GEMV launch takes up to MAXT rows (each weight read once a launch), more rows a second launch
static void gemvr(const QW & w, const float * x, int xs, float * y, int ys, int n, cudaStream_t s) {
    for (int t0 = 0; t0 < n; t0 += MAXT)
        gemv(w, x + (size_t) t0 * xs, xs, y + (size_t) t0 * ys, ys, std::min(MAXT, n - t0), s);
}

// n rows: the GEMVs take the rows together, the row kernels take a grid row each, the recurrence scans each lane's
// rows in order
static void kda(Dev & d, GLayer & L, int n) {
    cudaStream_t s = d.s;
    gemvr(L.q, d.h, D, d.P, 3 * KQD, n, s);   // P is [row][q k v][KQD]
    gemvr(L.k, d.h, D, d.P + KQD, 3 * KQD, n, s);
    gemvr(L.v, d.h, D, d.P + 2 * KQD, 3 * KQD, n, s);
    gemvr(L.beta, d.h, D, d.braw, KH, n, s);
    gemvr(L.fa, d.h, D, d.fa, 128, n, s);
    gemvr(L.fb, d.fa, 128, d.fbo, KQD, n, s);
    gemvr(L.ga, d.h, D, d.gao, 128, n, s);
    gemvr(L.gb, d.gao, 128, d.gbo, KQD, n, s);
    k_kda_conv<<<dim3(3, n), 256, 0, s>>>(d.P, L.conv, L.hist, d.qn, d.kn, d.vv, n, d.rlane);
    k_kda_elem<<<n, 128, 0, s>>>(d.braw, d.fbo, L.dt, L.A, d.bet, d.gfin);
    k_kda_step<<<dim3(KH, n), KHD, 0, s>>>(d.qn, d.kn, d.vv, d.bet, d.gfin, d.gbo, L.onorm, d.o8k, L.S, n, d.rlane);
    gemvr(L.oproj, d.o8k, KQD, d.o4k, D, n, s);
}

static void mla(Dev & d, GLayer & L, int n) {
    cudaStream_t s = d.s;
    gemvr(L.qa, d.h, D, d.qar, QA, n, s);
    k_rmsn<<<n, 256, 0, s>>>(d.qar, QA, L.qan, d.qrn, QA, QA, nullptr, nullptr, 0);
    gemvr(L.qb, d.qrn, QA, d.qq, MQ, n, s);
    gemvr(L.kva, d.h, D, d.kvar, KVL, n, s);
    // every row's latent row into its lane's cache at its position, before any row attends (causal inside the chunk)
    k_rmsn<<<n, 256, 0, s>>>(d.kvar, KVL, L.kan, L.cache, KVL, KVL, d.rlane, d.rpos, CACHE_LANE);
    k_headgemv<T_Q3_K><<<dim3(MH * KVL / 4 / 8, n), 256, 0, s>>>(L.kb, MH * KVL, KVL, MHD, d.qq, MHD, d.qhat, MQ, MH * KVL);
    k_mla_scores<<<dim3(SCORE_BLOCKS, n), 256, 0, s>>>(d.qhat, L.cache, d.rlane, d.rpos, d.sc, MAXCTX);
    k_mla_softmax<<<dim3(MH, n), 256, 0, s>>>(d.sc, d.rpos, MAXCTX);
    k_mla_ctx<<<dim3(MH, 2, n), 256, 0, s>>>(d.sc, L.cache, d.rlane, d.rpos, d.ctx, MAXCTX);
    k_headgemv<T_Q3_K><<<dim3(MQ / 2 / 8, n), 256, 0, s>>>(L.vb, MQ, MHD, KVL, d.ctx, KVL, d.O, MH * KVL, MQ);
    gemvr(L.ao, d.O, MQ, d.o4k, D, n, s);
}

// wait-chain links of at most 0.6 s each: a forward of several rows can hold a CPU-lane job of many experts, and GPU1
// waits for all of GPU0's layers
constexpr int CPU_WAIT_LINKS = 32, HOP_WAIT_LINKS = 64;

static int g_gu_wpt2 = 5, g_dn_wpt2 = 2, g_dn_tb2 = 4;

static void moe_experts(Dev & d, GLayer & L, int n) {
    constexpr int CB = qcb<T_Q3_K, 256>(), HB = 8 * CB, NCHG = D / 256;
    const int wpt = g_gu_wpt2;
    const size_t smg = (size_t) wpt * (((NCHG + wpt - 1) / wpt > 1 ? 2 : 1) * 2 * HB + 16 * 4);
    launch_pdl(k_xgu<T_Q3_K>, dim3(FFE / 8, NEU * n), wpt * 32, smg, d.s, (const uint8_t * const *) L.pg,
               (const uint8_t * const *) L.pu, (const int *) d.sel, (const float *) d.h2, d.xact, wpt);
    constexpr int UB = 16 * qcb<T_Q4_K, 256>(), NCHD = FFE / 256;
    const int dw = g_dn_wpt2, tb = g_dn_tb2;
    const size_t smd = (size_t) tb * dw * (((NCHD + dw - 1) / dw > 1 ? 2 : 1) * UB + 16 * 4);
    launch_pdl(k_xdown<T_Q4_K>, dim3(D / 16 / tb, NEU * n), tb * dw * 32, smd, d.s, (const uint8_t * const *) L.pd,
               (const int *) d.sel, (const float *) d.xact, d.dpart, dw);
}

static void layer(Glm & g, int il, int n) {
    GLayer & L = g.L[il];
    Dev & d = g.dv[L.dev];
    cudaStream_t s = d.s;
    gemvr(L.hca, d.st, HCD, d.cw, NMIX, n, s);
    k_mhc<<<n, 1024, 0, s>>>(d.st, d.cw, L.hca_base, L.hca_scale, L.anorm, d.post, d.comb, d.h);
    if (L.mla) mla(d, L, n);
    else kda(d, L, n);
    k_mix<<<dim3(D / 256, n), 256, 0, s>>>(d.post, d.comb, d.o4k, d.st, d.st2);
    gemvr(L.hcf, d.st2, HCD, d.cw, NMIX, n, s);
    k_mhc<<<n, 1024, 0, s>>>(d.st2, d.cw, L.hcf_base, L.hcf_scale, L.fnorm, d.post, d.comb, d.h2);
    if (L.dense) {
        gemvr(L.fg, d.h2, D, d.fgb, DFF, n, s);
        gemvr(L.fu, d.h2, D, d.fub, DFF, n, s);
        k_swiglu<<<n * DFF / 256, 256, 0, s>>>(d.fgb, d.fub, d.act, n * DFF);
        gemvr(L.fd, d.act, DFF, d.mo, D, n, s);
    } else {
        k_router<<<dim3(NE / 8, n), 256, 0, s>>>(L.router, d.h2, d.rlog);
        k_topk<<<n, 320, 0, s>>>(d.rlog, L.rbias, d.sel, d.wsel, (const uint8_t * const *) L.pg, d.miss,
                                 d.rstat + (size_t) il * NE, d.hm, d.cdone, L.zcm, d.zmiss);
        k_cpu_post<<<1, 1024, 0, s>>>(d.h2, d.sel, d.wsel, d.miss, n, il, g.job, d.posted);
        gemvr(L.fg, d.h2, D, d.fgb, FFE, n, s);
        gemvr(L.fu, d.h2, D, d.fub, FFE, n, s);
        k_swiglu<<<n * FFE / 256, 256, 0, s>>>(d.fgb, d.fub, d.act, n * FFE);
        gemvr(L.fd, d.act, FFE, d.ysh, D, n, s);
        moe_experts(d, L, n);
        if (L.zcm) {   // this GPU's share of the cold experts, from RAM, while the CPU lane computes the rest
            k_zplan<<<1, 32, 0, s>>>(d.sel, d.zmiss, n, d.zp);
            k_zgu<<<dim3(FFE / 8, n * NEU), 256, 0, s>>>(L.cpu.gate, L.cpu.up, d.zp, d.h2, d.xact);
            k_zdown<<<dim3(D / 8, n * NEU), 256, 0, s>>>(L.cpu.down, d.zp, d.xact, d.dpart);
        }
        if (!conditional_wait(s, d.wait_capture, [&](cudaGraphConditionalHandle handle, cudaStream_t body) {
                k_cpu_cond_wait<<<1, 32, 0, body>>>(g.job, d.posted, d.miss, n, d.cdone, d.cpu_wait_state, handle);
            }))
            for (int w = 0; w < CPU_WAIT_LINKS; ++w) k_cpu_wait<<<1, 32, 0, s>>>(g.job, d.posted, d.miss, n, d.cdone);
        k_moe_combine<<<dim3(D / 256, n), 256, 0, s>>>(d.ysh, d.dpart, d.wsel, d.miss, g.job, d.cdone, d.mo, d.d_err);
    }
    k_mix<<<dim3(D / 256, n), 256, 0, s>>>(d.post, d.comb, d.mo, d.st2, d.st);
}

// one card's share of a forward of n rows: rows in -> [embed | hop in] -> its layers -> [hop out | head + argmax of
// rows h0..n-1 (logits only for those rows)]
static void enqueue_dev(Glm & g, int di, int n, int h0) {
    Dev & d = g.dv[di];
    cudaSetDevice(d.id);
    k_rows<<<1, 32, 0, d.s>>>(g.hlane, g.hpos, d.rlane, d.rpos, n);
    if (di == 0) k_embed<<<n, D / 32, 0, d.s>>>(g.tok_embd, g.tok, d.st);
    else {
        k_hop_next<<<1, 1, 0, d.s>>>(d.hseq, d.hdone);
        if (!conditional_wait(d.s, d.wait_capture, [&](cudaGraphConditionalHandle handle, cudaStream_t body) {
                k_hop_cond_wait<<<1, 32, 0, body>>>(g.hflag, d.hseq, d.hdone, d.hop_wait_state, handle);
            }))
            for (int w = 0; w < HOP_WAIT_LINKS; ++w) k_hop_wait<<<1, 32, 0, d.s>>>(g.hflag, d.hseq, d.hdone);
        k_hop_in<<<1, 1024, 0, d.s>>>(g.hbox, d.hdone, d.st, d.d_err, n);
    }
    for (int il = 0; il < NL; ++il)
        if (g.L[il].dev == di) layer(g, il, n);
    if (di == g.ndev - 1) {
        k_head_norm<<<n - h0, 1024, 0, d.s>>>(d.st, g.out_norm, d.hn, h0);
        gemvr(g.head, d.hn, D, d.logits, VOCAB, n - h0, d.s);
        k_argmax<<<n - h0, 1024, 0, d.s>>>(d.logits, d.am, g.ntok, h0);
    } else {
        k_hop_out<<<1, 1024, 0, d.s>>>(d.st, g.hbox, g.hflag, d.hseq, n);
    }
}

// one forward of the n rows the host wrote (g.tok / g.hlane / g.hpos): the cards in order, one CUDA graph per (n, head
// rows) captured on first use (G2_GRAPH=0: direct launches). Returns 0, or -1 with g_err set.
static bool g_graphs = true;
static int forward(Glm & g, int n, int h0) {
    const int hk = h0 == 0 && n > 1 ? 1 : 0;
    for (int i = 0; i < g.ndev; ++i) {
        Dev & d = g.dv[i];
        cudaSetDevice(i);
        if (!g_graphs) { enqueue_dev(g, i, n, h0); continue; }
        if (!d.gx[n][hk]) {
            cudaGraph_t gr;
            cudaStreamBeginCapture(d.s, cudaStreamCaptureModeThreadLocal);
            enqueue_dev(g, i, n, h0);
            if (cudaStreamEndCapture(d.s, &gr) != cudaSuccess || cudaGraphInstantiate(&d.gx[n][hk], gr, 0) != cudaSuccess) {
                g_err = std::string("graph capture (n ") + std::to_string(n) + ") on GPU" + std::to_string(i) + ": " +
                        cudaGetErrorString(cudaGetLastError());
                return -1;
            }
            cudaGraphDestroy(gr);
        }
        cudaGraphLaunch(d.gx[n][hk], d.s);
    }
    cudaSetDevice(g.ndev - 1);
    cudaError_t e = cudaStreamSynchronize(g.dv[g.ndev - 1].s);
    unsigned herr = 0;
    for (int i = 0; i < g.ndev && e == cudaSuccess; ++i) {
        cudaSetDevice(i);
        unsigned x = 0;
        e = cudaMemcpy(&x, g.dv[i].d_err, 4, cudaMemcpyDeviceToHost);
        herr |= x;
    }
    if (e != cudaSuccess || herr) {
        g_err = std::string(cudaGetErrorString(e)) + " (hand-off flags " + std::to_string(herr) + ")";
        return -1;
    }
    return 0;
}

// one lane's prompt toks[p0..np-1] at positions p0.. in chunks of up to `chunk` rows per forward (cache step after each);
// returns the first generated token (the argmax of the last prompt row), or -1
static int prefill(Glm & g, const std::vector<int> & toks, int p0, int np, int chunk, int lane) {
    int nx = -1;
    for (int p = p0; p < np; p += chunk) {
        const int n = std::min(chunk, np - p);
        for (int r = 0; r < n; ++r) {
            ((volatile int *) g.tok)[r] = toks[p + r];
            ((volatile int *) g.hlane)[r] = lane;
            ((volatile int *) g.hpos)[r] = p + r;
        }
        if (forward(g, n, n - 1)) return -1;
        cache_step(g);
        nx = ((volatile int *) g.ntok)[n - 1];
    }
    return nx;
}

static void write_npy(const char * path, const float * d, int cols) {
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (1, " + std::to_string(cols) + "), }";
    hdr += std::string(64 - (10 + hdr.size() + 1) % 64, ' ');
    hdr += '\n';
    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    const uint16_t lh = (uint16_t) hdr.size();
    f.write((const char *) &lh, 2);
    f.write(hdr.data(), hdr.size());
    f.write((const char *) d, (size_t) cols * 4);
}

// fresh conversation on a lane: its recurrent state (KDA S + conv history) zeroed on every card (positions are the
// host's; the MLA cache rows are written before they are read)
static int reset_lane(Glm & g, int lane) {
    for (int il = 0; il < NL; ++il) {
        GLayer & L = g.L[il];
        if (L.mla) continue;
        CK(cudaSetDevice(L.dev));
        CK(cudaMemset(L.S + (size_t) lane * S_LANE, 0, S_LANE * 4));
        CK(cudaMemset(L.hist + (size_t) lane * HIST_LANE, 0, HIST_LANE * 4));
    }
    for (int i = 0; i < g.ndev; ++i) {
        CK(cudaSetDevice(i));
        CK(cudaDeviceSynchronize());
    }
    return 0;
}
static int reset_state(Glm & g) { return reset_lane(g, 0); }

// warm the file cache with the experts that have no VRAM slot (the CPU lane reads them in place): one byte per page,
// 16 threads; they stay as standby pages (no commit charge), so the lane reads RAM, not the SSD
static void prefetch_cold(Glm & g) {
    std::vector<std::pair<const uint8_t *, size_t>> ranges;
    for (int il = 0; il < NL; ++il) {
        GLayer & L = g.L[il];
        if (L.dense) continue;
        for (int e = 0; e < NE; ++e)
            if (!L.hg[e]) {
                ranges.push_back({L.cpu.gate + (size_t) e * XG_BYTES, XG_BYTES});
                ranges.push_back({L.cpu.up + (size_t) e * XG_BYTES, XG_BYTES});
                ranges.push_back({L.cpu.down + (size_t) e * XD_BYTES, XD_BYTES});
            }
    }
    auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next{0};
    std::atomic<unsigned long long> sink{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 16; ++t)
        th.emplace_back([&] {
            unsigned long long acc = 0;
            for (size_t i; (i = next++) < ranges.size();)
                for (size_t o = 0; o < ranges[i].second; o += 4096) acc += ((volatile const uint8_t *) ranges[i].first)[o];
            sink += acc;
        });
    for (auto & t : th) t.join();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    printf("prefetched %zu cold expert pieces (%.1f GB) in %.1f s; RAM available after: %.1f GB of %.1f\n", ranges.size(),
           ranges.size() / 3 * X_BYTES / 1e9, sec, ms.ullAvailPhys / 1e9, ms.ullTotalPhys / 1e9);
}

// lock the experts without a VRAM slot into physical memory, most-routed first: VirtualLock on the file mapping (file-
// backed pages carry no commit charge, unlike pinned copies), after raising this process's working-set floor. Pages
// that do not fit stay pageable (read in place, through the file cache).
static void lock_cold(Glm & g) {
    std::vector<std::tuple<double, const uint8_t *, size_t>> r;
    for (int il = 0; il < NL; ++il) {
        GLayer & L = g.L[il];
        if (L.dense) continue;
        for (int e = 0; e < NE; ++e)
            if (!L.hg[e]) {
                const double c = g.counts[(size_t) il * NE + e];
                r.emplace_back(c, L.cpu.gate + (size_t) e * XG_BYTES, XG_BYTES);
                r.emplace_back(c, L.cpu.up + (size_t) e * XG_BYTES, XG_BYTES);
                r.emplace_back(c, L.cpu.down + (size_t) e * XD_BYTES, XD_BYTES);
            }
    }
    std::sort(r.begin(), r.end(), [](auto & a, auto & b) { return std::get<0>(a) > std::get<0>(b); });
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    const size_t keep_free = (size_t) (getenv("G2_RAM_FREE_GB") ? atof(getenv("G2_RAM_FREE_GB")) : 8.0) * 1e9;
    size_t want = 0;
    for (auto & x : r) want += std::get<2>(x) + 8192;
    const size_t room = ms.ullTotalPhys > keep_free + (12ull << 30) ? ms.ullTotalPhys - keep_free - (12ull << 30) : 0;
    want = std::min(want, room);
    if (!SetProcessWorkingSetSizeEx(GetCurrentProcess(), want + (2ull << 30), want + (6ull << 30), QUOTA_LIMITS_HARDWS_MIN_ENABLE))
        printf("lock: working-set floor %.1f GB refused (%lu)\n", want / 1e9, GetLastError());
    const size_t original_pieces = r.size();
    if (getenv("G2_LOCK_COALESCE") && atoi(getenv("G2_LOCK_COALESCE"))) {
        // Select by routing importance first, then lock those exact pages in address order.
        // Adjacent/overlapping file pages need only one VirtualLock call.
        std::vector<std::pair<uintptr_t, uintptr_t>> ranges;
        size_t budget = 0;
        for (auto & piece : r) {
            uintptr_t begin = (uintptr_t) std::get<1>(piece) & ~(uintptr_t) 4095;
            uintptr_t end = ((uintptr_t) std::get<1>(piece) + std::get<2>(piece) + 4095) & ~(uintptr_t) 4095;
            if (end - begin > want - budget) break;
            budget += end - begin;
            ranges.push_back({begin, end});
        }
        std::sort(ranges.begin(), ranges.end());
        std::vector<std::pair<uintptr_t, uintptr_t>> merged;
        for (auto range : ranges) {
            if (!merged.empty() && range.first <= merged.back().second)
                merged.back().second = std::max(merged.back().second, range.second);
            else merged.push_back(range);
        }
        r.clear();
        for (auto range : merged) r.emplace_back(0.0, (const uint8_t *) range.first, range.second - range.first);
        printf("lock plan: %zu expert pieces -> %zu contiguous page ranges\n", original_pieces, r.size());
        fflush(stdout);
    }
    auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next{0}, locked{0}, bytes{0};
    std::atomic<bool> full{false};
    std::vector<std::thread> th;
    for (int t = 0; t < 8; ++t)
        th.emplace_back([&] {
            for (size_t i; !full && (i = next++) < r.size();) {
                const uintptr_t a = (uintptr_t) std::get<1>(r[i]) & ~(uintptr_t) 4095;
                const size_t n = (((uintptr_t) std::get<1>(r[i]) + std::get<2>(r[i]) + 4095) & ~(uintptr_t) 4095) - a;
                if (bytes + n > want) { full = true; break; }
                if (VirtualLock((void *) a, n)) { ++locked; bytes += n; }
                else full = true;
            }
        });
    for (auto & t : th) t.join();
    GlobalMemoryStatusEx(&ms);
    printf("locked %zu of %zu cold expert pieces (%.1f GB) in %.1f s; RAM available after: %.1f GB\n", locked.load(),
           r.size(), bytes / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
           ms.ullAvailPhys / 1e9);
}

// G2_ZC=f0[,f1]: register the expert tensors' pages of the mapped GGUF for GPU access (portable, mapped, read-only; the
// kernels use the host addresses through UVA) and give card i the cold experts whose (layer, expert) hash falls below
// f_i (GPU1's link is Gen4 x8, half GPU0's, so it takes a smaller share)
static int zc_init(Glm & g, const char * spec) {
    float f[2] = {0.0f, 0.0f};
    if (sscanf(spec, "%f,%f", &f[0], &f[1]) < 2) f[1] = f[0];
    std::vector<std::pair<uintptr_t, uintptr_t>> r;
    for (int il = 0; il < NL; ++il) {
        const GLayer & L = g.L[il];
        if (L.dense) continue;
        const uint8_t * t[3] = {L.cpu.gate, L.cpu.up, L.cpu.down};
        const size_t n[3] = {NE * XG_BYTES, NE * XG_BYTES, NE * XD_BYTES};
        for (int k = 0; k < 3; ++k)
            r.push_back({(uintptr_t) t[k] & ~(uintptr_t) 4095, ((uintptr_t) t[k] + n[k] + 4095) & ~(uintptr_t) 4095});
    }
    std::sort(r.begin(), r.end());
    std::vector<std::pair<uintptr_t, uintptr_t>> m;
    for (auto & x : r)
        if (!m.empty() && x.first <= m.back().second) m.back().second = std::max(m.back().second, x.second);
        else m.push_back(x);
    auto t0 = std::chrono::steady_clock::now();
    size_t tot = 0;
    for (auto & x : m) {
        cudaError_t e = cudaHostRegister((void *) x.first, x.second - x.first,
                                         cudaHostRegisterPortable | cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        if (e != cudaSuccess) FAIL(std::string("cudaHostRegister of the expert pages: ") + cudaGetErrorString(e));
        tot += x.second - x.first;
    }
    int nz[2] = {0, 0};
    for (int il = 0; il < NL; ++il) {
        GLayer & L = g.L[il];
        if (L.dense) continue;
        std::vector<uint8_t> z(NE);
        for (int e = 0; e < NE; ++e) {
            const uint32_t h = (uint32_t) (il * NE + e) * 2654435761u;
            z[e] = (h >> 8) % 10000 < (uint32_t) (f[L.dev] * 10000.0f);
            nz[L.dev] += z[e];
        }
        if (dmalloc(g.dv[L.dev], &L.zcm, NE)) return -1;
        CK(cudaMemcpy(L.zcm, z.data(), NE, cudaMemcpyHostToDevice));
    }
    printf("zero-copy experts: %zu ranges, %.1f GB registered in %.1f s; GPU0 takes %d, GPU1 %d of the experts when cold "
           "(shares %.2f / %.2f)\n", m.size(), tot / 1e9,
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), nz[0], nz[1], f[0], f[1]);
    return 0;
}

int main(int argc, char ** argv) {
    // --serve: one load, then requests on stdin and tokens on stdout (serve/faie_glm_server.py is the HTTP side)
    const bool serve = argc >= 2 && !strcmp(argv[1], "--serve");
    if (!serve && argc < 3) {
        printf("usage: %s <ids.csv> <new_tokens>\n       %s --serve\n", argv[0], argv[0]);
        return 1;
    }
    std::vector<int> tokens;
    {
        std::string s(argv[1]), cur;
        for (char c : s + ",") {
            if (c == ',') {
                if (!cur.empty()) tokens.push_back(atoi(cur.c_str()));
                cur.clear();
            } else cur += c;
        }
    }
    if (serve) tokens.clear();
    const int nnew = serve ? 0 : atoi(argv[2]);
    const bool graphs = !(getenv("G2_GRAPH") && atoi(getenv("G2_GRAPH")) == 0);
    g_graphs = graphs;
    g_lanes = std::max(1, std::min(64, getenv("G2_LANES") ? atoi(getenv("G2_LANES")) : (serve ? MAXR : 1)));
    const int chunk = std::max(1, std::min(MAXR, getenv("G2_CHUNK") ? atoi(getenv("G2_CHUNK")) : MAXR));
    const int threads = getenv("G2_THREADS") ? atoi(getenv("G2_THREADS")) : 24;
    if ((int) tokens.size() + nnew > MAXCTX) {
        printf("this stage handles %d positions (indexer-free); asked for %zu\n", MAXCTX, tokens.size() + nnew);
        return 1;
    }
    static Glm g;
    auto fail = [&](const char * where) {
        printf("FAIL %s: %s\n", where, g_err.c_str());
        return 1;
    };
    int ngpu = 0;
    cudaGetDeviceCount(&ngpu);
    g.ndev = std::min(ngpu, getenv("G2_GPUS") ? atoi(getenv("G2_GPUS")) : 2);
    if (getenv("G2_SPLIT")) g.split = atoi(getenv("G2_SPLIT"));
    cudaDeviceProp prop;
    for (int i = 0; i < g.ndev; ++i) {
        g.dv[i].id = i;
        if (cudaSetDevice(i) != cudaSuccess || cudaSetDeviceFlags(cudaDeviceMapHost) != cudaSuccess) {
            cudaGetLastError();   // flags already set by an earlier context: fine
        }
        cudaStreamCreateWithFlags(&g.dv[i].s, cudaStreamNonBlocking);
        g.dv[i].stage_n = 560u << 20;
        if (cudaMalloc(&g.dv[i].stage, g.dv[i].stage_n) != cudaSuccess) return fail("staging buffer");
    }
    cudaGetDeviceProperties(&prop, 0);
    nsm_g = prop.multiProcessorCount;
    const char * base = "E:\\ABU\\MODELS\\llm\\glm-5.3-flash-uncensored\\Q3_K_M_fixed\\GLM-5.3-Flash-Uncensored-Q3_K_M-0000";
    std::vector<std::string> shards;
    for (int i = 1; i <= 4; ++i) shards.push_back(std::string(base) + std::to_string(i) + "-of-00004.gguf");
    if (!g.m.open(shards)) return 1;
    for (auto & sp : shards)
        g.ub.push_back(CreateFileA(sp.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, nullptr));
    auto t0 = std::chrono::steady_clock::now();
    for (int il = 0; il < NL; ++il)
        if (load_layer(g, il)) return fail(("layer " + std::to_string(il)).c_str());
    Dev & d0 = g.dv[0];
    Dev & dl = g.dv[g.ndev - 1];
    if (load_raw(g, d0, "token_embd.weight", T_Q3_K, &g.tok_embd) || load_f32(g, dl, "output_norm.weight", D, &g.out_norm) ||
        load_qw(g, dl, "output.weight", g.head))
        return fail("globals");
    for (int i = 0; i < g.ndev; ++i)
        if (alloc_work(g, g.dv[i])) return fail("workspace");
    if (cudaHostAlloc((void **) &g.job, sizeof(GlmCpuJob), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void **) &g.hbox, (size_t) MAXR * HCD * 4 + 256, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void **) &g.tok, 1024, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
        return fail("pinned blocks");
    memset(g.job, 0, sizeof(GlmCpuJob));
    memset(g.hbox, 0, (size_t) MAXR * HCD * 4 + 256);
    memset(g.tok, 0, 1024);
    g.hflag = (unsigned *) (g.hbox + (size_t) MAXR * HCD + 32);   // its own 128-byte line past the box
    g.hlane = g.tok + 64;    // rows block: tok[0..], lane, pos, argmax, each on its own 256-byte stretch
    g.hpos = g.tok + 128;
    g.ntok = g.tok + 192;
    const double wsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    load_counts(g);
    {   // both cards at once (each its own NVMe reads and copies)
        int rc[2] = {0, 0};
        std::vector<std::thread> th;
        for (int i = 0; i < g.ndev; ++i) th.emplace_back([&, i] { rc[i] = place_experts(g, g.dv[i]); });
        for (auto & t : th) t.join();
        if (rc[0] || rc[1]) return fail("expert slots");
    }
    for (int i = 0; i < g.ndev; ++i) {
        cudaSetDevice(i);
        cudaFree(g.dv[i].stage);
        g.dv[i].stage = nullptr;
        if (cudaDeviceSynchronize() != cudaSuccess) return fail("load");
    }
    printf("loaded in %.1f s (weights %.1f s): GPU0 %.2f GB weights + %.1f GB experts",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), wsec, d0.bytes / 1e9, d0.xbytes / 1e9);
    if (g.ndev > 1) printf(", GPU1 %.2f GB + %.1f GB (layers %d-44)", g.dv[1].bytes / 1e9, g.dv[1].xbytes / 1e9, g.split);
    printf(" [%s]\n", prop.name);
    fflush(stdout);

    if (getenv("G2_PREFETCH") && atoi(getenv("G2_PREFETCH"))) prefetch_cold(g);
    if (!(getenv("G2_LOCK") && atoi(getenv("G2_LOCK")) == 0)) lock_cold(g);
    if (getenv("G2_ZC") && zc_init(g, getenv("G2_ZC"))) return fail("zero-copy experts");
    if (cache_init(g)) return fail("expert cache");
    std::atomic<bool> quit{false};
    std::thread lane(glm_cpu_lane, g.job, g.cpu_layers, &quit, threads);
    auto stop = [&](int rc) {
        if (!quit) {
            quit = true;
            lane.join();
            cache_stop();
            if (rc && getenv("G2_RSTAT_SAVE") && atoi(getenv("G2_RSTAT_SAVE"))) save_counts(g);
        }
        return rc;
    };
    if (serve) {
        // Continuous batching. Request lines (stdin):
        //   R <rid> <max_new> <stop ids csv, or -> <prompt ids csv>     replies  T <rid> <id> ... END <rid> <prompt>
        //                                                                <generated> <ttft ms> <decode tok/s>  (or ERR <rid> <why>)
        //   <max_new> <stops> <prompt>   (no id: the one-at-a-time form) replies  T <id> ... END ...
        //   STATS                        replies  STATS <vram hits> <misses> <promotions> <cpu busy s> <cpu jobs>
        //                                         <cpu experts> <slots GPU0> <slots GPU1>   (since load)
        // Every request takes a free lane (its own KDA state, MLA cache, positions); a request waits while all lanes are
        // busy. Each forward carries one decode row of every lane past its prompt, then prompt chunks (up to G2_CHUNK
        // rows of a lane) of lanes still reading their prompt, up to MAXR rows. A row's math does not depend on the
        // other rows of its forward.
        auto csv = [](const std::string & s) {
            std::vector<int> v;
            std::string cur;
            for (char c : s + ",") {
                if (c == ',') {
                    if (!cur.empty() && cur != "-") v.push_back(atoi(cur.c_str()));
                    cur.clear();
                } else if (c != ' ' && c != '\r') cur += c;
            }
            return v;
        };
        using clk = std::chrono::steady_clock;
        struct Req {
            std::string rid;           // empty: the one-at-a-time form
            std::vector<int> toks, stops;
            int nprompt = 0, nmax = 0, fed = 0, ngen = 0;
            long long seq = 0;
            clk::time_point t_arr, t_first, t_last;
        };
        std::mutex qm;
        std::condition_variable qcv;
        std::deque<std::string> lines;
        bool eof = false;
        std::thread([&] {
            for (std::string l; std::getline(std::cin, l);) {
                std::lock_guard<std::mutex> lk(qm);
                lines.push_back(l);
                qcv.notify_one();
            }
            std::lock_guard<std::mutex> lk(qm);
            eof = true;
            qcv.notify_one();
        }).detach();
        std::deque<std::unique_ptr<Req>> waiting;
        std::vector<std::unique_ptr<Req>> lanes(g_lanes);
        std::vector<char> used(g_lanes, 0);
        long long seq = 0;
        printf("READY %d %d\n", MAXCTX, g_lanes);
        fflush(stdout);
        for (;;) {
            std::deque<std::string> got;
            {
                std::unique_lock<std::mutex> lk(qm);
                bool idle = waiting.empty();
                for (auto & q : lanes) idle = idle && !q;
                if (idle) qcv.wait(lk, [&] { return !lines.empty() || eof; });
                got.swap(lines);
                if (idle && got.empty() && eof) break;
            }
            for (std::string & line : got) {
                if (line.rfind("STATS", 0) == 0) {   // counters since load, for the harness (bench/pi_row.py)
                    unsigned long long hits = 0, misses = 0;
                    for (int i = 0; i < g.ndev; ++i) {
                        unsigned long long hm[2] = {0, 0};
                        cudaSetDevice(i);
                        cudaMemcpy(hm, g.dv[i].hm, 16, cudaMemcpyDeviceToHost);
                        hits += hm[0];
                        misses += hm[1];
                    }
                    double busy = 0;
                    long long nex = 0, njobs = 0;
                    glm_cpu_stats(&busy, &nex, &njobs);
                    printf("STATS %llu %llu %llu %.3f %lld %lld %zu %zu\n", hits, misses, g_cache.promoted, busy, njobs, nex,
                           g.dv[0].slots.size(), g.ndev > 1 ? g.dv[1].slots.size() : 0);
                    continue;
                }
                auto q = std::make_unique<Req>();
                q->t_arr = clk::now();
                std::string body = line;
                if (body.size() > 2 && body[0] == 'R' && body[1] == ' ') {
                    const size_t sp = body.find(' ', 2);
                    q->rid = body.substr(2, sp == std::string::npos ? std::string::npos : sp - 2);
                    body = sp == std::string::npos ? std::string() : body.substr(sp + 1);
                }
                const std::string tag = q->rid.empty() ? "" : q->rid + " ";
                const size_t a = body.find(' '), b = a == std::string::npos ? a : body.find(' ', a + 1);
                if (b == std::string::npos) {
                    printf("ERR %sbad request line\n", q->rid.empty() ? "" : tag.c_str());
                    continue;
                }
                q->stops = csv(body.substr(a + 1, b - a - 1));
                q->toks = csv(body.substr(b + 1));
                q->nprompt = (int) q->toks.size();
                q->nmax = std::min(atoi(body.substr(0, a).c_str()), MAXCTX - q->nprompt);
                if (q->nprompt < 1 || q->nmax < 1) {
                    printf("ERR %sprompt of %d tokens leaves no room in %d positions\n", tag.c_str(), q->nprompt, MAXCTX);
                    continue;
                }
                q->seq = seq++;
                waiting.push_back(std::move(q));
            }
            for (int l = 0; l < g_lanes && !waiting.empty(); ++l) {
                if (lanes[l]) continue;
                if (used[l] && reset_lane(g, l)) return stop(1);
                used[l] = 1;
                lanes[l] = std::move(waiting.front());
                waiting.pop_front();
            }
            // the forward's rows: decode rows first, then prompt chunks (oldest request first)
            int n = 0, rl[MAXR];
            bool out[MAXR];
            for (int l = 0; l < g_lanes && n < MAXR; ++l) {
                Req * q = lanes[l].get();
                if (!q || q->fed < q->nprompt) continue;
                ((volatile int *) g.tok)[n] = q->toks.back();
                ((volatile int *) g.hlane)[n] = l;
                ((volatile int *) g.hpos)[n] = (int) q->toks.size() - 1;
                rl[n] = l;
                out[n++] = true;
            }
            std::vector<int> pf;
            for (int l = 0; l < g_lanes; ++l)
                if (lanes[l] && lanes[l]->fed < lanes[l]->nprompt) pf.push_back(l);
            std::sort(pf.begin(), pf.end(), [&](int x, int y) { return lanes[x]->seq < lanes[y]->seq; });
            for (int l : pf) {
                Req * q = lanes[l].get();
                const int k = std::min({chunk, q->nprompt - q->fed, MAXR - n});
                for (int i = 0; i < k; ++i) {
                    ((volatile int *) g.tok)[n] = q->toks[q->fed + i];
                    ((volatile int *) g.hlane)[n] = l;
                    ((volatile int *) g.hpos)[n] = q->fed + i;
                    rl[n] = l;
                    out[n++] = i == k - 1 && q->fed + k == q->nprompt;
                }
                q->fed += k;
            }
            // STATS and validation errors must reach pipe clients even when no inference row is scheduled.
            fflush(stdout);
            if (!n) continue;
            bool one = true;
            for (int r = 1; r < n; ++r) one = one && rl[r] == rl[0];
            if (forward(g, n, one ? n - 1 : 0)) {
                printf("FAIL: serve: %s\n", g_err.c_str());
                fflush(stdout);
                return stop(1);
            }
            cache_step(g);
            const auto now = clk::now();
            for (int r = 0; r < n; ++r) {
                if (!out[r]) continue;
                Req * q = lanes[rl[r]].get();
                const int nx = ((volatile int *) g.ntok)[r];
                q->toks.push_back(nx);
                if (++q->ngen == 1) q->t_first = now;
                q->t_last = now;
                const std::string tag = q->rid.empty() ? "" : q->rid + " ";
                printf("T %s%d\n", tag.c_str(), nx);
                if (q->ngen >= q->nmax || std::find(q->stops.begin(), q->stops.end(), nx) != q->stops.end()) {
                    const double ttft = std::chrono::duration<double, std::milli>(q->t_first - q->t_arr).count();
                    const double dec = std::chrono::duration<double>(q->t_last - q->t_first).count();
                    printf("END %s%d %d %.1f %.2f\n", tag.c_str(), q->nprompt, q->ngen, ttft,
                           q->ngen > 1 && dec > 0 ? (q->ngen - 1) / dec : 0.0);
                    lanes[rl[r]].reset();
                }
            }
            fflush(stdout);
        }
        return stop(0);
    }
    // prompts: argv[1] (ids, comma-separated), or G2_PROMPTS = a file of id lines (one conversation each, state reset
    // between them, one load for all)
    std::vector<std::vector<int>> prompts;
    if (getenv("G2_PROMPTS")) {
        std::ifstream f(getenv("G2_PROMPTS"));
        for (std::string line; std::getline(f, line);) {
            std::vector<int> ids;
            std::string cur;
            for (char c : line + ",") {
                if (c == ',') {
                    if (!cur.empty()) ids.push_back(atoi(cur.c_str()));
                    cur.clear();
                } else if (c != ' ' && c != '\r') cur += c;
            }
            if (!ids.empty() && (int) ids.size() + nnew <= MAXCTX) prompts.push_back(ids);
        }
    } else {
        prompts.push_back(tokens);
    }
    double t_all = 0, t_pre_all = 0;
    int n_all = 0, n_pre_all = 0;
    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        if (pi > 0 && reset_state(g)) return stop(1);
        std::vector<int> toks = prompts[pi];
        double t_dec = 0;
        int ndec = 0;
        const int nprompt = (int) toks.size();
        auto show = [&](int step, int nx, double ms) {
            if (!getenv("G2_QUIET")) printf("step %d: tok=%d (%.1f ms)\n", step, nx, ms);
            if (getenv("G2_TOP")) {   // top-3 log-probabilities of the last row computed, to compare with llama.cpp's n_probs
                std::vector<float> lg(VOCAB);
                cudaSetDevice(g.ndev - 1);
                cudaMemcpy(lg.data(), dl.logits, VOCAB * 4, cudaMemcpyDeviceToHost);
                const float mx = *std::max_element(lg.begin(), lg.end());
                double se = 0;
                for (float v : lg) se += exp((double) v - mx);
                std::vector<int> ix(VOCAB);
                for (int i = 0; i < VOCAB; ++i) ix[i] = i;
                std::partial_sort(ix.begin(), ix.begin() + 3, ix.end(), [&](int a, int b) { return lg[a] > lg[b]; });
                printf("   top3:");
                for (int k = 0; k < 3; ++k) printf(" (%d, %.3f)", ix[k], lg[ix[k]] - mx - log(se));
                printf("\n");
            }
            fflush(stdout);
        };
        auto tp = std::chrono::steady_clock::now();
        int nx = nnew > 0 ? prefill(g, toks, 0, nprompt, chunk, 0) : -2;
        const double t_pre = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
        if (nx == -1) {
            printf("FAIL: prompt %zu prefill: %s\n", pi, g_err.c_str());
            return stop(1);
        }
        if (nx >= 0) {
            toks.push_back(nx);
            show(nprompt - 1, nx, t_pre);
            double busy = 0, worst = 0;
            long long nex = 0, njobs = 0;
            glm_cpu_stats(&busy, &nex, &njobs);
            glm_cpu_worst(&worst);
            printf("prefill %zu: %d tokens in %.1f ms = %.2f tok/s (ttft), %d per forward | so far: CPU lane %lld jobs, "
                   "busy %.1f s, slowest %.0f ms, %llu promotions\n", pi, nprompt, t_pre, 1000.0 * nprompt / t_pre, chunk,
                   njobs, busy, worst * 1e3, g_cache.promoted);
            t_pre_all += t_pre;
            n_pre_all += nprompt;
        }
        for (int step = nprompt; nx >= 0 && step < nprompt + nnew - 1; ++step) {
            ((volatile int *) g.tok)[0] = nx;
            ((volatile int *) g.hlane)[0] = 0;
            ((volatile int *) g.hpos)[0] = step;
            auto ts = std::chrono::steady_clock::now();
            if (forward(g, 1, 0)) {
                printf("FAIL: prompt %zu step %d: %s\n", pi, step, g_err.c_str());
                return stop(1);
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
            cache_step(g);
            nx = ((volatile int *) g.ntok)[0];
            toks.push_back(nx);
            t_dec += ms;
            ++ndec;
            show(step, nx, ms);
        }
        printf("ids:");
        for (int t : toks) printf(" %d", t);
        printf("\n");
        if (ndec) printf("prompt %zu: %d prompt tokens, decode %.2f tok/s (%d tokens)\n", pi, nprompt, 1000.0 * ndec / t_dec, ndec);
        fflush(stdout);
        t_all += t_dec;
        n_all += ndec;
    }
    stop(0);
    unsigned long long hits = 0, misses = 0;
    for (int i = 0; i < g.ndev; ++i) {
        unsigned long long hm[2] = {0, 0};
        cudaSetDevice(i);
        cudaMemcpy(hm, g.dv[i].hm, 16, cudaMemcpyDeviceToHost);
        hits += hm[0];
        misses += hm[1];
    }
    if (getenv("G2_RSTAT_SAVE") && atoi(getenv("G2_RSTAT_SAVE"))) save_counts(g);
    double busy = 0, worst = 0;
    long long nex = 0, njobs = 0;
    glm_cpu_stats(&busy, &nex, &njobs);
    glm_cpu_worst(&worst);
    printf("expert reads from VRAM: %.1f%% (%llu of %llu); adaptive cache %s, %llu promotions\n",
           100.0 * hits / std::max(1ull, hits + misses), hits, hits + misses, g_cache.on ? "on" : "off", g_cache.promoted);
    printf("CPU lane: %lld jobs, %lld experts, busy %.2f s -> %.1f GB/s, %.2f ms a job, slowest %.1f ms\n", njobs, nex, busy,
           busy > 0 ? nex * X_BYTES / busy / 1e9 : 0.0, njobs ? busy * 1e3 / njobs : 0.0, worst * 1e3);
    if (n_pre_all) printf("prefill: %.2f tok/s (%d prompt tokens over %zu prompts, %d per forward)\n",
                          1000.0 * n_pre_all / t_pre_all, n_pre_all, prompts.size(), chunk);
    if (n_all) printf("decode: %.2f tok/s (%d tokens over %zu prompts, %.1f ms/token, graphs %s, %d GPUs, %d CPU threads)\n",
                      1000.0 * n_all / t_all, n_all, prompts.size(), t_all / n_all, graphs ? "on" : "off", g.ndev, threads);
    return 0;
}
