// FAIE mixed-GGUF-quant tensor-core GEMM for the faie2 engine (side-by-side Q4_K_S build). 2026-11-17, Grok Bot.
// Decode (deq8<T>) is the per-format code already gated against gguf-py in faie_quant_gemv.cu (all 11 formats).
// y[t][row] (+)= sum_k W[row][k] * x16[t][k] for t < nt; W raw GGUF rows (row-major blocks), x16 fp16 [>=8*NG][cols].
// One CTA = 16 output rows, 4 warps split the 256-value super-blocks (warp w: w, w+4, ...); see k_qmma (v3) for
// the fragment mapping. m16n8k16 mma per NG 8-token column group. Warp partials are added 0 + p0 + p1 + p2 + p3 in that order. Every
// column's math is independent of nt and NG, so 1 stream, verify blocks and lanes see bit-identical results.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdlib.h>
#include <cooperative_groups.h>

enum { T_Q8_0 = 8, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ2_XS = 17, T_IQ3_XXS = 18,
       T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ2_S = 22, T_IQ4_XS = 23 };

#include "faie_qtables.h"
__constant__ int8_t c_kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__shared__ int8_t g_skv[16];
// v15: IQ2/IQ3 grid + sign tables in shared memory (were global/L1: at nt 16 the L1 thrashed and IQ3_S fell 3.5x)
__shared__ __align__(16) uint8_t s_iq3xxs[1024];
__shared__ __align__(16) uint8_t s_iq3s[2048];
__shared__ __align__(16) uint8_t s_iq2xs[4096];
__shared__ __align__(16) uint8_t s_iq2s[8192];
__shared__ __align__(16) uint8_t s_ksigns[128];
__device__ __forceinline__ void qm_cpy_tab(uint8_t * d, const uint8_t * g, int n) {
    for (int i = threadIdx.x; i < n / 16; i += blockDim.x) ((uint4 *) d)[i] = ((const uint4 *) g)[i];
}
template <int T> __device__ __forceinline__ void qm_tables_init() {   // call before a __syncthreads
    if constexpr (T == 18) { qm_cpy_tab(s_iq3xxs, g_iq3xxs, 1024); qm_cpy_tab(s_ksigns, g_ksigns, 128); }
    if constexpr (T == 21) qm_cpy_tab(s_iq3s, g_iq3s, 2048);
    if constexpr (T == 17) { qm_cpy_tab(s_iq2xs, g_iq2xs, 4096); qm_cpy_tab(s_ksigns, g_ksigns, 128); }
    if constexpr (T == 22) qm_cpy_tab(s_iq2s, g_iq2s, 8192);
}

__device__ __forceinline__ float h2f(const uint8_t * p) { return __half2float(*(const __half *) p); }

// v8: exact int->float without I2F (quarter-rate on sm_120). 0x4B000000 | u is the float 2^23 + u for u < 2^23, so
// subtracting 2^23 (+ a bias) gives exactly (float) u; the decode products/FMAs are unchanged, so values are bit-identical.
__device__ __forceinline__ float qm_b2f(uint32_t word, int t) {   // (float) byte t of word
    return __int_as_float(__byte_perm(word, 0x4B000000u, 0x7440 | t)) - 8388608.0f;
}
__device__ __forceinline__ float qm_u2f(uint32_t u, float bias) { return __int_as_float(0x4B000000u | u) - bias; }
// IQ4 non-linear table biased by +128 (kv + 128, all in 1..241) as 4 words, looked up 4 nibbles at a time with PRMT
__device__ __forceinline__ uint32_t qm_kv4_lut(uint32_t nib) {   // nib: 4 bytes, each a 4-bit index; returns kv+128 bytes
    const uint32_t x = nib | (nib >> 12);                         // index nibbles in order b0, b2, b1, b3 (bits 0..15)
    const uint32_t lo = __byte_perm(0x3F2D1801u, 0x766A5D4Fu, x & 0x7777), hi = __byte_perm(0xA6998D81u, 0xF1D9C5B5u, x & 0x7777);
    const uint32_t r = __byte_perm(lo, hi, 0x3210 | ((x & 0x8888) >> 1));   // bytes: kv[b0], kv[b2], kv[b1], kv[b3]
    return __byte_perm(r, 0, 0x3120);                             // back to b0, b1, b2, b3
}
__device__ __forceinline__ float qm_kvf(uint32_t r, int t) {      // (float) kv of byte t of a qm_kv4_lut result
    return __int_as_float(__byte_perm(r, 0x4B000000u, 0x7440 | t)) - 8388736.0f;
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t * q, float & sc, float & m) {
    if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
    else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Decode values j0..j0+7 (j0 % 8 == 0) of a block. For 32-value formats `b` already points at the right block, j0 < 32.
// sm (compile-time after inlining): 1 = IQ2/IQ3 grid tables from shared memory (kernel instances with NG >= 2), 0 = global/L1
template <int T> __device__ __forceinline__ void deq8(const uint8_t * b, int j0, float * v, int sm = 0);

template <> __device__ __forceinline__ void deq8<T_Q8_0>(const uint8_t * b, int j0, float * v, int sm) {
    const float d = h2f(b); const int8_t * q = (const int8_t *) (b + 2) + j0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = d * q[t];
}
template <> __device__ __forceinline__ void deq8<T_IQ4_NL>(const uint8_t * b, int j0, float * v, int sm) {
    const float d = h2f(b); const uint8_t * qs = b + 2;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = j0 + 4 * h, sft = 4 * (i >> 4); const uint8_t * p = qs + (i & 15);
        const uint32_t w4 = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
        const uint32_t r = qm_kv4_lut((w4 >> sft) & 0x0F0F0F0Fu);
#pragma unroll
        for (int t = 0; t < 4; ++t) v[4 * h + t] = d * qm_kvf(r, t);
    }
}
template <> __device__ __forceinline__ void deq8<T_Q4_K>(const uint8_t * b, int j0, float * v, int sm) {  // d dmin sc[12] qs[128]
    const float d = h2f(b), dmin = h2f(b + 2);
    const int c = j0 >> 6, w = j0 & 63, hi = w >= 32, l0 = w & 31;
    float sc, m; scale_min_k4(2 * c + hi, b + 4, sc, m);
    const uint2 u = *(const uint2 *) (b + 16 + c * 32 + l0);   // 8-byte aligned: blocks are 144 B, l0 % 8 == 0
    const float ds = d * sc, dm = dmin * m;
    const uint32_t lo = (u.x >> (4 * hi)) & 0x0F0F0F0Fu, hi4 = (u.y >> (4 * hi)) & 0x0F0F0F0Fu;
#pragma unroll
    for (int t = 0; t < 4; ++t) { v[t] = ds * (float) ((lo >> (8 * t)) & 0xF) - dm; v[t + 4] = ds * (float) ((hi4 >> (8 * t)) & 0xF) - dm; }
}
template <> __device__ __forceinline__ void deq8<T_Q5_K>(const uint8_t * b, int j0, float * v, int sm) {  // d dmin sc[12] qh[32] qs[128]
    const float d = h2f(b), dmin = h2f(b + 2);
    const int c = j0 >> 6, w = j0 & 63, hi = w >= 32, l0 = w & 31, k = 2 * c + hi;
    float sc, m; scale_min_k4(k, b + 4, sc, m);
    const uint2 h = *(const uint2 *) (b + 16 + l0), u = *(const uint2 *) (b + 48 + c * 32 + l0);   // 176 B blocks
    const float ds = d * sc, dm = dmin * m;
    const uint32_t q0 = (u.x >> (4 * hi)) & 0x0F0F0F0Fu, q1 = (u.y >> (4 * hi)) & 0x0F0F0F0Fu;
    const uint32_t h0 = (h.x >> k) & 0x01010101u, h1 = (h.y >> k) & 0x01010101u;
    const uint32_t a0 = q0 | (h0 << 4), a1 = q1 | (h1 << 4);
#pragma unroll
    for (int t = 0; t < 4; ++t) { v[t] = ds * (float) ((a0 >> (8 * t)) & 0x1F) - dm; v[t + 4] = ds * (float) ((a1 >> (8 * t)) & 0x1F) - dm; }
}
template <> __device__ __forceinline__ void deq8<T_Q6_K>(const uint8_t * b, int j0, float * v, int sm) {  // ql[128] qh[64] sc[16] d
    const float d = h2f(b + 208); const int8_t * sc = (const int8_t *) (b + 192);
    const int h = j0 >> 7, r = j0 & 127, g = r >> 5, l0 = r & 31;
    const float s = d * sc[8 * h + (l0 >> 4) + 2 * g];
    const uint8_t * ql = b + 64 * h + l0 + (g & 1) * 32, * qh = b + 128 + 32 * h + l0;
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = s * qm_u2f(((ql[t] >> (4 * (g >> 1))) & 0xF) | (((qh[t] >> (2 * g)) & 3) << 4), 8388640.0f);
}
template <> __device__ __forceinline__ void deq8<T_Q3_K>(const uint8_t * b, int j0, float * v, int sm) {  // hmask[32] qs[64] sc[12] d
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
template <> __device__ __forceinline__ void deq8<T_IQ4_XS>(const uint8_t * b, int j0, float * v, int sm) {  // d sh(u16) sl[4] qs[128]
    const float d = h2f(b); const uint16_t sh = *(const uint16_t *) (b + 2); const uint8_t * sl = b + 4;
    const int j = j0 >> 5, t0 = j0 & 31;
    const float dl = d * (float) ((int) (((sl[j >> 1] >> (4 * (j & 1))) & 0xF) | (((sh >> (2 * j)) & 3) << 4)) - 32);
    const uint2 u = *(const uint2 *) (b + 8 + j * 16 + (t0 & 15));   // 136 B blocks: 8-byte aligned
    const int sft = 4 * (t0 >> 4);
#pragma unroll
    for (int t = 0; t < 4; ++t) { v[t] = dl * g_skv[(u.x >> (8 * t + sft)) & 0xF]; v[t + 4] = dl * g_skv[(u.y >> (8 * t + sft)) & 0xF]; }
}
template <> __device__ __forceinline__ void deq8<T_IQ3_XXS>(const uint8_t * b, int j0, float * v, int sm) {  // d qs[64] ss(u32)[8]
    const float d = h2f(b); const uint8_t * qs = b + 2; const uint8_t * ap = b + 66 + 4 * (j0 >> 5);  // 98-byte blocks: only 2-byte aligned, read bytewise
    const uint32_t aux = ap[0] | (ap[1] << 8) | (ap[2] << 16) | ((uint32_t) ap[3] << 24);
    const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;
    const int g = (j0 & 31) >> 3; const uint8_t sg = (sm ? s_ksigns : g_ksigns)[(aux >> (7 * g)) & 127];
    const uint32_t w0 = *(const uint32_t *) ((sm ? s_iq3xxs : g_iq3xxs) + 4 * qs[j0 >> 2]), w1 = *(const uint32_t *) ((sm ? s_iq3xxs : g_iq3xxs) + 4 * qs[(j0 >> 2) + 1]);
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) (((t < 4 ? w0 : w1) >> (8 * (t & 3))) & 0xFF) * ((sg >> t) & 1 ? -1.f : 1.f);
}
template <> __device__ __forceinline__ void deq8<T_IQ3_S>(const uint8_t * b, int j0, float * v, int sm) {  // d qs[64] qh[8] signs[32] sc[4]
    const float d = h2f(b); const uint8_t * qs = b + 2, * qh = b + 66, * sgn = b + 74, * sc = b + 106;
    const int j = j0 >> 5; const float db = d * (float) (1 + 2 * ((sc[j >> 1] >> (4 * (j & 1))) & 0xF));
    const int k0 = j0 >> 2, k1 = k0 + 1;
    const uint32_t w0 = *(const uint32_t *) ((sm ? s_iq3s : g_iq3s) + 4 * (qs[k0] | (((qh[k0 >> 3] >> (k0 & 7)) & 1) << 8)));
    const uint32_t w1 = *(const uint32_t *) ((sm ? s_iq3s : g_iq3s) + 4 * (qs[k1] | (((qh[k1 >> 3] >> (k1 & 7)) & 1) << 8)));
    const uint8_t s8 = sgn[j0 >> 3];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) (((t < 4 ? w0 : w1) >> (8 * (t & 3))) & 0xFF) * ((s8 >> t) & 1 ? -1.f : 1.f);
}
template <> __device__ __forceinline__ void deq8<T_IQ2_XS>(const uint8_t * b, int j0, float * v, int sm) {  // d qs(u16)[32] sc[8]
    const float d = h2f(b); const uint16_t q = ((const uint16_t *) (b + 2))[j0 >> 3]; const uint8_t * sc = b + 66;
    const int j = j0 >> 4; const float db = d * (0.5f + (float) ((sc[j >> 1] >> (4 * (j & 1))) & 0xF)) * 0.25f;
    const uint2 e = *(const uint2 *) ((sm ? s_iq2xs : g_iq2xs) + 8 * (q & 511)); const uint8_t sg = (sm ? s_ksigns : g_ksigns)[q >> 9];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) (((t < 4 ? e.x : e.y) >> (8 * (t & 3))) & 0xFF) * ((sg >> t) & 1 ? -1.f : 1.f);
}
template <> __device__ __forceinline__ void deq8<T_IQ2_S>(const uint8_t * b, int j0, float * v, int sm) {  // d qs[32] signs[32] qh[8] sc[8]
    const float d = h2f(b); const uint8_t * qs = b + 2, * sgn = b + 34, * qh = b + 66, * sc = b + 74;
    const int e = j0 >> 3, j = j0 >> 4;
    const float db = d * (0.5f + (float) ((sc[j >> 1] >> (4 * (j & 1))) & 0xF)) * 0.25f;
    const uint2 gw = *(const uint2 *) ((sm ? s_iq2s : g_iq2s) + 8 * (qs[e] | (((qh[e >> 2] >> (2 * (e & 3))) & 3) << 8))); const uint8_t sg = sgn[e];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) (((t < 4 ? gw.x : gw.y) >> (8 * (t & 3))) & 0xFF) * ((sg >> t) & 1 ? -1.f : 1.f);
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


// Per-super-block header preload for the heavy formats (one 16 B / 8 B load per row per super-block instead of
// several byte loads per 8 values). deqw<T>(b, hdr, w, q, v) == deq8<T>(b, w * 32 + 8 * q, v) value for value.
template <int T> struct QHdr { };
template <> struct QHdr<T_Q4_K> { uint4 h; };
template <> struct QHdr<T_Q5_K> { uint4 h; uint2 qh; };
template <> struct QHdr<T_IQ4_XS> { uint2 h; };
__device__ __forceinline__ uint32_t qm_byte(const uint4 & h, int i) {   // i is a compile-time constant after unrolling
    const uint32_t w = i < 4 ? h.x : i < 8 ? h.y : i < 12 ? h.z : h.w;
    return (w >> (8 * (i & 3))) & 0xFF;
}
template <int T> __device__ __forceinline__ uint32_t H0Bits(const QHdr<T> & H) { return 0; }
template <> __device__ __forceinline__ uint32_t H0Bits<T_Q4_K>(const QHdr<T_Q4_K> & H) { return H.h.x ^ H.h.w; }
template <> __device__ __forceinline__ uint32_t H0Bits<T_IQ4_XS>(const QHdr<T_IQ4_XS> & H) { return H.h.x ^ H.h.y; }
template <int T> __device__ __forceinline__ void load_hdr(const uint8_t * b, int q, QHdr<T> & H) { }
template <> __device__ __forceinline__ void load_hdr<T_Q4_K>(const uint8_t * b, int q, QHdr<T_Q4_K> & H) { H.h = *(const uint4 *) b; }
template <> __device__ __forceinline__ void load_hdr<T_Q5_K>(const uint8_t * b, int q, QHdr<T_Q5_K> & H) {
    H.h = *(const uint4 *) b; H.qh = *(const uint2 *) (b + 16 + 8 * q);
}
template <> __device__ __forceinline__ void load_hdr<T_IQ4_XS>(const uint8_t * b, int q, QHdr<T_IQ4_XS> & H) { H.h = *(const uint2 *) b; }

// scale/min of sub-block j (0..7) from the 12 scale bytes at header bytes 4..15 (same as scale_min_k4)
__device__ __forceinline__ void qm_sm_k4(const uint4 & h, int j, float & sc, float & m) {
    if (j < 4) { sc = qm_byte(h, 4 + j) & 63; m = qm_byte(h, 8 + j) & 63; }
    else { sc = (qm_byte(h, 8 + j) & 0xF) | ((qm_byte(h, j) >> 6) << 4); m = (qm_byte(h, 8 + j) >> 4) | ((qm_byte(h, 4 + j) >> 6) << 4); }
}
__device__ __forceinline__ float qm_h2f(uint32_t bits16) { __half_raw r; r.x = (unsigned short) bits16; return __half2float(__half(r)); }

template <int T> __device__ __forceinline__ void deqw(const uint8_t * b, const QHdr<T> & H, int w, int q, float * v, int sm = 0) {
    deq8<T>(b, w * 32 + 8 * q, v, sm);
}
template <> __device__ __forceinline__ void deqw<T_Q4_K>(const uint8_t * b, const QHdr<T_Q4_K> & H, int w, int q, float * v, int sm) {
    const float d = qm_h2f(H.h.x & 0xFFFF), dmin = qm_h2f(H.h.x >> 16);
    float sc, m; qm_sm_k4(H.h, w, sc, m);
    const int hi = w & 1;
    const uint2 u = *(const uint2 *) (b + 16 + (w >> 1) * 32 + 8 * q);
    const float ds = d * sc, dm = dmin * m;
    const uint32_t lo = (u.x >> (4 * hi)) & 0x0F0F0F0Fu, hi4 = (u.y >> (4 * hi)) & 0x0F0F0F0Fu;
#pragma unroll
    for (int t = 0; t < 4; ++t) { v[t] = ds * qm_b2f(lo, t) - dm; v[t + 4] = ds * qm_b2f(hi4, t) - dm; }
}
template <> __device__ __forceinline__ void deqw<T_Q5_K>(const uint8_t * b, const QHdr<T_Q5_K> & H, int w, int q, float * v, int sm) {
    const float d = qm_h2f(H.h.x & 0xFFFF), dmin = qm_h2f(H.h.x >> 16);
    float sc, m; qm_sm_k4(H.h, w, sc, m);
    const int hi = w & 1, k = w;
    const uint2 u = *(const uint2 *) (b + 48 + (w >> 1) * 32 + 8 * q);
    const float ds = d * sc, dm = dmin * m;
    const uint32_t q0 = (u.x >> (4 * hi)) & 0x0F0F0F0Fu, q1 = (u.y >> (4 * hi)) & 0x0F0F0F0Fu;
    const uint32_t a0 = q0 | (((H.qh.x >> k) & 0x01010101u) << 4), a1 = q1 | (((H.qh.y >> k) & 0x01010101u) << 4);
#pragma unroll
    for (int t = 0; t < 4; ++t) { v[t] = ds * qm_b2f(a0, t) - dm; v[t + 4] = ds * qm_b2f(a1, t) - dm; }
}
template <> __device__ __forceinline__ void deqw<T_IQ4_XS>(const uint8_t * b, const QHdr<T_IQ4_XS> & H, int w, int q, float * v, int sm) {
    const float d = qm_h2f(H.h.x & 0xFFFF);
    const uint32_t sh = H.h.x >> 16, slb = (H.h.y >> (8 * (w >> 1))) & 0xFF;
    const float dl = d * (float) ((int) (((slb >> (4 * (w & 1))) & 0xF) | (((sh >> (2 * w)) & 3) << 4)) - 32);
    const int t0 = 8 * q;
    const uint2 u = *(const uint2 *) (b + 8 + w * 16 + (t0 & 15));
    const int sft = 4 * (t0 >> 4);
#pragma unroll
    const uint32_t r0 = qm_kv4_lut((u.x >> sft) & 0x0F0F0F0Fu), r1 = qm_kv4_lut((u.y >> sft) & 0x0F0F0F0Fu);
#pragma unroll
    for (int t = 0; t < 4; ++t) { v[t] = dl * qm_kvf(r0, t); v[t + 4] = dl * qm_kvf(r1, t); }
}

__device__ __forceinline__ void qm_mma(float d[4], const uint32_t a[4], const uint32_t b[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

#ifndef QM_NS_DEF
#define QM_NS_DEF 2
#endif
#ifndef QM_NW_DEF
#define QM_NW_DEF 4
#endif
constexpr int QM_NW = QM_NW_DEF;    // warps per CTA (split the super-blocks: warp w takes w, w+NW, ...)
#ifndef QM_NW_BIG
#define QM_NW_BIG 4
#endif
// v14: warps per CTA per format (Q4_K/Q5_K/IQ4_XS may use QM_NW_BIG); fixed per format, so values never depend on nt
template <int T> struct QNW { enum { v = (T == 12 || T == 13 || T == 23) ? QM_NW_BIG : QM_NW }; };

// v3: no shared staging. K is permuted inside each 32-value window (applied to A and B alike, so the dot product
// is unchanged): lane (g, q) decodes values 8q..8q+7 of rows g and g+8 with deq8; mma #1 takes 8q..8q+3, mma #2
// 8q+4..8q+7, and the matching B halves are one 16-byte load of x16[token][8q..8q+7].
// cp.async staging (v6): formats whose 256-value chunk per row is 8/16-byte aligned stage each warp's 16 rows x S
// bytes into shared memory with coalesced cp.async (double-buffered, next super-block in flight while the current
// one decodes); the others read global memory directly as in v3. Decode math is identical either way.
template <int T> struct QStage { enum { on = T == T_Q4_K || T == T_Q5_K || T == T_IQ4_XS || T == T_Q8_0 || T == T_IQ4_NL }; };
constexpr int QM_STG_MAX = 272;   // max S among staged formats (Q8_0: 8 x 34)

__device__ __forceinline__ void qm_cp16(void * dst, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void qm_cp8(void * dst, const void * src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void qm_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void qm_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

// MT row tiles per CTA (v7): each warp reuses one B fragment load for MT 16-row A tiles (halves activation traffic per
// weight byte at MT 2). A row's accumulation order (its warp's super-blocks in order, then warps 0..NW-1) does not
// depend on MT, NG or nt, so all launch shapes give bit-identical values.
template <int T, int NG, int MT>
__global__ void __launch_bounds__(QNW<T>::v * 32) k_qmma(const uint8_t * __restrict__ W, int rows, int cols,
                                                     const __half * __restrict__ x16, float * __restrict__ y,
                                                     int nt, int accumulate, int tm, int ks) {
    constexpr int QK = Fmt<T>::QK, BB = Fmt<T>::BB, NW = QNW<T>::v;
    constexpr int S = QK == 256 ? BB : 8 * BB;           // bytes per row per 256 values
    constexpr bool STG = QStage<T>::on;
    constexpr int U = S % 16 == 0 ? 16 : 8;              // cp.async unit
    constexpr int RT = 16 * MT;                          // rows per CTA
    // v10: NS-stage cp.async ring per warp (NS - 1 super-blocks in flight), capped to the 48 KB static smem limit
    constexpr int NSW = 49152 / (NW * RT * S) < QM_NS_DEF ? 49152 / (NW * RT * S) : QM_NS_DEF;
    constexpr int NS = NSW < 2 ? 2 : NSW;
    constexpr int SB = STG ? NS * RT * S : 16;           // per-warp staging bytes (NS buffers)
    constexpr int PB = NW * MT * NG * 32 * 4 * 4, GB = NW * SB;
    __shared__ __align__(16) uint8_t sm[PB > GB ? PB : GB];   // staging, then (after the loop) the warp partials
    uint8_t * stg = sm;
    float * part = (float *) sm;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    if (threadIdx.x < 16) g_skv[threadIdx.x] = c_kv4[threadIdx.x];
    if constexpr (NG >= 2) qm_tables_init<T>();   // v15: shared grid tables only where L1 thrashed (nt > 8)
    __syncthreads();
    const size_t row_bytes = (size_t) (cols / QK) * BB;
    uint8_t * my = stg + warp * SB;
    const int ntiles = rows / RT;
    // v9: a CTA may own several row tiles (tile, tile + gridDim.x, ...) so the grid fits in one resident wave;
    // each tile is processed exactly as before, so every value is bit-identical to v8.
    // v12 split-K: ks CTAs (one thread-block cluster) share a row tile; CTA kp takes super-blocks [sb0, sb1). ks is
    // chosen from the shape only, so values stay independent of nt. ks 1 is exactly v11.
    const int kp = blockIdx.x % ks;
    for (int tile = blockIdx.x / ks; tile < ntiles; tile += gridDim.x / ks) {
    const uint8_t * Wt = W + (size_t) tile * RT * row_bytes;
    float acc[MT][NG][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int j = 0; j < NG; ++j) acc[m][j][0] = acc[m][j][1] = acc[m][j][2] = acc[m][j][3] = 0.0f;
    const int nsb = cols >> 8, sb0 = kp * nsb / ks, sb1 = (kp + 1) * nsb / ks;
    auto issue = [&](int sb, int buf) {
        uint8_t * d = my + buf * RT * S;
#pragma unroll 2
        for (int u = lane; u < RT * (S / U); u += 32) {
            const int r = u / (S / U), o = (u % (S / U)) * U;
#ifdef QM_EXP_TILEMAJOR   // timing experiment only (wrong values): read the same bytes as if tile-major (contiguous RT x S)
            const uint8_t * src = Wt + (size_t) sb * RT * S + (size_t) r * S + o;
#else
            // v11: tm = tile-major weights (qm_repack_tm): this warp's RT x S chunk is contiguous (coalesced); same bytes
            // v16: tile-major is laid out per 16-row tile, so at MT 2 row r lives in sub-tile r >> 4 (MT 1: same address as v11)
            const uint8_t * src = tm ? Wt + (size_t) (r >> 4) * 16 * row_bytes + (size_t) sb * 16 * S + (size_t) (r & 15) * S + o
                                     : Wt + (size_t) r * row_bytes + (size_t) sb * S + o;
#endif
            if (U == 16) qm_cp16(d + r * S + o, src); else qm_cp8(d + r * S + o, src);
        }
    };
    if (STG) {
#pragma unroll
        for (int p = 0; p < NS - 1; ++p) { if (sb0 + warp + p * NW < sb1) issue(sb0 + warp + p * NW, p); qm_commit(); }
    }
    int it = 0;
    for (int sb = sb0 + warp; sb < sb1; sb += NW, ++it) {
        const uint8_t * bt;                              // row 0 of this super-block (stride rs between rows)
        size_t rs;
        if (STG) {
            if (sb + (NS - 1) * NW < sb1) issue(sb + (NS - 1) * NW, (it + NS - 1) % NS);
            qm_commit();                                 // (possibly empty) group, so the wait count is uniform
            qm_wait<NS - 1>();
            __syncwarp();
            bt = my + (it % NS) * RT * S; rs = S;
        } else {
            if (sb + NW < sb1) {                      // L2 prefetch of the next super-block of this warp's rows
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const uint8_t * np = Wt + (size_t) (m * 16 + (lane >> 1)) * row_bytes + (size_t) (sb + NW) * S;
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(np + (lane & 1) * 128));
                    if (lane & 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(np + S - 1));
                }
            }
            bt = Wt + (size_t) sb * S; rs = row_bytes;
        }
#ifdef QM_EXP_XFIX   // timing experiment only (wrong values): every super-block reads the activations of super-block 0
        const __half * xb = x16 + 8 * q;
#else
        const __half * xb = x16 + (size_t) sb * 256 + 8 * q;
#endif
        QHdr<T> H[MT][2];
#pragma unroll
        for (int m = 0; m < MT; ++m) { load_hdr<T>(bt + (m * 16 + g) * rs, q, H[m][0]); load_hdr<T>(bt + (m * 16 + g + 8) * rs, q, H[m][1]); }
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t aA[MT][4], aB[MT][4];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const uint8_t * b0 = bt + (m * 16 + g) * rs, * b1 = bt + (m * 16 + g + 8) * rs;
                float v0[8], v1[8];
#ifdef QM_EXP_NODEC   // timing experiment only (wrong values): keep the staged byte reads, drop the decode math
                { const int o = ((w * 32 + 8 * q) % (S - 8)) & ~7; const uint2 r0 = *(const uint2 *) (b0 + o), r1 = *(const uint2 *) (b1 + o);
#pragma unroll
                  for (int k = 0; k < 4; ++k) { v0[k] = __uint_as_float(r0.x + k); v0[k + 4] = __uint_as_float(r0.y + k); v1[k] = __uint_as_float(r1.x + k); v1[k + 4] = __uint_as_float(r1.y + k); } }
#else
                if (QK == 256) { deqw<T>(b0, H[m][0], w, q, v0, NG >= 2); deqw<T>(b1, H[m][1], w, q, v1, NG >= 2); }
                else { deq8<T>(b0 + w * BB, 8 * q, v0, NG >= 2); deq8<T>(b1 + w * BB, 8 * q, v1, NG >= 2); }
#endif
                __half2 h0[4], h1[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) { h0[k] = __floats2half2_rn(v0[2 * k], v0[2 * k + 1]); h1[k] = __floats2half2_rn(v1[2 * k], v1[2 * k + 1]); }
                const uint32_t * u0 = (const uint32_t *) h0, * u1 = (const uint32_t *) h1;
                aA[m][0] = u0[0]; aA[m][1] = u1[0]; aA[m][2] = u0[1]; aA[m][3] = u1[1];
                aB[m][0] = u0[2]; aB[m][1] = u1[2]; aB[m][2] = u0[3]; aB[m][3] = u1[3];
            }
#pragma unroll
            for (int j = 0; j < NG; ++j) {
                const uint4 xv = __ldg((const uint4 *) (xb + (size_t) (j * 8 + g) * cols + w * 32));
                const uint32_t bA[2] = {xv.x, xv.y}, bB[2] = {xv.z, xv.w};
#pragma unroll
#ifdef QM_EXP_NOMMA   // timing experiment only (wrong values): same fragments, FADD instead of the tensor-core op
                for (int m = 0; m < MT; ++m)
#pragma unroll
                    for (int i = 0; i < 4; ++i) acc[m][j][i] += __uint_as_float((aA[m][i] ^ aB[m][i]) & 0x3FFFFFFFu) + __uint_as_float((bA[i & 1] ^ bB[i >> 1]) & 0x3FFFFFFFu);
#else
                for (int m = 0; m < MT; ++m) { qm_mma(acc[m][j], aA[m], bA); qm_mma(acc[m][j], aB[m], bB); }
#endif
            }
        }
        if (STG) __syncwarp();                           // buffer (it % NS) is refilled at the next iteration
    }
    __syncthreads();                                     // every warp done with staging before partials overwrite it
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int j = 0; j < NG; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) part[(((warp * MT + m) * NG + j) * 32 + lane) * 4 + i] = acc[m][j][i];
    __syncthreads();
    constexpr int NV = MT * NG * 128, NI = (NV + NW * 32 - 1) / (NW * 32);
    float sv[NI];
#pragma unroll
    for (int ii = 0; ii < NI; ++ii) {
        const int idx = threadIdx.x + ii * NW * 32;
        float s = 0.0f;
        if (idx < NV) {
            const int m = idx / (NG * 128), j = (idx >> 7) % NG, ln = (idx >> 2) & 31, i = idx & 3;
#pragma unroll
            for (int w = 0; w < NW; ++w) s += part[(((w * MT + m) * NG + j) * 32 + ln) * 4 + i];
        }
        sv[ii] = s;
    }
    if (ks > 1) {                                        // cluster reduce in rank order: CTA0 + CTA1 + ... (deterministic)
        namespace cg = cooperative_groups;
        cg::cluster_group cl = cg::this_cluster();
        __syncthreads();                                 // everyone done reading the warp partials
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) { const int idx = threadIdx.x + ii * NW * 32; if (idx < NV) part[idx] = sv[ii]; }
        cl.sync();
        if (kp == 0) {
            for (int r = 1; r < ks; ++r) {
                const float * rp = cl.map_shared_rank(part, r);
#pragma unroll
                for (int ii = 0; ii < NI; ++ii) { const int idx = threadIdx.x + ii * NW * 32; if (idx < NV) sv[ii] += rp[idx]; }
            }
        }
        cl.sync();                                       // peers keep their shared memory until rank 0 has read it
    }
    if (kp == 0) {
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) {
            const int idx = threadIdx.x + ii * NW * 32;
            if (idx >= NV) continue;
            const int m = idx / (NG * 128), j = (idx >> 7) % NG, ln = (idx >> 2) & 31, i = idx & 3;
            const int row = tile * RT + m * 16 + (ln >> 2) + (i >> 1) * 8, t = j * 8 + 2 * (ln & 3) + (i & 1);
            if (t < nt) {
                float * dst = y + (size_t) t * rows + row;
                *dst = accumulate ? *dst + sv[ii] : sv[ii];
            }
        }
    }
    __syncthreads();                                     // partials read before the next tile restages
    }
}

// x[t][0..n) = dequantized row ids[t] of a raw GGUF matrix (token embedding).  grid nt, 256 threads
template <int T>
__global__ void k_embed_q(const int * __restrict__ ids, const uint8_t * __restrict__ tok, float * __restrict__ x, int n) {
    constexpr int QK = Fmt<T>::QK, BB = Fmt<T>::BB;
    if (threadIdx.x < 16) g_skv[threadIdx.x] = c_kv4[threadIdx.x];
    __syncthreads();
    const uint8_t * row = tok + (size_t) ids[blockIdx.x] * (n / QK) * BB;
    for (int e8 = threadIdx.x; e8 < n / 8; e8 += blockDim.x) {
        const int base = e8 * 8;
        float v[8];
        deq8<T>(row + (size_t) (base / QK) * BB, base % QK, v);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[(size_t) blockIdx.x * n + base + k] = v[k];
    }
}

static inline int qm_block_info(int type, int & qk, int & bb) {
    switch (type) {
#define QM_F(T) case T: qk = Fmt<T>::QK; bb = Fmt<T>::BB; return 0;
        QM_F(T_Q8_0) QM_F(T_IQ4_NL) QM_F(T_Q4_K) QM_F(T_Q5_K) QM_F(T_Q6_K) QM_F(T_Q3_K) QM_F(T_IQ4_XS)
        QM_F(T_IQ3_XXS) QM_F(T_IQ3_S) QM_F(T_IQ2_XS) QM_F(T_IQ2_S)
#undef QM_F
        default: return -1;
    }
}

// v9 grid: at most one resident wave. tiles per CTA R = ceil(ntiles / slots), grid = ceil(ntiles / R) (each CTA R or
// R-1 tiles). Depends on the shape and the device only, never on nt-dependent values beyond the kernel's own occupancy.
// Opt-in with QM_WAVE=1 (measured no gain on sm_120, 2026-11-18).
#include <stdio.h>
static inline int qm_occ(const void * fn, bool staged, int threads) {   // resident CTAs per SM x SMs (cached per kernel instance by the caller)
    int occ = 0, dev = 0, nsm = 0;
    // v10: prefer the max shared-memory carveout (staging is smem-bound); QM_CARVE=0 leaves the driver default (A/B)
    static const int carve = [] { const char * e = getenv("QM_CARVE"); return e ? atoi(e) : 1; }();
    // v13: only cp.async-staged formats; the direct-read formats (Q6_K, Q3_K, IQ2/IQ3) need the L1 (v11 carveout-for-all cost them 1.4-3.5x)
    if (carve == 2 || (carve == 1 && staged)) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, threads, 0) != cudaSuccess || occ < 1) occ = 1;
    cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    if (getenv("QM_DEBUG")) { cudaFuncAttributes a; cudaFuncGetAttributes(&a, fn); fprintf(stderr, "qm_occ fn=%p regs=%d smem=%zu occ/SM=%d SMs=%d carve=%d\n", fn, a.numRegs, a.sharedSizeBytes, occ, nsm, carve); }
    return occ * (nsm > 0 ? nsm : 1);
}
static inline int qm_grid(int ntiles, int slots) {
    static const int wave_off = [] { const char * e = getenv("QM_WAVE"); return e && atoi(e) == 1 ? 0 : 1; }();   // v9 A/B: no gain, so off unless QM_WAVE=1
    if (wave_off) return ntiles;
    const int R = (ntiles + slots - 1) / slots;
    return (ntiles + R - 1) / R;
}
// v12 split-K factor from the shape and SM count only (never nt): double ks while 4 x grid is under QM_KSF (default 1) x SMs,
// i.e. only tiny tensors (48-row Q8_0: ks 8). Each CTA and each CTA keeps >= 2 super-blocks; max 8 (portable cluster size). QM_KS=1/2/4/8 forces (A/B, tests).
static inline int qm_nsm() { static const int n = [] { int d = 0, v = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d); return v > 0 ? v : 1; }(); return n; }
static inline int qm_ks(int ntiles, int nsb) {
    static const int force = [] { const char * e = getenv("QM_KS"); return e ? atoi(e) : 0; }();
    static const int f = [] { const char * e = getenv("QM_KSF"); return e ? atoi(e) : 1; }();
    int ks = 1;
    if (force == 1 || force == 2 || force == 4 || force == 8) ks = force;
    else while (ks < 8 && 4 * ntiles * ks < f * qm_nsm() && nsb >= 4 * ks) ks *= 2;   // v13: tiny tensors only (A/B: ks 2 on 320-640 tiles cost 5-20%)
    while (ks > 1 && ks > nsb) ks >>= 1;
    return ks;
}
template <typename K> static void qm_launch_ks(K kern, int threads, int ntiles, int ks, cudaStream_t s, const uint8_t * W, int rows, int cols,
                                               const __half * x16, float * y, int nt, int acc, int tm) {
    cudaLaunchConfig_t cfg = {}; cudaLaunchAttribute at[1];
    cfg.gridDim = dim3(ntiles * ks); cfg.blockDim = dim3(threads); cfg.dynamicSmemBytes = 0; cfg.stream = s;
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = ks; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kern, W, rows, cols, x16, y, nt, acc, tm, ks);
}
template <int T, int MT> static void qm_launch_mt(const uint8_t * W, int rows, int cols, const __half * x16, float * y,
                                                  int nt, int acc, cudaStream_t s, int tm) {
    const int ntiles = rows / (16 * MT), ks = qm_ks(rows / 16, cols >> 8);   // from 16-row tiles: MT 1 and 2 split K alike
    switch ((nt + 7) / 8) {
#define QM_G(N) case N: { static const int slots = qm_occ((const void *) k_qmma<T, N, MT>, QStage<T>::on, QNW<T>::v * 32); \
        if (ks == 1) k_qmma<T, N, MT><<<qm_grid(ntiles, slots), QNW<T>::v * 32, 0, s>>>(W, rows, cols, x16, y, nt, acc, tm, 1); \
        else qm_launch_ks(k_qmma<T, N, MT>, QNW<T>::v * 32, ntiles, ks, s, W, rows, cols, x16, y, nt, acc, tm); } break;
        QM_G(1) QM_G(2) QM_G(3) QM_G(4) QM_G(5) QM_G(6) QM_G(7) QM_G(8)
#undef QM_G
    }
}
// MT 2 for tall matrices (enough CTAs) when the doubled staging fits; chosen from the shape only, never from nt
template <int T> static int qm_mt(int rows, int cols) {
    constexpr int S = Fmt<T>::QK == 256 ? Fmt<T>::BB : 8 * Fmt<T>::BB;
    if (const char * e = getenv("QM_MT")) return atoi(e) == 2 && rows % 32 == 0 ? 2 : 1;   // A/B override (tests)
    return 1;   // v7 A/B: MT 2 measured slower (15.78 vs 14.65 ms/forward), so 1 by default
}
static inline int qm_mt_lanes() {
    static const int v = [] { const char * e = getenv("FAIE2_QM_MT_LANES"); return e ? atoi(e) : 2; }();
    return v;
}
template <int T> static void qm_launch_t(const uint8_t * W, int rows, int cols, const __half * x16, float * y, int nt,
                                         int acc, cudaStream_t s, int tm) {
    constexpr int S = Fmt<T>::QK == 256 ? Fmt<T>::BB : 8 * Fmt<T>::BB;
    if (!QStage<T>::on) tm = 0;                          // unstaged formats are never repacked
    if constexpr (!QStage<T>::on || 4 * QNW<T>::v * 16 * S <= 49152) {
        if (!tm && qm_mt<T>(rows, cols) == 2) { qm_launch_mt<T, 2>(W, rows, cols, x16, y, nt, acc, s, 0); return; }
        // v16 (lanes): more than 8 token rows -> 32-row CTAs, so each activation fragment feeds two weight tiles (half the
        // L2 activation traffic, which is what bounds nt 64 at ~320 GB/s). Values are bit-identical (see k_qmma). nt <= 8 is
        // untouched, so single-reply speed cannot change. FAIE2_QM_MT_LANES=1 turns it off for A/B.
        if (nt > 8 && rows % 32 == 0 && qm_mt_lanes() == 2) { qm_launch_mt<T, 2>(W, rows, cols, x16, y, nt, acc, s, tm); return; }
    }
    qm_launch_mt<T, 1>(W, rows, cols, x16, y, nt, acc, s, tm);   // tile-major layout is built for 16-row tiles (MT 1)
}

// nt > 64 runs as 64-token launches (same per-column math, so the split does not change any value)
// tm = 1: W was repacked by qm_repack_tm (only when it returned 1 for this tensor)
static inline int qm_gemm(int type, const uint8_t * W, int rows, int cols, const __half * x16, float * y, int nt,
                          int acc, cudaStream_t s, int tm = 0) {
    if (rows % 16 || cols % 256 || nt < 1) return -1;
    for (int t0 = 0; t0 < nt; t0 += 64) {
        const int n = nt - t0 < 64 ? nt - t0 : 64;
        const __half * xp = x16 + (size_t) t0 * cols;
        float * yp = y + (size_t) t0 * rows;
        switch (type) {
#define QM_L(T) case T: qm_launch_t<T>(W, rows, cols, xp, yp, n, acc, s, tm); break;
            QM_L(T_Q8_0) QM_L(T_IQ4_NL) QM_L(T_Q4_K) QM_L(T_Q5_K) QM_L(T_Q6_K) QM_L(T_Q3_K) QM_L(T_IQ4_XS)
            QM_L(T_IQ3_XXS) QM_L(T_IQ3_S) QM_L(T_IQ2_XS) QM_L(T_IQ2_S)
#undef QM_L
            default: return -1;
        }
    }
    return 0;
}

// v11 tile-major repack (load time, same byte count): dst[tile][sb][r][S] = src[tile * 16 + r][sb * S .. + S), S = bytes
// per row per 256 values. Only the cp.async-staged formats; returns 1 if repacked, 0 if the format keeps the raw layout
// (dst untouched, call qm_gemm with tm 0), < 0 on bad shape. dst must not alias src.
__global__ void k_repack_tm(const uint2 * __restrict__ src, uint2 * __restrict__ dst, int rows, int nsb, int S8) {
    const size_t n = (size_t) rows * nsb * S8;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const size_t per_sb = (size_t) 16 * S8, per_tile = per_sb * nsb;
        const size_t tile = i / per_tile, rem = i % per_tile, sb = rem / per_sb, rem2 = rem % per_sb, r = rem2 / S8, o = rem2 % S8;
        dst[i] = src[((tile * 16 + r) * nsb + sb) * S8 + o];
    }
}
static inline int qm_repack_tm(int type, const uint8_t * src, uint8_t * dst, int rows, int cols, cudaStream_t s) {
    if (rows % 16 || cols % 256) return -1;
    int S = 0;
    switch (type) {
#define QM_R(T) case T: if (!QStage<T>::on) return 0; S = Fmt<T>::QK == 256 ? Fmt<T>::BB : 8 * Fmt<T>::BB; break;
        QM_R(T_Q8_0) QM_R(T_IQ4_NL) QM_R(T_Q4_K) QM_R(T_Q5_K) QM_R(T_Q6_K) QM_R(T_Q3_K) QM_R(T_IQ4_XS)
        QM_R(T_IQ3_XXS) QM_R(T_IQ3_S) QM_R(T_IQ2_XS) QM_R(T_IQ2_S)
#undef QM_R
        default: return -1;
    }
    if (S % 8) return 0;
    k_repack_tm<<<1024, 256, 0, s>>>((const uint2 *) src, (uint2 *) dst, rows, cols / 256, S / 8);
    return cudaGetLastError() == cudaSuccess ? 1 : -2;
}

static inline int qm_embed(int type, const int * ids, const uint8_t * tok, float * x, int n, int nt, cudaStream_t s) {
    switch (type) {
#define QM_E(T) case T: k_embed_q<T><<<nt, 256, 0, s>>>(ids, tok, x, n); return 0;
        QM_E(T_Q8_0) QM_E(T_IQ4_NL) QM_E(T_Q4_K) QM_E(T_Q5_K) QM_E(T_Q6_K) QM_E(T_Q3_K) QM_E(T_IQ4_XS)
        QM_E(T_IQ3_XXS) QM_E(T_IQ3_S) QM_E(T_IQ2_XS) QM_E(T_IQ2_S)
#undef QM_E
        default: return -1;
    }
}
