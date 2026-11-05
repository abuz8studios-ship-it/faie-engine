// faie_core.cuh: the generic core of FAIE2-FN (engine/faie2fn.cu, 2026-10-30), copied byte for byte by line range
// for FAIE-GLM: GGUF dequantization (ggml-quants.c arithmetic), the tiled GEMV and its launch plan, split-K, PDL
// launches, system-scope flags and the routed-expert kernels. The includer defines D, FFE, NEU, GW and MAXT first
// and includes fn_tables.cuh. Additions for GLM (Q3_K) are marked "FAIE-GLM".
#pragma once

// ---- faie2fn.cu lines 90-121 ----
enum : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q8_0 = 8, T_Q3_K = 11 /* FAIE-GLM */, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_IQ2_XXS = 16, T_IQ2_XS = 17,
    T_IQ3_XXS = 18, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ2_S = 22, T_IQ4_XS = 23, T_BF16 = 30, T_Q2_0 = 42,
};

// values per block and bytes per block of each storage type; false for types this engine does not read
static bool type_info(uint32_t t, int & qk, int & bytes) {
    switch (t) {
        case T_F32:     qk = 1;   bytes = 4;   return true;
        case T_F16:     qk = 1;   bytes = 2;   return true;
        case T_BF16:    qk = 1;   bytes = 2;   return true;
        case T_Q8_0:    qk = 32;  bytes = 34;  return true;
        case T_Q3_K:    qk = 256; bytes = 110; return true;  // FAIE-GLM
        case T_Q4_K:    qk = 256; bytes = 144; return true;
        case T_Q5_K:    qk = 256; bytes = 176; return true;
        case T_Q6_K:    qk = 256; bytes = 210; return true;
        case T_IQ2_XXS: qk = 256; bytes = 66;  return true;
        case T_IQ2_XS:  qk = 256; bytes = 74;  return true;
        case T_IQ2_S:   qk = 256; bytes = 82;  return true;
        case T_IQ3_XXS: qk = 256; bytes = 98;  return true;
        case T_IQ3_S:   qk = 256; bytes = 110; return true;
        case T_IQ4_NL:  qk = 32;  bytes = 18;  return true;
        case T_IQ4_XS:  qk = 256; bytes = 136; return true;
        case T_Q2_0:    qk = 64;  bytes = 18;  return true;
        default: return false;
    }
}

static uint64_t row_bytes(uint32_t t, uint64_t cols) {
    int qk, b;
    if (!type_info(t, qk, b)) return 0;
    return cols / qk * b;
}

// ---- faie2fn.cu lines 126-130 ----
static std::string g_err;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    g_err = std::string(#x) + " -> " + cudaGetErrorString(e_); return -1; } } while (0)
#define FAIL(msg) do { g_err = (msg); return -1; } while (0)

// ---- faie2fn.cu lines 277-341 ----
// ---------------------------------------------------------------------------------------------
// device helpers

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// result is returned to every thread of the block
template <int NW> __device__ __forceinline__ float block_sum(float v, float * red) {
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float r = l < NW ? red[l] : 0.0f;
    return warp_sum(r);
}

template <int NW> __device__ __forceinline__ float block_max(float v, float * red) {
    v = warp_max(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    float r = l < NW ? red[l] : -INFINITY;
    return warp_max(r);
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// Sums of products written out as the FMAs nvcc formed for them in the first kernels (read off their SASS): a fused
// kernel that reorganizes the code must not let the compiler contract them differently, or its bits change.
// a0 b0 + a1 b1 + a2 b2 + a3 b3: the second product rounded, then the first, third and fourth fused in
__device__ __forceinline__ float dot4c(float a0, float b0, float a1, float b1, float a2, float b2, float a3, float b3) {
    return __fmaf_rn(a3, b3, __fmaf_rn(a2, b2, __fmaf_rn(a0, b0, __fmul_rn(a1, b1))));
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// Programmatic dependent launch. Every forward kernel is launched with programmatic stream serialization: it may start
// while the previous kernel finishes (its blocks are already resident when that one ends), GEMVs stage their first
// weight units (weights never change), then pdl_wait() for the previous kernel to complete before touching
// activations. Every kernel calls pdl_trigger() only after its wait (for the kernels a GEMV follows, once their own
// loads have arrived, else they queue behind the GEMV's weight prefetch). So a kernel that starts early runs beside
// at most its direct predecessor, and every kernel two or more back has completed. The one exception is a GEMV
// launched early (see gemv()): it reads only data complete before its predecessor started, triggers at once and
// waits before it exits, so its completion still implies its predecessor's.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
// nvcc treats loads through const __restrict__ pointers (and __ldg) as reads of memory that never changes and may move
// them above the wait's memory clobber (it did: k_tmoe_gu read sel before its wait). A pointer to data an earlier
// kernel of this forward writes goes through after_wait() once the wait has returned: its value then comes from an asm
// statement ordered after the wait, so no load through it can issue earlier. flashnext/pdl_audit_fn.py lists the
// loads each kernel issues before its wait.
template <typename P> __device__ __forceinline__ P after_wait(P p) {
    asm volatile("" : "+l"(p));
    return p;
}

// ---- faie2fn.cu lines 348-348 ----
#define HOP_TIMEOUT_NS 1000000000ull

// ---- faie2fn.cu lines 377-398 ----
__device__ __forceinline__ unsigned ld_acquire_sys(const unsigned * p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_sys(unsigned * p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ unsigned long long global_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t));
    return t;
}
// spin until *flag has reached want (sequence numbers wrap); false on timeout
__device__ bool wait_seq(const unsigned * flag, unsigned want) {
    const unsigned long long t0 = global_ns();
    while ((int) (ld_acquire_sys(flag) - want) < 0) {
        __nanosleep(32);
        if (global_ns() - t0 > HOP_TIMEOUT_NS) return false;
    }
    return true;
}

// ---- faie2fn.cu lines 400-757 ----
// Every GGUF block of these formats is an even number of bytes and rows start at even offsets (device rows, tiled
// units, the n-gram table), so 16-bit loads are always aligned.
// Every GGUF block of these formats is an even number of bytes and rows start at even offsets (device rows, tiled
// units, the n-gram table), so 16-bit loads are always aligned.
__device__ __forceinline__ uint32_t ld16(const uint8_t * p) { return *(const uint16_t *) p; }
__device__ __forceinline__ uint32_t ld32(const uint8_t * p) { return ld16(p) | (ld16(p + 2) << 16); }
// 4-byte aligned word (Q4_K/Q5_K blocks are 16-byte multiples, IQ4_XS 8-byte, and their quant bytes sit at aligned
// offsets inside the block)
__device__ __forceinline__ uint32_t ld32a(const uint8_t * p) { return *(const uint32_t *) p; }
__device__ __forceinline__ float ldh(const uint8_t * p) { return __half2float(__ushort_as_half((unsigned short) ld16(p))); }
__device__ __forceinline__ float bf16f(uint32_t u) { return __uint_as_float(u << 16); }

// ---------------------------------------------------------------------------------------------
// dequantization (ggml-quants.c arithmetic)
//
// dqv<T>(row, g, f) decodes the g-th group of 32 values of a row and hands them to f(j, v[j], v[j+1], v[j+2], v[j+3])
// in eight runs of four (j a multiple of 4, in an order of the format's choosing), so a GEMV consumes values as they
// appear instead of holding 32; dq32<T>(row, g, v) is the same decode written to an array.
//
// Small integers become floats without I2F (a quarter-rate conversion): with the integer u (< 2^23) in the low
// mantissa bits of 2^23, the float is 2^23 + u exactly, and subtracting 2^23 (+ the format's offset) is exact.

__device__ __forceinline__ float u2f(uint32_t u) { return __int_as_float(0x4B000000u | u) - 8388608.0f; }
// 0x4B000000 from constant memory: as a literal the compiler makes it PRMT's immediate and moves every byte selector
// into a register first; from the constant bank the selector is the immediate
__constant__ uint32_t c_mag = 0x4B000000u;
// bits 0x4B000000 | byte k of w
__device__ __forceinline__ uint32_t byte_m(uint32_t w, int k) { return __byte_perm(w, c_mag, 0x7440 + k); }
// byte k of w as float, minus `off` (off = 0, or 128 for a biased int8)
__device__ __forceinline__ float byte_f(uint32_t w, int k, float off) { return __int_as_float(byte_m(w, k)) - (8388608.0f + off); }
// ksigns_iq2xs[i]: the 7 sign bits plus their parity in bit 7 (checked equal to the table for all 128 entries)
__device__ __forceinline__ uint32_t ksign(uint32_t i) { return i | ((__popc(i) & 1u) << 7); }

// The IQ codebooks (1-8 KB) as 32-bit words. GEMV kernels copy them to shared memory: scattered lookups into a small
// table served from shared memory cost a few bank conflicts, from L1 about one cycle per cache line touched.
template <uint32_t TY> struct GRID { static constexpr int words = 0; };
template <> struct GRID<T_IQ2_XXS> { static constexpr int words = 512;  __device__ static const uint32_t * tab() { return (const uint32_t *) iq2xxs_grid; } };
template <> struct GRID<T_IQ2_XS>  { static constexpr int words = 1024; __device__ static const uint32_t * tab() { return (const uint32_t *) iq2xs_grid; } };
template <> struct GRID<T_IQ2_S>   { static constexpr int words = 2048; __device__ static const uint32_t * tab() { return (const uint32_t *) iq2s_grid; } };
template <> struct GRID<T_IQ3_XXS> { static constexpr int words = 256;  __device__ static const uint32_t * tab() { return iq3xxs_grid; } };
template <> struct GRID<T_IQ3_S>   { static constexpr int words = 512;  __device__ static const uint32_t * tab() { return iq3s_grid; } };
static int grid_words(uint32_t t) {
    switch (t) {
        case T_IQ2_XXS: return 512;
        case T_IQ2_XS:  return 1024;
        case T_IQ2_S:   return 2048;
        case T_IQ3_XXS: return 256;
        case T_IQ3_S:   return 512;
        default: return 0;
    }
}
// copy TY's codebook (if any) into shared memory; returns the table the decoder should use
template <uint32_t TY> __device__ __forceinline__ const uint32_t * stage_grid(uint32_t * smem_tab) {
    if constexpr (GRID<TY>::words > 0) {
        for (int i = threadIdx.x; i < GRID<TY>::words; i += blockDim.x) smem_tab[i] = GRID<TY>::tab()[i];
        __syncthreads();
        return smem_tab;
    } else {
        return nullptr;
    }
}

// d * q for the integer q held as the float 2^23 + q (bits 0x4B000000 | q), in one FMA: d * (2^23 + q) + dc with
// dc = -d * 2^23 (exact: a power-of-two scaling) is d * q rounded once, the same bits as d * (float) q
__device__ __forceinline__ float mulq(float d, float dc, uint32_t bits) { return __fmaf_rn(d, __int_as_float(bits), dc); }
__device__ __forceinline__ float bias23(float d) { return -d * 8388608.0f; }

// v * (sign bit j of `signs` ? -1 : 1), exactly: a sign-bit flip
__device__ __forceinline__ float flip(float v, uint32_t signs, int j) {
    return __uint_as_float(__float_as_uint(v) ^ ((signs << (31 - j)) & 0x80000000u));
}

// kvalues_iq4nl + 128 as bytes, 4 per word (entries 0-3, 4-7, 8-11, 12-15)
constexpr uint32_t KV4_0 = 0x3F2D1801u, KV4_1 = 0x766A5D4Fu, KV4_2 = 0xA6998D81u, KV4_3 = 0xF1D9C5B5u;
// the 8 nibbles of w (byte b: low nibble = value b, high nibble = value b + 16 of its group of 32) looked up in
// kvalues_iq4nl + 128: lo = bytes of values 0..3, hi = values 16..19 (relative to w's first byte)
__device__ __forceinline__ void iq4_lookup(uint32_t w, uint32_t & lo, uint32_t & hi) {
    const uint32_t idx = w & 0x77777777u, sel = 0x32103210u | ((w & 0x88888888u) >> 1);
    uint32_t t[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t a = __byte_perm(KV4_0, KV4_1, idx >> (16 * i)), b = __byte_perm(KV4_2, KV4_3, idx >> (16 * i));
        t[i] = __byte_perm(a, b, sel >> (16 * i));  // nibble order: value 0, 16, 1, 17 | 2, 18, 3, 19
    }
    lo = __byte_perm(t[0], t[1], 0x6420);
    hi = __byte_perm(t[0], t[1], 0x7531);
}

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t * q, float & d, float & m) {
    if (j < 4) {
        d = (float) (q[j] & 63);
        m = (float) (q[j + 4] & 63);
    } else {
        d = (float) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = (float) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

template <uint32_t TY> struct DQ;

template <> struct DQ<T_BF16> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * = nullptr) {
        const uint8_t * p = row + g * 64;
#pragma unroll
        for (int j = 0; j < 32; j += 4)
            f(j, bf16f(ld16(p + 2 * j)), bf16f(ld16(p + 2 * j + 2)), bf16f(ld16(p + 2 * j + 4)), bf16f(ld16(p + 2 * j + 6)));
    }
};

template <> struct DQ<T_Q8_0> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * = nullptr) {
        const uint8_t * b = row + g * 34;
        const float d = ldh(b);
#pragma unroll
        for (int j = 0; j < 32; j += 4) {
            const uint32_t w0 = ld16(b + 2 + j) ^ 0x8080u, w1 = ld16(b + 4 + j) ^ 0x8080u;
            f(j, byte_f(w0, 0, 128.0f) * d, byte_f(w0, 1, 128.0f) * d, byte_f(w1, 0, 128.0f) * d, byte_f(w1, 1, 128.0f) * d);
        }
    }
};

template <> struct DQ<T_IQ4_NL> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * = nullptr) {
        const uint8_t * b = row + g * 18;
        const float d = ldh(b);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t lo, hi;
            iq4_lookup(ld32(b + 2 + 4 * k), lo, hi);
            f(4 * k, d * byte_f(lo, 0, 128.0f), d * byte_f(lo, 1, 128.0f), d * byte_f(lo, 2, 128.0f), d * byte_f(lo, 3, 128.0f));
            f(16 + 4 * k, d * byte_f(hi, 0, 128.0f), d * byte_f(hi, 1, 128.0f), d * byte_f(hi, 2, 128.0f),
              d * byte_f(hi, 3, 128.0f));
        }
    }
};

template <> struct DQ<T_Q2_0> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * = nullptr) {
        const uint8_t * b = row + (g >> 1) * 18;
        const float d = ldh(b);
        const uint8_t * qs = b + 2 + (g & 1) * 8;
        auto q = [&](uint32_t w, int j) { return (__int_as_float(0x4B000000u | ((w >> (2 * j)) & 3u)) - 8388609.0f) * d; };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = ld16(qs + 2 * k);  // 8 values of 2 bits
            f(8 * k, q(w, 0), q(w, 1), q(w, 2), q(w, 3));
            f(8 * k + 4, q(w, 4), q(w, 5), q(w, 6), q(w, 7));
        }
    }
};

// 8 grid bytes (two words) times dl with signs: runs j0 and j0 + 4
template <typename F>
__device__ __forceinline__ void grid8(F && f, int j0, uint32_t g0, uint32_t g1, float dl, uint32_t signs) {
    const float dc = bias23(dl);
    auto q = [&](uint32_t g, int k, int j) { return flip(mulq(dl, dc, byte_m(g, k)), signs, j); };
    f(j0, q(g0, 0, 0), q(g0, 1, 1), q(g0, 2, 2), q(g0, 3, 3));
    f(j0 + 4, q(g1, 0, 4), q(g1, 1, 5), q(g1, 2, 6), q(g1, 3, 7));
}

template <> struct DQ<T_IQ2_XXS> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * __restrict__ tab) {
        const uint8_t * b = row + (g >> 3) * 66;
        const int ib = g & 7;
        const float d = ldh(b);
        const uint32_t a0 = ld32(b + 2 + 8 * ib), a1 = ld32(b + 2 + 8 * ib + 4);
        const float db = d * (0.5f + u2f(a1 >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 grid = *(const uint2 *) &tab[2 * ((a0 >> (8 * l)) & 255)];
            grid8(f, 8 * l, grid.x, grid.y, db, ksign((a1 >> (7 * l)) & 127));
        }
    }
};

template <> struct DQ<T_IQ2_XS> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * __restrict__ tab) {
        const uint8_t * b = row + (g >> 3) * 74;
        const int ib = g & 7;
        const float d = ldh(b);
        const uint32_t sc = b[2 + 64 + ib];
        const float db0 = d * (0.5f + u2f(sc & 0xF)) * 0.25f;
        const float db1 = d * (0.5f + u2f(sc >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t q = ld16(b + 2 + 2 * (4 * ib + l));
            const uint2 grid = *(const uint2 *) &tab[2 * (q & 511)];
            grid8(f, 8 * l, grid.x, grid.y, l < 2 ? db0 : db1, ksign(q >> 9));
        }
    }
};

template <> struct DQ<T_IQ2_S> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * __restrict__ tab) {
        const uint8_t * b = row + (g >> 3) * 82;
        const int ib = g & 7;
        const float d = ldh(b);
        const uint32_t qs = ld32(b + 2 + 4 * ib), signs = ld32(b + 2 + 32 + 4 * ib);
        const uint32_t qh = b[2 + 64 + ib];
        const uint32_t sc = b[2 + 64 + 8 + ib];
        const float db0 = d * (0.5f + u2f(sc & 0xF)) * 0.25f;
        const float db1 = d * (0.5f + u2f(sc >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 grid = *(const uint2 *) &tab[2 * (((qs >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300))];
            grid8(f, 8 * l, grid.x, grid.y, l < 2 ? db0 : db1, signs >> (8 * l));
        }
    }
};

template <> struct DQ<T_IQ3_XXS> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * __restrict__ tab) {
        const uint8_t * b = row + (g >> 3) * 98;
        const int ib = g & 7;
        const float d = ldh(b);
        const uint32_t q0 = ld32(b + 2 + 8 * ib), q1 = ld32(b + 2 + 8 * ib + 4);
        const uint32_t aux = ld32(b + 2 + 64 + 4 * ib);
        const float db = d * (0.5f + u2f(aux >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qq = l < 2 ? q0 : q1, s = 16 * (l & 1);
            grid8(f, 8 * l, tab[(qq >> s) & 255], tab[(qq >> (s + 8)) & 255], db, ksign((aux >> (7 * l)) & 127));
        }
    }
};

template <> struct DQ<T_IQ3_S> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * __restrict__ tab) {
        const uint8_t * b = row + (g >> 3) * 110;
        const int ib = g & 7;
        const float d = ldh(b);
        const uint32_t q0 = ld32(b + 2 + 8 * ib), q1 = ld32(b + 2 + 8 * ib + 4);
        const uint32_t qh = b[2 + 64 + ib];
        const uint32_t signs = ld32(b + 2 + 64 + 8 + 4 * ib);
        const uint32_t scb = b[2 + 64 + 8 + 32 + (ib >> 1)];
        const float db = d * u2f(1 + 2 * ((scb >> (4 * (ib & 1))) & 0xF));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qq = l < 2 ? q0 : q1, s = 16 * (l & 1);
            grid8(f, 8 * l, tab[((qq >> s) & 255) | ((qh << (8 - 2 * l)) & 256)],
                  tab[((qq >> (s + 8)) & 255) | ((qh << (7 - 2 * l)) & 256)], db, signs >> (8 * l));
        }
    }
};

template <> struct DQ<T_IQ4_XS> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * = nullptr) {
        const uint8_t * b = row + (g >> 3) * 136;
        const int ib = g & 7;
        const float d = ldh(b);
        const uint32_t sh = ld16(b + 2);
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (u2f(ls) - 32.0f);
        const uint8_t * qs = b + 8 + 16 * ib;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t lo, hi;
            iq4_lookup(ld32a(qs + 4 * k), lo, hi);
            f(4 * k, dl * byte_f(lo, 0, 128.0f), dl * byte_f(lo, 1, 128.0f), dl * byte_f(lo, 2, 128.0f),
              dl * byte_f(lo, 3, 128.0f));
            f(16 + 4 * k, dl * byte_f(hi, 0, 128.0f), dl * byte_f(hi, 1, 128.0f), dl * byte_f(hi, 2, 128.0f),
              dl * byte_f(hi, 3, 128.0f));
        }
    }
};

template <> struct DQ<T_Q4_K> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * = nullptr) {
        const uint8_t * b = row + (g >> 3) * 144;
        const int ib = g & 7;
        const float d = ldh(b), dmin = ldh(b + 2);
        float sc, m;
        scale_min_k4(ib, b + 4, sc, m);
        const float d1 = d * sc, m1 = dmin * m, d1c = bias23(d1);
        const uint8_t * q = b + 16 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
        auto v = [&](uint32_t n) { return __fsub_rn(mulq(d1, d1c, 0x4B000000u | (n & 0xF)), m1); };
#pragma unroll
        for (int j = 0; j < 32; j += 4) {
            const uint32_t w = ld32a(q + j) >> sh;
            f(j, v(w), v(w >> 8), v(w >> 16), v(w >> 24));
        }
    }
};

// FAIE-GLM: Q3_K (ggml block_q3_K: hmask[32], qs[64], scales[12], d). Group g = 32 values: block g >> 3, sub-block
// ib = g & 7 (half ib >> 2, shift 2 (ib & 3)); value i = d * (scale - 32) * ((qs >> shift & 3) - (hmask bit ib ? 0 : 4)),
// scale 2 ib for i < 16 and 2 ib + 1 above (16 six-bit scales). Rows sit at 110-byte strides, so loads are 16-bit.
template <> struct DQ<T_Q3_K> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * = nullptr) {
        const uint8_t * b = row + (g >> 3) * 110;
        const int ib = g & 7, w = ib >> 1;
        const float d = ldh(b + 108);
        const uint32_t a0 = ld32(b + 96), a1 = ld32(b + 100), a2 = ld32(b + 104);
        const uint32_t sw = ((((w & 1) ? a1 : a0) >> ((w >> 1) * 4)) & 0x0F0F0F0Fu) | (((a2 >> (2 * w)) & 0x03030303u) << 4);
        const int sb = 16 * (ib & 1);  // byte 2 (ib & 1) of sw, then the next byte
        const float dl0 = d * (float) ((int) ((sw >> sb) & 0xFF) - 32), dl1 = d * (float) ((int) ((sw >> (sb + 8)) & 0xFF) - 32);
        const float dc0 = bias23(dl0), dc1 = bias23(dl1), m40 = 4.0f * dl0, m41 = 4.0f * dl1;
        const uint8_t * qs = b + 32 + 32 * (ib >> 2);
        const int sh = 2 * (ib & 3);
        // u = two bits | hmask bit << 2 is q + 4 (0..7): d_l * u in one FMA (mulq), then - 4 d_l
        auto v = [&](float dl, float dc, float m4, uint32_t q, uint32_t h) {
            return __fsub_rn(mulq(dl, dc, 0x4B000000u | (q & 3u) | ((h & 1u) << 2)), m4);
        };
#pragma unroll
        for (int j = 0; j < 32; j += 4) {
            const uint32_t q = ld32(qs + j) >> sh, h = ld32(b + j) >> ib;
            const float dl = j < 16 ? dl0 : dl1, dc = j < 16 ? dc0 : dc1, m4 = j < 16 ? m40 : m41;
            f(j, v(dl, dc, m4, q, h), v(dl, dc, m4, q >> 8, h >> 8), v(dl, dc, m4, q >> 16, h >> 16), v(dl, dc, m4, q >> 24, h >> 24));
        }
    }
};

template <> struct DQ<T_Q5_K> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * = nullptr) {
        const uint8_t * b = row + (g >> 3) * 176;
        const int ib = g & 7;
        const float d = ldh(b), dmin = ldh(b + 2);
        float sc, m;
        scale_min_k4(ib, b + 4, sc, m);
        const float d1 = d * sc, m1 = dmin * m, d1c = bias23(d1);
        const uint8_t * qh = b + 16;
        const uint8_t * ql = b + 48 + 32 * (ib >> 1);
        const int sh = 4 * (ib & 1);
        auto v = [&](uint32_t w, uint32_t h) { return __fsub_rn(mulq(d1, d1c, 0x4B000000u | (w & 0xF) | ((h & 1) << 4)), m1); };
#pragma unroll
        for (int j = 0; j < 32; j += 4) {
            const uint32_t w = ld32a(ql + j) >> sh, h = ld32a(qh + j) >> ib;
            f(j, v(w, h), v(w >> 8, h >> 8), v(w >> 16, h >> 16), v(w >> 24, h >> 24));
        }
    }
};

template <> struct DQ<T_Q6_K> {
    template <typename F>
    __device__ __forceinline__ static void run(const uint8_t * __restrict__ row, int g, F && f, const uint32_t * = nullptr) {
        const uint8_t * b = row + (g >> 3) * 210;
        const int ib = g & 7, n = ib >> 2, qu = ib & 3;
        const uint8_t * ql = b + 64 * n + ((qu & 1) ? 32 : 0);
        const uint8_t * qh = b + 128 + 32 * n;
        const int8_t * sc = (const int8_t *) (b + 192 + 8 * n);
        const float d = ldh(b + 208);
        const int lsh = (qu & 2) ? 4 : 0, hsh = 2 * qu;
        // ds = d * sc is exact (11 + 7 significant bits), so ds * 3 * 2^22 is too, and the integer q - 32 rides on
        // 1.5 * 2^23: bits 0x4B3FFFE0 + q are the float 1.5 * 2^23 + (q - 32)
        const float ds0 = d * (float) sc[2 * qu], ds1 = d * (float) sc[1 + 2 * qu];
        const float dc0 = -ds0 * 12582912.0f, dc1 = -ds1 * 12582912.0f;
        auto v = [&](float ds, float dc, uint32_t w, uint32_t h) {
            return __fmaf_rn(ds, __int_as_float(0x4B3FFFE0u + ((w & 0xF) | ((h & 3) << 4))), dc);
        };
#pragma unroll
        for (int j = 0; j < 32; j += 4) {
            const uint32_t w0 = ld16(ql + j) >> lsh, w1 = ld16(ql + j + 2) >> lsh;
            const uint32_t h0 = ld16(qh + j) >> hsh, h1 = ld16(qh + j + 2) >> hsh;
            const float ds = j < 16 ? ds0 : ds1, dc = j < 16 ? dc0 : dc1;
            f(j, v(ds, dc, w0, h0), v(ds, dc, w0 >> 8, h0 >> 8), v(ds, dc, w1, h1), v(ds, dc, w1 >> 8, h1 >> 8));
        }
    }
};

// the global codebook of a grid format (nullptr for the others)
template <uint32_t TY> __device__ __forceinline__ const uint32_t * gtab() {
    if constexpr (GRID<TY>::words > 0) return GRID<TY>::tab();
    else return nullptr;
}

template <uint32_t TY> __device__ __forceinline__ void dq32(const uint8_t * __restrict__ row, int g, float * v) {
    DQ<TY>::run(row, g, [&](int j, float a, float b, float c, float d) {
        v[j] = a;
        v[j + 1] = b;
        v[j + 2] = c;
        v[j + 3] = d;
    }, gtab<TY>());
}

// ---- faie2fn.cu lines 759-924 ----
// ---------------------------------------------------------------------------------------------
// tiled GEMV
//
// At load every weight is repacked into units of 16 rows x one chunk of CV values (256 when the row length allows,
// else 128/64/32; BF16 always 64): unit (tile T, chunk c) starts at byte (T * nch + c) * 16 * cb and holds the 16
// rows' cb bytes back to back (cb = bytes of CV values). A pure permutation of the GGUF bytes (rows padded to a
// multiple of 16 with zeros), so dq32 decodes a row of a unit exactly like the same span of the original row.
// Expert tensors are stacks of 640- or 2560-row matrices, so a tile never straddles two experts.
//
// A warp owns a contiguous range of a tile's chunks (split si of S = wpt x ks). It stages each unit in shared memory
// with cp.async (double buffered), then lane = (row lane & 15, half lane >> 4 of the unit's 32-value groups) decodes
// with dq32 and reads x with __ldg float4. The halves meet by shfl_xor 16, the wpt warps of a tile in shared memory
// (warp order), the ks blocks of a tile through a partial buffer summed in split order. Every sum has a fixed order
// that depends on the weight's shape only, never on the number of tokens, so a token's result is bit-identical in
// any batch. The dense kernels are persistent: as many blocks as fit the GPU, each walking groups of tb tiles with
// the next unit's copy in flight across tile boundaries (no partial last wave).

template <uint32_t TY> struct QT;
template <> struct QT<T_BF16>    { static constexpr int qk = 1,   bytes = 2;   };
template <> struct QT<T_Q8_0>    { static constexpr int qk = 32,  bytes = 34;  };
template <> struct QT<T_IQ4_NL>  { static constexpr int qk = 32,  bytes = 18;  };
template <> struct QT<T_Q2_0>    { static constexpr int qk = 64,  bytes = 18;  };
template <> struct QT<T_Q3_K>    { static constexpr int qk = 256, bytes = 110; };  // FAIE-GLM
template <> struct QT<T_Q4_K>    { static constexpr int qk = 256, bytes = 144; };
template <> struct QT<T_Q5_K>    { static constexpr int qk = 256, bytes = 176; };
template <> struct QT<T_Q6_K>    { static constexpr int qk = 256, bytes = 210; };
template <> struct QT<T_IQ2_XXS> { static constexpr int qk = 256, bytes = 66;  };
template <> struct QT<T_IQ2_XS>  { static constexpr int qk = 256, bytes = 74;  };
template <> struct QT<T_IQ2_S>   { static constexpr int qk = 256, bytes = 82;  };
template <> struct QT<T_IQ3_XXS> { static constexpr int qk = 256, bytes = 98;  };
template <> struct QT<T_IQ3_S>   { static constexpr int qk = 256, bytes = 110; };
template <> struct QT<T_IQ4_XS>  { static constexpr int qk = 256, bytes = 136; };

// bytes of one row of a unit
template <uint32_t TY, int CV> __host__ __device__ constexpr int qcb() { return CV / QT<TY>::qk * QT<TY>::bytes; }

__device__ __forceinline__ void cp16(void * smem, const void * gmem) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// FMA chains of one token over a run of four values (chain k takes values j + k), written out with __fmaf_rn so every
// kernel instantiation (1-token or 8-token, dense or expert) computes the same roundings for the same token
__device__ __forceinline__ void fma4(float (&c)[4], const float * __restrict__ xp, float v0, float v1, float v2, float v3) {
    const float4 q = __ldg((const float4 *) xp);
    c[0] = __fmaf_rn(v0, q.x, c[0]);
    c[1] = __fmaf_rn(v1, q.y, c[1]);
    c[2] = __fmaf_rn(v2, q.z, c[2]);
    c[3] = __fmaf_rn(v3, q.w, c[3]);
}
__device__ __forceinline__ float chains(const float (&c)[4]) { return __fadd_rn(__fadd_rn(c[0], c[1]), __fadd_rn(c[2], c[3])); }

// one run of four values against tokens t < nt (x of token t at xp + t * xs): every x load is issued before the FMAs
// (predicated, not branched, so they overlap); chains of tokens >= nt are left for the caller to ignore
template <int NT>
__device__ __forceinline__ void fma4n(float (&c)[NT][4], const float * __restrict__ xp, int xs, int nt, float v0, float v1,
                                      float v2, float v3) {
    float4 q[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)  // the 1-token kernel loads unconditionally (a forward has at least one token)
        q[t] = NT == 1 || t < nt ? __ldg((const float4 *) (xp + (size_t) t * xs)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        c[t][0] = __fmaf_rn(v0, q[t].x, c[t][0]);
        c[t][1] = __fmaf_rn(v1, q[t].y, c[t][1]);
        c[t][2] = __fmaf_rn(v2, q[t].z, c[t][2]);
        c[t][3] = __fmaf_rn(v3, q[t].w, c[t][3]);
    }
}

// One warp: a[m][t] += rows (lane & 15) of NM tiled matrices . x[t], over n consecutive chunks. src[m] = the first unit
// of matrix m; x = x[0] at the first chunk (token stride xs). buf = nbuf stages x NM units of shared memory.
template <uint32_t TY, int CV, int NM, int NA>
__device__ __forceinline__ void tile_dot(const uint8_t * const * src, int n, uint8_t * buf, int nbuf,
                                         const float * __restrict__ x, int xs, int nt, float (&a)[NM][NA], int lane,
                                         const uint32_t * __restrict__ tab) {
    constexpr int CB = qcb<TY, CV>(), UB = 16 * CB, GPC = CV / 32, GPH = GPC > 1 ? GPC / 2 : 1;
    auto stage = [&](int j, int sb) {
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            uint8_t * d = buf + (sb * NM + m) * UB;
            const uint8_t * s = src[m] + (size_t) j * UB;
            for (int p = lane; p < CB; p += 32) cp16(d + 16 * p, s + 16 * p);
        }
        cp_commit();
    };
    if (n > 0) stage(0, 0);
    // k_tmoe_down reads sel before this wait (k_route is three kernels back, and the two between trigger only after
    // k_route completed); k_tmoe_gu waits before it reads sel
    pdl_wait();
    x = after_wait(x);
    pdl_trigger();
    for (int j = 0; j < n; ++j) {
        const int cur = nbuf > 1 ? (j & 1) : 0;
        if (nbuf > 1 && j + 1 < n) {
            stage(j + 1, cur ^ 1);  // that buffer was last read in iteration j - 1, closed by its __syncwarp
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();
#pragma unroll 1
        for (int q = 0; q < GPH; ++q) {
            const int g = (lane >> 4) * GPH + q;
            if (g >= GPC) break;
            const float * xg = x + j * CV + g * 32;
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                float c[NA][4] = {};
                DQ<TY>::run(buf + (cur * NM + m) * UB + (lane & 15) * CB, g, [&](int jj, float v0, float v1, float v2, float v3) {
                    fma4n<NA>(c, xg + jj, xs, nt, v0, v1, v2, v3);
                }, tab);
#pragma unroll
                for (int t = 0; t < NA; ++t) a[m][t] = __fadd_rn(a[m][t], chains(c[t]));
            }
        }
        __syncwarp();
        if (nbuf == 1 && j + 1 < n) stage(j + 1, 0);
    }
}

// Finish a tile: halves by shfl_xor 16, the tile's wpt warps through red[warp][16][NT] in warp order (one
// __syncthreads; callers alternate two red buffers between tiles), then row results to y (ks == 1) or to
// part[split][t][ntiles * 16].
template <int NT>
__device__ __forceinline__ void tile_reduce(float (&a)[NT], float * red, int warp, int lane, int tl, int wk, int wpt) {
#pragma unroll
    for (int t = 0; t < NT; ++t) a[t] += __shfl_xor_sync(0xffffffffu, a[t], 16);
    if (wpt > 1) {
        if (lane < 16) {
#pragma unroll
            for (int t = 0; t < NT; ++t) red[(warp * 16 + lane) * NT + t] = a[t];
        }
        __syncthreads();
        if (wk == 0 && lane < 16) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float s = red[(tl * wpt * 16 + lane) * NT + t];
                for (int k = 1; k < wpt; ++k) s += red[((tl * wpt + k) * 16 + lane) * NT + t];
                a[t] = s;
            }
        }
    }
}

template <int NT>
__device__ __forceinline__ void tile_store(float (&a)[NT], float * red, int warp, int lane, int tl, int wk, int wpt,
                                           int tile, int ntiles, int rows, int nt, int ks, float * __restrict__ y, int ys,
                                           int acc, float * __restrict__ part) {
    tile_reduce<NT>(a, red, warp, lane, tl, wk, wpt);
    if (wk != 0 || lane >= 16 || tile >= ntiles) return;
    const int r = tile * 16 + lane;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= nt) break;
        if (ks == 1) {
            if (r < rows) {
                float * o = y + (size_t) t * ys + r;
                *o = acc ? *o + a[t] : a[t];
            }
        } else {
            part[((size_t) blockIdx.y * MAXT + t) * ntiles * 16 + r] = a[t];
        }
    }
}

// ---- faie2fn.cu lines 960-1028 ----
// y[t][r] (+)= W[r] . x[t] for t < nt <= NT.  grid (persistent, ks), tb * wpt warps: block x walks tile groups
// blockIdx.x + i * gridDim.x of tb tiles; warp (tl, wk) takes tile group * tb + tl, chunk split blockIdx.y * wpt + wk.
// One instantiation per token count NT = 1..GW (by_nt): a wider kernel would spend NT tokens' arithmetic on fewer
// (speculative verification runs every size from 2 to 8). All run the same per-token ops.
template <uint32_t TY, int CV, int NT>
__global__ void __launch_bounds__(256, 2) k_tgemv(const uint8_t * __restrict__ W, int ntiles, int nch, int rows, int wpt,
                                                  int ks, int nbuf, const float * __restrict__ x, int xs,
                                                  float * __restrict__ y, int ys, int nt, int acc, float * __restrict__ part,
                                                  int early) {
    constexpr int CB = qcb<TY, CV>(), UB = 16 * CB, GPC = CV / 32, GPH = GPC > 1 ? GPC / 2 : 1;
    extern __shared__ __align__(16) uint8_t sm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5, tb = nw / wpt;
    const int tl = warp / wpt, wk = warp % wpt;
    const int S = wpt * ks, si = blockIdx.y * wpt + wk;
    const int c0 = si * nch / S, n = (si + 1) * nch / S - c0;
    const int ngroups = (ntiles + tb - 1) / tb;
    uint8_t * buf = sm + (size_t) warp * nbuf * UB;
    float * red = (float *) (sm + (size_t) nw * nbuf * UB);
    const uint32_t * tab = stage_grid<TY>((uint32_t *) (red + nw * 2 * 16 * GW));
    // steps (group gi, chunk j < n); a step stages unit (gi * tb + tl, c0 + j), nothing past the last tile
    auto stage = [&](int gi, int j, int sb) {
        const int tile = gi * tb + tl;
        if (tile < ntiles) {
            const uint8_t * src = W + ((size_t) tile * nch + c0 + j) * UB;
            for (int p = lane; p < CB; p += 32) cp16(buf + sb * UB + 16 * p, src + 16 * p);
        }
        cp_commit();
    };
    int gi = blockIdx.x, sidx = 0;
    if (gi < ngroups) stage(gi, 0, 0);
    if (!early) pdl_wait();
    x = after_wait(x);
    pdl_trigger();
    for (int it = 0; gi < ngroups; ++it, gi += gridDim.x) {
        const int tile = gi * tb + tl;
        float a[NT] = {};
        for (int j = 0; j < n; ++j, ++sidx) {
            const int cur = nbuf > 1 ? (sidx & 1) : 0;
            const int gn = j + 1 < n ? gi : gi + gridDim.x, jn = j + 1 < n ? j + 1 : 0;
            if (nbuf > 1 && gn < ngroups) {
                stage(gn, jn, cur ^ 1);  // that buffer was last read in the previous step, closed by its __syncwarp
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncwarp();
            if (tile < ntiles) {
                const uint8_t * rp = buf + cur * UB + (lane & 15) * CB;
#pragma unroll 1
                for (int q = 0; q < GPH; ++q) {
                    const int g = (lane >> 4) * GPH + q;
                    if (g >= GPC) break;
                    const float * xg = x + (c0 + j) * CV + g * 32;
                    float c[NT][4] = {};
                    DQ<TY>::run(rp, g, [&](int jj, float v0, float v1, float v2, float v3) {
                        fma4n<NT>(c, xg + jj, xs, nt, v0, v1, v2, v3);
                    }, tab);
#pragma unroll
                    for (int t = 0; t < NT; ++t) a[t] = __fadd_rn(a[t], chains(c[t]));
                }
            }
            __syncwarp();
            if (nbuf == 1 && gn < ngroups) stage(gn, jn, 0);
        }
        tile_store<NT>(a, red + (it & 1) * nw * 16 * NT, warp, lane, tl, wk, wpt, tile, ntiles, rows, nt, ks, y, ys, acc,
                       part);
    }
    if (early) pdl_wait();
}

// ---- faie2fn.cu lines 1102-1262 ----
__global__ void k_tg_reduce(const float * __restrict__ part, int ks, int rpad, int rows, float * __restrict__ y, int ys,
                            int acc) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows) return;
    float s = part[(size_t) t * rpad + r];
    for (int k = 1; k < ks; ++k) s += part[((size_t) k * MAXT + t) * rpad + r];
    float * o = y + (size_t) t * ys + r;
    *o = acc ? *o + s : s;
}

// routed experts, gate and up: act[pair][r] = silu(gate_e[r] . x[t]) * (up_e[r] . x[t]), e = sel[pair], t = pair / NEU.
// grid (ceil(40 / tb), npairs), tb * wpt warps: warp (tl, wk) owns expert tile blockIdx.x * tb + tl, chunk split wk of 10,
// and stages the gate and up units of each chunk together.
// Expert e's tiles start at Wg + e * (its bytes), or at Pg[e] when a pointer table is given (one-card mode: VRAM or
// mapped host RAM); the tables are written at load only.
template <uint32_t TY>
__global__ void __launch_bounds__(256, 2) k_tmoe_gu(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
                                                 const uint8_t * const * __restrict__ Pg,
                                                 const uint8_t * const * __restrict__ Pu,
                                                 const int * __restrict__ sel, const float * __restrict__ x,
                                                 float * __restrict__ act, int wpt) {
    constexpr int UB = 16 * qcb<TY, 256>(), NCH = D / 256, TPE = FFE / 16;
    extern __shared__ __align__(16) uint8_t sm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int tl = warp / wpt, wk = warp % wpt, te = blockIdx.x * (nw / wpt) + tl;
    const int pair = blockIdx.y, t = pair / NEU;
    const int nbuf = (NCH + wpt - 1) / wpt > 1 ? 2 : 1;
    const uint32_t * tab = stage_grid<TY>((uint32_t *) (sm + (size_t) nw * nbuf * 2 * UB + (size_t) nw * 16 * 2 * 4));
    pdl_wait();  // sel comes from k_route, the kernel just before
    const int e = after_wait(sel)[pair];
    const int c0 = wk * NCH / wpt, n = te < TPE ? (wk + 1) * NCH / wpt - c0 : 0;
    const size_t es = (size_t) TPE * NCH * UB, u0 = ((size_t) te * NCH + c0) * UB;
    const uint8_t * src[2] = {(Pg ? Pg[e] : Wg + e * es) + u0, (Pu ? Pu[e] : Wu + e * es) + u0};
    float a[2][1] = {};
    tile_dot<TY, 256, 2, 1>(src, n, sm + (size_t) warp * nbuf * 2 * UB, nbuf, x + (size_t) t * D + c0 * 256, 0, 1, a, lane, tab);
    float g = a[0][0] + __shfl_xor_sync(0xffffffffu, a[0][0], 16);
    float u = a[1][0] + __shfl_xor_sync(0xffffffffu, a[1][0], 16);
    if (wpt > 1) {
        float * red = (float *) (sm + (size_t) nw * nbuf * 2 * UB);
        if (lane < 16) { red[(warp * 16 + lane) * 2] = g; red[(warp * 16 + lane) * 2 + 1] = u; }
        __syncthreads();
        if (wk != 0 || lane >= 16) return;
        g = red[(tl * wpt * 16 + lane) * 2];
        u = red[(tl * wpt * 16 + lane) * 2 + 1];
        for (int k = 1; k < wpt; ++k) {
            g += red[((tl * wpt + k) * 16 + lane) * 2];
            u += red[((tl * wpt + k) * 16 + lane) * 2 + 1];
        }
    }
    if (lane < 16 && te < TPE) act[(size_t) pair * FFE + te * 16 + lane] = silu(g) * u;
}

// The same arithmetic on 8-row half tiles: 800 blocks of wpt warps instead of 400 spread 3 / 2 over the SMs (the busiest
// SM held 1.28x the average), and each lane decodes one matrix. Lane = (row 0..7, matrix gate/up, half of the unit's
// groups); per lane the sequence of FMAs, the half merge (shfl_xor 16) and the warp merge (wk order) are the ones of
// k_tmoe_gu, so the results are bit-identical.
template <uint32_t TY>
__global__ void __launch_bounds__(160, 5) k_tmoe_gu8(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
                                                  const uint8_t * const * __restrict__ Pg,
                                                  const uint8_t * const * __restrict__ Pu,
                                                  const int * __restrict__ sel, const float * __restrict__ x,
                                                  float * __restrict__ act, int wpt) {
    constexpr int CB = qcb<TY, 256>(), HB = 8 * CB, NCH = D / 256, TPE = FFE / 8;
    extern __shared__ __align__(16) uint8_t sm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int tl = warp / wpt, wk = warp % wpt, te = blockIdx.x * (nw / wpt) + tl;  // 8-row tile of the expert
    const int pair = blockIdx.y, t = pair / NEU;
    const int nbuf = (NCH + wpt - 1) / wpt > 1 ? 2 : 1;
    const int r8 = lane & 7, m = (lane >> 3) & 1, h = lane >> 4;
    uint8_t * buf = sm + (size_t) warp * nbuf * 2 * HB;
    float * red = (float *) (sm + (size_t) nw * nbuf * 2 * HB);
    const uint32_t * tab = stage_grid<TY>((uint32_t *) (red + nw * 16));
    pdl_wait();  // sel comes from k_route, the kernel just before
    const int e = after_wait(sel)[pair];
    x = after_wait(x);
    const int c0 = wk * NCH / wpt, n = te < TPE ? (wk + 1) * NCH / wpt - c0 : 0;
    // unit (tile te / 2, chunk) of expert e; this tile is the (te & 1)-th half of it
    const size_t es = (size_t) (TPE / 2) * NCH * (16 * CB);
    const size_t u0 = ((size_t) (te >> 1) * NCH + c0) * (16 * CB) + (size_t) (te & 1) * HB;
    const uint8_t * src[2] = {(Pg ? Pg[e] : Wg + e * es) + u0, (Pu ? Pu[e] : Wu + e * es) + u0};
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
    if (lane < 8 && te < TPE) act[(size_t) pair * FFE + te * 8 + lane] = silu(g) * u;
}

// routed experts, down: dpart[pair][r] = down_e[r] . act[pair] (the slot weights are applied in k_hc_add).
// grid (ceil(160 / tb), npairs), tb * wpt warps; 640 columns = 5 chunks of 128.
template <uint32_t TY>
__global__ void __launch_bounds__(256, 2) k_tmoe_down(const uint8_t * __restrict__ Wd,
                                                   const uint8_t * const * __restrict__ Pd, const int * __restrict__ sel,
                                                   const float * __restrict__ act, float * __restrict__ dpart, int wpt) {
    constexpr int UB = 16 * qcb<TY, 128>(), NCH = FFE / 128, TPE = D / 16;
    extern __shared__ __align__(16) uint8_t sm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int tl = warp / wpt, wk = warp % wpt, te = blockIdx.x * (nw / wpt) + tl;
    const int pair = blockIdx.y, e = sel[pair];
    const int nbuf = (NCH + wpt - 1) / wpt > 1 ? 2 : 1;
    const int c0 = wk * NCH / wpt, n = te < TPE ? (wk + 1) * NCH / wpt - c0 : 0;
    const uint8_t * src = (Pd ? Pd[e] : Wd + (size_t) e * TPE * NCH * UB) + ((size_t) te * NCH + c0) * UB;
    float a[1][1] = {};
    tile_dot<TY, 128, 1, 1>(&src, n, sm + (size_t) warp * nbuf * UB, nbuf, act + (size_t) pair * FFE + c0 * 128, 0, 1, a,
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

// ---- faie2fn.cu lines 1264-1295 ----
// row i of tile T of a hyper-connection up weight (rows s * D + c for stream s, column c) in the order tile_mix reads:
// tile T holds columns 4T..4T+3, row 4 * (c % 4) + s
__host__ __device__ inline uint64_t hc_perm_row(uint64_t T, int i) { return (uint64_t) (i & 3) * D + T * 4 + (i >> 2); }

// repack GGUF rows into tiled units (see above); hcperm: rows in hc_perm_row order.  one warp per unit, 8 per block
__global__ void k_repack(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, int rows, uint64_t rb, int cb,
                         int nch, uint64_t nunits, int hcperm) {
    const uint64_t u = blockIdx.x * 8ull + (threadIdx.x >> 5);
    if (u >= nunits) return;
    const int lane = threadIdx.x & 31;
    const uint64_t T = u / nch, c = u % nch;
    uint8_t * d = dst + u * 16 * cb;
    for (int i = 0; i < 16; ++i) {
        const uint64_t r = hcperm ? hc_perm_row(T, i) : T * 16 + i;
        const uint8_t * s = src + r * rb + c * cb;
        for (int b = lane; b < cb; b += 32) d[i * cb + b] = r < (uint64_t) rows ? s[b] : 0;
    }
}

// dequantize whole rows (unit tests and embedding lookups): out[r][c]
template <uint32_t TY>
__global__ void k_dequant_rows(const uint8_t * __restrict__ W, uint64_t rb, const int * __restrict__ ids, int ngroups,
                               float * __restrict__ out) {
    const int r = blockIdx.x;
    const uint8_t * row = W + (size_t) (ids ? ids[r] : r) * rb;
    for (int g = threadIdx.x; g < ngroups; g += blockDim.x) {
        float v[32];
        dq32<TY>(row, g, v);
#pragma unroll
        for (int j = 0; j < 32; ++j) out[(size_t) r * ngroups * 32 + g * 32 + j] = v[j];
    }
}

// ---- faie2fn.cu lines 1316-1346 ----
// A GEMV result as its consumer reads it: value(t, r) = sum over splits k = 0, 1, ... of p[k * kst + t * ts + r].
// With ks == 1 it is the output buffer itself; with ks > 1 the consumer adds the split-K partials, in the same order
// k_tg_reduce would, so folding the reduction into the consumer changes no bit.
struct GOut {
    const float * p;
    int ks, ts;
    size_t kst;
};
__device__ __forceinline__ float gval(const GOut & o, int t, int r) {
    const float * q = o.p + (size_t) t * o.ts + r;
    float s = q[0];
    for (int k = 1; k < o.ks; ++k) s += q[k * o.kst];
    return s;
}

// gval of the four values c..c+3 (c a multiple of 4): float4 loads of every split issued first, then added in split
// order like gval
constexpr int GV_MAXK = 8;
__device__ __forceinline__ float4 gval4(const GOut & o, int t, int c) {
    const float * q = o.p + (size_t) t * o.ts + c;
    if (o.ks > GV_MAXK) return make_float4(gval(o, t, c), gval(o, t, c + 1), gval(o, t, c + 2), gval(o, t, c + 3));
    float4 v[GV_MAXK];
#pragma unroll
    for (int k = 0; k < GV_MAXK; ++k)
        if (k < o.ks) v[k] = *(const float4 *) (q + k * o.kst);
    float4 s = v[0];
#pragma unroll
    for (int k = 1; k < GV_MAXK; ++k)
        if (k < o.ks) { s.x += v[k].x; s.y += v[k].y; s.z += v[k].z; s.w += v[k].w; }
    return s;
}

// ---- faie2fn.cu lines 2105-2114 ----
struct QW {            // a 2D (or stacked 3D) quantized weight resident on one device, in the tiled layout
    uint32_t type = 0;
    uint64_t rb = 0;   // bytes per GGUF row
    int rows = 0, cols = 0;
    int cv = 0, cb = 0, nch = 0, ntiles = 0;  // values per chunk, bytes per row of a unit, chunks per row, 16-row tiles
    int wpt = 1, ks = 1, tb = 1, nbuf = 0;    // launch plan; from the shape only, the same for every batch size
    uint8_t * d = nullptr;
    float * part = nullptr;                    // split-K partials [ks][MAXT][ntiles * 16] (the card's shared scratch)
    const uint8_t ** ptab = nullptr;           // routed experts, one-card mode: device table of NE expert addresses (d unused)
};

// ---- faie2fn.cu lines 2237-2323 ----
constexpr int TG_SMEM = 48 * 1024;         // dynamic shared memory per block (no opt-in, two blocks fit an SM)
constexpr int TG_PART = MAXT * 65536;      // floats of split-K scratch per card
static int nsm_g = 170;
static int g_tg_warps = 16;                // target warps per SM for one GEMV
static int g_ov_wpt = 0, g_ov_ks = 0, g_ov_tb = 0;  // benchmark overrides of the plan (0 = automatic)
static int g_tg_waves = 1;                // persistent GEMV grid: resident blocks x this (0 = one block per tile group)

// values per chunk: BF16 64 (128-byte rows for the register path), else the largest of 256/128/64/32 that is a whole
// number of blocks and divides the row
static int pick_cv(uint32_t type, int cols) {
    if (type == T_BF16) return cols % 64 ? 0 : 64;
    int qk, b;
    if (!type_info(type, qk, b) || qk == 1) return 0;
    for (int cv = 256; cv >= 32; cv >>= 1)
        if (cv % qk == 0 && cols % cv == 0) return cv;
    return 0;
}

static size_t tg_smem(const QW & w, int tb, int wpt, int nbuf) {
    return (size_t) tb * wpt * ((size_t) nbuf * 16 * w.cb + 2 * 16 * GW * 4) + 4 * grid_words(w.type);
}

// resident blocks per SM of a kernel at a launch shape (cached)
static int resident_blocks(const void * fn, int threads, size_t smem) {
    static std::map<std::tuple<const void *, int, size_t>, int> cache;
    const auto key = std::make_tuple(fn, threads, smem);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    int nb = 1;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, threads, smem) != cudaSuccess) nb = 1;
    return cache[key] = std::max(1, nb);
}

// Grid of tile groups (tb tiles; ks blocks each). Up to 3 GPU-fulls of groups: persistent, as many blocks as fit, so
// no partial last wave runs alone. Beyond that: one block per group, so blocks that finish early take the next group
// (a static split of many groups leaves the slowest block's extra group as the tail).
static dim3 tg_grid(const QW & w, const void * fn, size_t smem) {
    const int ngroups = (w.ntiles + w.tb - 1) / w.tb;
    const int fit = std::max(1, resident_blocks(fn, w.tb * w.wpt * 32, smem) * nsm_g / w.ks);
    return dim3(g_tg_waves && ngroups <= 3 * fit ? std::min(ngroups, fit) : ngroups, w.ks);
}

// Layout and launch plan of a rows x cols weight. S splits per tile (wpt warps in a block x ks blocks) bring the GEMV
// to about g_tg_warps warps per SM; a tile's splits stay in one block (no partials) while its warps fit the
// shared-memory budget. Depends on the shape and format only, never on the number of tokens.
static bool plan_qw(QW & w, uint32_t type, int rows, int cols) {
    w.type = type;
    w.rows = rows;
    w.cols = cols;
    w.rb = row_bytes(type, cols);
    w.cv = pick_cv(type, cols);
    if (!w.rb || !w.cv) return false;
    w.cb = (int) row_bytes(type, w.cv);
    w.nch = cols / w.cv;
    w.ntiles = (rows + 15) / 16;
    const bool bf = type == T_BF16;
    const int S = std::max(1, std::min(w.nch, (nsm_g * g_tg_warps + w.ntiles - 1) / w.ntiles));
    auto fit = [&](int nbuf) {
        int m = 8;
        while (m > 1 && tg_smem(w, 1, m, bf ? 0 : nbuf) > TG_SMEM) --m;
        return m;
    };
    for (int nbuf = 1; nbuf <= 2; ++nbuf) {
        const int wmax = fit(nbuf);
        w.ks = (S + wmax - 1) / wmax;
        w.wpt = S / w.ks;
        if (bf || (w.nch + S - 1) / S < 2 || nbuf == 2) break;
    }
    if (g_ov_wpt) w.wpt = std::min(std::min(g_ov_wpt, 8), w.nch);
    if (g_ov_ks) w.ks = std::max(1, std::min(g_ov_ks, w.nch / w.wpt));
    const int cpw = (w.nch + w.wpt * w.ks - 1) / (w.wpt * w.ks);
    w.nbuf = bf ? 0 : (cpw > 1 ? 2 : 1);
    if (w.nbuf == 2 && tg_smem(w, 1, w.wpt, 2) > TG_SMEM) w.nbuf = 1;
    w.tb = g_ov_tb ? g_ov_tb : std::max(1, 8 / w.wpt);
    w.tb = std::min(w.tb, std::max(1, 8 / w.wpt));
    while (w.tb > 1 && tg_smem(w, w.tb, w.wpt, w.nbuf) > TG_SMEM) --w.tb;
    if (tg_smem(w, w.tb, w.wpt, w.nbuf) > TG_SMEM) return false;
    return w.ks == 1 || (size_t) w.ks * MAXT * w.ntiles * 16 <= TG_PART;
}

static size_t tiled_bytes(const QW & w) { return (size_t) w.ntiles * w.nch * 16 * w.cb; }

// GGUF rows on the device (src) -> the tiled layout in w.d (current device, default stream)
static void repack(const QW & w, const uint8_t * src, bool hcperm = false) {
    const uint64_t nunits = (uint64_t) w.ntiles * w.nch;
    k_repack<<<(unsigned) ((nunits + 7) / 8), 256>>>(src, w.d, w.rows, w.rb, w.cb, w.nch, nunits, hcperm ? 1 : 0);
}

// ---- faie2fn.cu lines 2404-2451 ----
// ---------------------------------------------------------------------------------------------
// launchers

static bool g_pdl = true;    // launch kernels with programmatic stream serialization
static bool g_early = true;  // let GEMVs marked early run beside the kernel before them

template <typename... P, typename... A>
static void launch_pdl(void (*k)(P...), dim3 grid, int threads, size_t smem, cudaStream_t s, A... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(threads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = g_pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, k, ((P) args)...);
}

// the GEMV instantiation for nt tokens (one per token count, see k_tgemv)
template <typename K> static K by_nt(int nt, K k1, K k2, K k3, K k4, K k5, K k6, K k7, K k8) {
    const K ks[MAXT] = {k1, k2, k3, k4, k5, k6, k7, k8};
    return ks[std::min(std::max(nt, 1), MAXT) - 1];
}

template <uint32_t TY, int CV>
static void tgemv_t(const QW & w, const float * x, int xs, float * y, int ys, int nt, bool acc, cudaStream_t s, bool early) {
    if constexpr (CV % QT<TY>::qk == 0) {
        const size_t smem = tg_smem(w, w.tb, w.wpt, w.nbuf);
        auto k = by_nt<decltype(&k_tgemv<TY, CV, 1>)>(nt, k_tgemv<TY, CV, 1>, k_tgemv<TY, CV, 2>, k_tgemv<TY, CV, 3>, k_tgemv<TY, CV, 4>, k_tgemv<TY, CV, 5>,
                   k_tgemv<TY, CV, 6>, k_tgemv<TY, CV, 7>, k_tgemv<TY, CV, 8>);
        launch_pdl(k, tg_grid(w, (const void *) k, smem), w.tb * w.wpt * 32, smem, s, w.d, w.ntiles, w.nch, w.rows, w.wpt,
                   w.ks, w.nbuf, x, xs, y, ys, nt, acc ? 1 : 0, w.part, early ? 1 : 0);
    }
}

template <uint32_t TY>
static void tgemv_cv(const QW & w, const float * x, int xs, float * y, int ys, int nt, bool acc, cudaStream_t s, bool early) {
    switch (w.cv) {
        case 256: tgemv_t<TY, 256>(w, x, xs, y, ys, nt, acc, s, early); break;
        case 128: tgemv_t<TY, 128>(w, x, xs, y, ys, nt, acc, s, early); break;
        case 64:  tgemv_t<TY, 64>(w, x, xs, y, ys, nt, acc, s, early); break;
        case 32:  tgemv_t<TY, 32>(w, x, xs, y, ys, nt, acc, s, early); break;
        default: break;
    }
}

// ---- faie2fn.cu lines 2453-2490 ----
// y[t][r] (+)= W[r] . x[t] for t < nt (x and y token strides xs, ys). Returns the result as the consumer reads it:
// with fold, split-K partials are left for the consumer to add (no reduce kernel), otherwise y.
// early: x was complete before the previous kernel started (it was written two or more kernels back, and the previous
// kernel is not itself early), so this GEMV reads it without waiting and runs beside the previous kernel; it waits for
// the previous kernel only before it exits, so its completion still implies the previous kernel's.
static GOut gemv(const QW & w, const float * x, int xs, float * y, int ys, int nt, cudaStream_t s, bool acc = false,
                 bool fold = false, bool early = false) {
    early = early && g_early && g_pdl;
    switch (w.type) {
        case T_Q8_0:    tgemv_cv<T_Q8_0>(w, x, xs, y, ys, nt, acc, s, early); break;
        case T_Q3_K:    tgemv_cv<T_Q3_K>(w, x, xs, y, ys, nt, acc, s, early); break;  // FAIE-GLM
        case T_Q4_K:    tgemv_cv<T_Q4_K>(w, x, xs, y, ys, nt, acc, s, early); break;
        case T_Q5_K:    tgemv_cv<T_Q5_K>(w, x, xs, y, ys, nt, acc, s, early); break;
        case T_Q6_K:    tgemv_cv<T_Q6_K>(w, x, xs, y, ys, nt, acc, s, early); break;
        case T_IQ2_XXS: tgemv_cv<T_IQ2_XXS>(w, x, xs, y, ys, nt, acc, s, early); break;
        case T_IQ2_XS:  tgemv_cv<T_IQ2_XS>(w, x, xs, y, ys, nt, acc, s, early); break;
        case T_IQ2_S:   tgemv_cv<T_IQ2_S>(w, x, xs, y, ys, nt, acc, s, early); break;
        case T_IQ3_XXS: tgemv_cv<T_IQ3_XXS>(w, x, xs, y, ys, nt, acc, s, early); break;
        case T_IQ3_S:   tgemv_cv<T_IQ3_S>(w, x, xs, y, ys, nt, acc, s, early); break;
        case T_IQ4_NL:  tgemv_cv<T_IQ4_NL>(w, x, xs, y, ys, nt, acc, s, early); break;
        case T_IQ4_XS:  tgemv_cv<T_IQ4_XS>(w, x, xs, y, ys, nt, acc, s, early); break;
        case T_Q2_0:    tgemv_cv<T_Q2_0>(w, x, xs, y, ys, nt, acc, s, early); break;
        default: break;
    }
    if (w.ks > 1) {
        if (fold && !acc) return GOut{w.part, w.ks, w.ntiles * 16, (size_t) MAXT * w.ntiles * 16};
        launch_pdl(k_tg_reduce, dim3((w.rows + 255) / 256, nt), 256, 0, s, w.part, w.ks, w.ntiles * 16, w.rows, y, ys, acc ? 1 : 0);
    }
    return GOut{y, 1, ys, 0};
}
