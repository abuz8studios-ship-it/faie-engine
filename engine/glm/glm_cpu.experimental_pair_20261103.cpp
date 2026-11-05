// FAIE-GLM CPU lane: routed experts computed on the CPU, in place from the mapped GGUF (no copy to the GPU).
// The AVX-512 row dots are serve/packs/glm/cpu_expert.cpp's (gated 2026-11-01: rel L2 2.7e-7 Q3_K, 5.8e-7 Q4_K against
// fp64 on bit-exact dequant), with GLM's SwiGLU clamp (gate <= 10, up in [-10, 10]) added.
// Hand-off with the GPU: a job block in pinned host memory mapped into the GPU's address space. The GPU writes the
// FFN input, the routed experts and their weights, then releases seq_req; this lane computes the experts the GPU
// does not hold, writes y and releases seq_done; the GPU's combine kernel acquires seq_done before it reads y.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <immintrin.h>
#include <omp.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#include "glm_cpu.h"

static inline float half_at(const uint8_t* p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}

// one Q3_K row (n = 256 * nsb) . x
static float dot_q3k(const uint8_t* row, const float* x, int nsb) {
    __m512 acc = _mm512_setzero_ps();
    const __m256i three = _mm256_set1_epi8(3), four = _mm256_set1_epi8(4);
    for (int b = 0; b < nsb; b++) {
        const uint8_t* sb = row + (size_t)b * 110;
        const float d = half_at(sb + 108);
        uint32_t a0, a1, a2, s32[4];
        memcpy(&a0, sb + 96, 4);
        memcpy(&a1, sb + 100, 4);
        memcpy(&a2, sb + 104, 4);
        s32[0] = (a0 & 0x0F0F0F0F) | (((a2 >> 0) & 0x03030303) << 4);
        s32[1] = (a1 & 0x0F0F0F0F) | (((a2 >> 2) & 0x03030303) << 4);
        s32[2] = ((a0 >> 4) & 0x0F0F0F0F) | (((a2 >> 4) & 0x03030303) << 4);
        s32[3] = ((a1 >> 4) & 0x0F0F0F0F) | (((a2 >> 6) & 0x03030303) << 4);
        const int8_t* scl = (const int8_t*)s32;
        const __m256i hm = _mm256_loadu_si256((const __m256i*)sb);
        const float* xb = x + (size_t)b * 256;
        for (int j = 0; j < 2; j++) {
            const __m256i q8 = _mm256_loadu_si256((const __m256i*)(sb + 32 + j * 32));
            for (int k = 0; k < 4; k++) {
                __m256i two = _mm256_and_si256(_mm256_srli_epi16(q8, 2 * k), three);
                __mmask32 hi = _mm256_test_epi8_mask(hm, _mm256_set1_epi8((char)(1 << (j * 4 + k))));
                __m256i qv = _mm256_mask_sub_epi8(two, (__mmask32)~hi, two, four);
                const int seg = j * 128 + k * 32;
                __m512 lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(qv)));
                __m512 up = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(qv, 1)));
                acc = _mm512_fmadd_ps(_mm512_mul_ps(lo, _mm512_loadu_ps(xb + seg)),
                                      _mm512_set1_ps(d * (scl[seg / 16] - 32)), acc);
                acc = _mm512_fmadd_ps(_mm512_mul_ps(up, _mm512_loadu_ps(xb + seg + 16)),
                                      _mm512_set1_ps(d * (scl[seg / 16 + 1] - 32)), acc);
            }
        }
    }
    return _mm512_reduce_add_ps(acc);
}


// Interleave independent gate/up dots, retaining each accumulator's original operation order.
static void dot_q3k_pair(const uint8_t* gate, const uint8_t* up, const float* x, int nsb,
                         float& gout, float& uout) {
    __m512 ga = _mm512_setzero_ps(), ua = _mm512_setzero_ps();
    const __m256i three = _mm256_set1_epi8(3), four = _mm256_set1_epi8(4);
    for (int b=0;b<nsb;++b) {
        const uint8_t* blocks[2] = {gate+(size_t)b*110,up+(size_t)b*110};
        uint32_t scales[2][4]; float d[2];
        for(int t=0;t<2;++t) {
            const uint8_t* sb=blocks[t]; d[t]=half_at(sb+108);
            uint32_t a0,a1,a2;
            memcpy(&a0,sb+96,4);memcpy(&a1,sb+100,4);memcpy(&a2,sb+104,4);
            scales[t][0]=(a0&0x0F0F0F0F)|(((a2>>0)&0x03030303)<<4);
            scales[t][1]=(a1&0x0F0F0F0F)|(((a2>>2)&0x03030303)<<4);
            scales[t][2]=((a0>>4)&0x0F0F0F0F)|(((a2>>4)&0x03030303)<<4);
            scales[t][3]=((a1>>4)&0x0F0F0F0F)|(((a2>>6)&0x03030303)<<4);
        }
        const int8_t* gs=(const int8_t*)scales[0];const int8_t* us=(const int8_t*)scales[1];
        const __m256i gh=_mm256_loadu_si256((const __m256i*)blocks[0]);
        const __m256i uh=_mm256_loadu_si256((const __m256i*)blocks[1]);
        for(int j=0;j<2;++j) {
            const __m256i gq=_mm256_loadu_si256((const __m256i*)(blocks[0]+32+j*32));
            const __m256i uq=_mm256_loadu_si256((const __m256i*)(blocks[1]+32+j*32));
            for(int k=0;k<4;++k) {
                __m256i gt=_mm256_and_si256(_mm256_srli_epi16(gq,2*k),three);
                __m256i ut=_mm256_and_si256(_mm256_srli_epi16(uq,2*k),three);
                __m256i bit=_mm256_set1_epi8((char)(1<<(j*4+k)));
                __m256i gv=_mm256_mask_sub_epi8(gt,(__mmask32)~_mm256_test_epi8_mask(gh,bit),gt,four);
                __m256i uv=_mm256_mask_sub_epi8(ut,(__mmask32)~_mm256_test_epi8_mask(uh,bit),ut,four);
                const int seg=j*128+k*32;
                const __m512 xl=_mm512_loadu_ps(x+(size_t)b*256+seg);
                const __m512 xh=_mm512_loadu_ps(x+(size_t)b*256+seg+16);
                ga=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(gv))),xl),_mm512_set1_ps(d[0]*(gs[seg/16]-32)),ga);
                ga=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(gv,1))),xh),_mm512_set1_ps(d[0]*(gs[seg/16+1]-32)),ga);
                ua=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(uv))),xl),_mm512_set1_ps(d[1]*(us[seg/16]-32)),ua);
                ua=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(uv,1))),xh),_mm512_set1_ps(d[1]*(us[seg/16+1]-32)),ua);
            }
        }
    }
    gout=_mm512_reduce_add_ps(ga);uout=_mm512_reduce_add_ps(ua);
}

static void k4_scales_mins(const uint8_t* sc, uint8_t* scales, uint8_t* mins) {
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

// one Q4_K row . x ; xs = per-32 sums of x (for the min term)
static float dot_q4k(const uint8_t* row, const float* x, const float* xs, int nsb) {
    __m512 acc = _mm512_setzero_ps();
    float mterm = 0;
    const __m256i lo4 = _mm256_set1_epi8(0x0F);
    for (int b = 0; b < nsb; b++) {
        const uint8_t* sb = row + (size_t)b * 144;
        const float d = half_at(sb), dmin = half_at(sb + 2);
        uint8_t sc[8], mn[8];
        k4_scales_mins(sb + 4, sc, mn);
        const float* xb = x + (size_t)b * 256;
        for (int j = 0; j < 4; j++) {
            const __m256i q8 = _mm256_loadu_si256((const __m256i*)(sb + 16 + j * 32));
            const __m256i ql = _mm256_and_si256(q8, lo4), qh = _mm256_and_si256(_mm256_srli_epi16(q8, 4), lo4);
            const float s0 = d * sc[2 * j], s1 = d * sc[2 * j + 1];
            const float* x0 = xb + j * 64;
            acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(ql))),
                                                _mm512_loadu_ps(x0)), _mm512_set1_ps(s0), acc);
            acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(ql, 1))),
                                                _mm512_loadu_ps(x0 + 16)), _mm512_set1_ps(s0), acc);
            acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(qh))),
                                                _mm512_loadu_ps(x0 + 32)), _mm512_set1_ps(s1), acc);
            acc = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256(qh, 1))),
                                                _mm512_loadu_ps(x0 + 48)), _mm512_set1_ps(s1), acc);
            mterm += dmin * (mn[2 * j] * xs[b * 8 + 2 * j] + mn[2 * j + 1] * xs[b * 8 + 2 * j + 1]);
        }
    }
    return _mm512_reduce_add_ps(acc) - mterm;
}

static const int HID = 4096, FF = 2048;
static const size_t GE_SLOT = (size_t)FF * (HID / 256) * 110;  // Q3_K gate/up: 2048 rows x 16 blocks
static const size_t DE_SLOT = (size_t)HID * (FF / 256) * 144;  // Q4_K down: 4096 rows x 8 blocks

// y = sum over the listed experts e of w_e * down_e(silu(min(gate_e x, 10)) * clamp(up_e x, -10, 10))
void glm_cpu_experts(const GlmCpuLayer& L, const int* ex, const float* wt, int ne, const float* x, float* y, float* h) {
    if (ne == 0) {
        memset(y, 0, HID * sizeof(float));
        return;
    }
#pragma omp parallel for schedule(static)
    for (int r = 0; r < ne * FF; r++) {
        const int e = r / FF, i = r % FF;
        const float gv = fminf(dot_q3k(L.gate + (size_t)ex[e] * GE_SLOT + (size_t)i * 16 * 110, x, 16), 10.0f);
        const float uv = fminf(fmaxf(dot_q3k(L.up + (size_t)ex[e] * GE_SLOT + (size_t)i * 16 * 110, x, 16), -10.0f), 10.0f);
        h[r] = gv / (1.0f + expf(-gv)) * uv;
    }
    float hs[8 * (FF / 32)];
    for (int e = 0; e < ne; e++)
        for (int k = 0; k < FF / 32; k++) {
            float s = 0;
            for (int t = 0; t < 32; t++) s += h[(size_t)e * FF + k * 32 + t];
            hs[e * (FF / 32) + k] = s;
        }
#pragma omp parallel for schedule(static)
    for (int o = 0; o < HID; o++) {
        float acc = 0;
        for (int e = 0; e < ne; e++)
            acc += wt[e] * dot_q4k(L.down + (size_t)ex[e] * DE_SLOT + (size_t)o * 8 * 144, h + (size_t)e * FF,
                                   hs + e * (FF / 32), 8);
        y[o] = acc;
    }
}

// several rows at once (one forward's batch): pair p = r * 8 + k is row r's routed slot k when miss[r] bit k is set.
// Each distinct expert's weights are read once for all the pairs that route to it (gate/up rows and down rows stay in
// cache across the pairs). Per pair the arithmetic is glm_cpu_experts' (same dots, same order of the sum over slots),
// so a row's y is bit-identical to the one-row job. y[r] is written only for rows with a miss.
static int cpu_rows(const GlmCpuLayer& L, int nrows, const unsigned* miss, const int (*sel)[8], const float (*wt)[8],
                    const float* x, float* y, float* h) {
    int de[GLM_CPU_ROWS * 8], np[GLM_CPU_ROWS * 8], pp[GLM_CPU_ROWS * 8][GLM_CPU_ROWS * 8], nd = 0;
    for (int r = 0; r < nrows; r++)
        for (int k = 0; k < 8; k++)
            if (miss[r] & (1u << k)) {
                const int e = sel[r][k];
                int d = 0;
                while (d < nd && de[d] != e) d++;
                if (d == nd) { de[nd] = e; np[nd] = 0; nd++; }
                pp[d][np[d]++] = r * 8 + k;
            }
    if (!nd) return 0;
    const char* pair_env = getenv("G2_CPU_PAIR");
    const bool pair = pair_env && atoi(pair_env);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < nd * FF; t++) {
        const int d = t / FF, i = t % FF;
        const uint8_t* gr = L.gate + (size_t)de[d] * GE_SLOT + (size_t)i * 16 * 110;
        const uint8_t* ur = L.up + (size_t)de[d] * GE_SLOT + (size_t)i * 16 * 110;
        for (int q = 0; q < np[d]; q++) {
            const int p = pp[d][q];
            const float* xr = x + (size_t)(p / 8) * HID;
            float gate_dot, up_dot;
            if (pair) dot_q3k_pair(gr, ur, xr, 16, gate_dot, up_dot);
            else { gate_dot=dot_q3k(gr,xr,16); up_dot=dot_q3k(ur,xr,16); }
            const float gv = fminf(gate_dot, 10.0f);
            const float uv = fminf(fmaxf(up_dot, -10.0f), 10.0f);
            h[(size_t)p * FF + i] = gv / (1.0f + expf(-gv)) * uv;
        }
    }
    static float hs[GLM_CPU_ROWS * 8 * (FF / 32)];
    for (int d = 0; d < nd; d++)
        for (int q = 0; q < np[d]; q++) {
            const int p = pp[d][q];
            for (int k = 0; k < FF / 32; k++) {
                float s = 0;
                for (int t = 0; t < 32; t++) s += h[(size_t)p * FF + k * 32 + t];
                hs[p * (FF / 32) + k] = s;
            }
        }
#pragma omp parallel for schedule(static)
    for (int o = 0; o < HID; o++) {
        float part[GLM_CPU_ROWS * 8];
        for (int d = 0; d < nd; d++) {
            const uint8_t* dr = L.down + (size_t)de[d] * DE_SLOT + (size_t)o * 8 * 144;
            for (int q = 0; q < np[d]; q++) {
                const int p = pp[d][q];
                part[p] = dot_q4k(dr, h + (size_t)p * FF, hs + p * (FF / 32), 8);
            }
        }
        for (int r = 0; r < nrows; r++) {
            if (!miss[r]) continue;
            float acc = 0;
            for (int k = 0; k < 8; k++)
                if (miss[r] & (1u << k)) acc += wt[r][k] * part[r * 8 + k];
            y[(size_t)r * HID + o] = acc;
        }
    }
    return nd;
}

void glm_cpu_rows(const GlmCpuLayer& L, int nrows, const unsigned* miss, const int (*sel)[8], const float (*wt)[8],
                  const float* x, float* y, float* h) {
    cpu_rows(L, nrows, miss, sel, wt, x, y, h);
}

static std::atomic<long long> g_busy_ns{0}, g_experts{0}, g_jobs{0}, g_worst_ns{0};
void glm_cpu_worst(double* s) { *s = g_worst_ns.load() * 1e-9; }
void glm_cpu_stats(double* busy_s, long long* experts, long long* jobs) {
    *busy_s = g_busy_ns.load() * 1e-9;
    *experts = g_experts.load();
    *jobs = g_jobs.load();
}

// G2_PIN=1: OpenMP thread t of the lane -> its own physical core first (core t), then the cores' second SMT threads
// (thread t - ncores on core t - ncores), from the OS's core topology; each thread stays on its logical CPU
static void pin_threads() {
    const char* e = getenv("G2_PIN");
    if (!e || !atoi(e)) return;
    DWORD len = 0;
    GetLogicalProcessorInformation(nullptr, &len);
    std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> info(len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
    if (!GetLogicalProcessorInformation(info.data(), &len)) return;
    std::vector<std::vector<ULONG_PTR>> cores;   // per physical core: its logical CPUs' masks
    for (auto& x : info)
        if (x.Relationship == RelationProcessorCore) {
            cores.emplace_back();
            for (int b = 0; b < 64; b++)
                if (x.ProcessorMask & (1ull << b)) cores.back().push_back(1ull << b);
        }
    if (cores.empty()) return;
    const int nc = (int)cores.size();
#pragma omp parallel
    {
        const int t = omp_get_thread_num(), c = t % nc, k = t / nc;
        const auto& m = cores[c];
        SetThreadAffinityMask(GetCurrentThread(), m[k % m.size()]);
    }
}

// The lane: spins on the job's request counter, computes the experts the GPU marked missing, publishes y.
void glm_cpu_lane(GlmCpuJob* job, const GlmCpuLayer* layers, std::atomic<bool>* quit, int threads) {
    omp_set_num_threads(threads);
    pin_threads();
    static float hbuf[GLM_CPU_ROWS * 8 * FF];
    unsigned last = job->seq_done;
    while (!quit->load(std::memory_order_relaxed)) {
        const unsigned req = *(volatile unsigned*)&job->seq_req;
        if (req == last) {
            _mm_pause();
            continue;
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const int nr = job->nrows < 1 ? 1 : (job->nrows > GLM_CPU_ROWS ? GLM_CPU_ROWS : job->nrows);
        const auto t0 = std::chrono::steady_clock::now();
        const int ne = cpu_rows(layers[job->layer], nr, (const unsigned*)job->miss, (const int (*)[8])job->sel,
                                (const float (*)[8])job->w, (const float*)job->h, (float*)job->y, hbuf);
        const long long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        g_busy_ns += ns;
        if (ns > g_worst_ns) g_worst_ns = ns;
        g_experts += ne;
        ++g_jobs;
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile unsigned*)&job->seq_done = req;
        last = req;
    }
}
