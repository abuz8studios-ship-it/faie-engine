// FAIE-GLM cold-expert path: compute routed experts on the CPU, in place from the mapped GGUF
// (no copy to the GPU). AVX-512 GEMV with fp32 activations; weights decoded in registers.
//   cpu_expert.exe gate            -> 3 GEMVs vs fp64 reference from faie_deq.h (bit-exact dequant)
//   cpu_expert.exe bench [reps]    -> token-shaped pass: 42 MoE layers x 8 experts, real bytes, ms + GB/s
// Build: build_cpu_expert.ps1
#include <immintrin.h>
#include <omp.h>
#include <chrono>
#include <cmath>
#include <random>
#include "faie_deq.h"
#include "faie_glm_loader.h"

static const int HID = 4096, FF = 2048;
static const size_t GE_SLOT = (size_t)FF * (HID / 256) * 110;  // Q3_K gate/up: 2048 rows x 16 sblocks
static const size_t DE_SLOT = (size_t)HID * (FF / 256) * 144;  // Q4_K down: 4096 rows x 8 sblocks

static inline float half_at(const uint8_t* p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return fg_half_to_float(h);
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

// one Q4_K row . x ; xs = per-32 sums of x (for the min term)
static float dot_q4k(const uint8_t* row, const float* x, const float* xs, int nsb) {
    __m512 acc = _mm512_setzero_ps();
    float mterm = 0;
    const __m256i lo4 = _mm256_set1_epi8(0x0F);
    for (int b = 0; b < nsb; b++) {
        const uint8_t* sb = row + (size_t)b * 144;
        const float d = half_at(sb), dmin = half_at(sb + 2);
        uint8_t sc[8], mn[8];
        fg_k4_sm(sb + 4, sc, mn);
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

// ne experts of one layer for one token: y = sum_e w_e * down_e( silu(gate_e x) * up_e x )
// (SwiGLU without GLM's clamp here: the gate tests the GEMVs; the clamp is one line in the engine)
static void layer_experts(const uint8_t* G, const uint8_t* U, const uint8_t* D, const int* ex, const float* wt, int ne,
                          const float* x, float* y, float* h /* ne*FF */) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < ne * FF; r++) {
        int e = r / FF, i = r % FF;
        const uint8_t* g = G + (size_t)ex[e] * GE_SLOT + (size_t)i * 16 * 110;
        const uint8_t* u = U + (size_t)ex[e] * GE_SLOT + (size_t)i * 16 * 110;
        float gv = dot_q3k(g, x, 16), uv = dot_q3k(u, x, 16);
        h[r] = gv / (1.0f + expf(-gv)) * uv;
    }
    std::vector<float> hs((size_t)ne * FF / 32);
    for (int e = 0; e < ne; e++)
        for (int k = 0; k < FF / 32; k++) {
            float s = 0;
            for (int t = 0; t < 32; t++) s += h[(size_t)e * FF + k * 32 + t];
            hs[(size_t)e * (FF / 32) + k] = s;
        }
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < HID; o++) {
        float acc = 0;
        for (int e = 0; e < ne; e++)
            acc += wt[e] * dot_q4k(D + (size_t)ex[e] * DE_SLOT + (size_t)o * 8 * 144, h + (size_t)e * FF,
                                   hs.data() + (size_t)e * (FF / 32), 8);
        y[o] = acc;
    }
}

static FgModel M;
static const uint8_t* T(const char* fmt, int il) {
    char nm[128];
    snprintf(nm, sizeof nm, fmt, il);
    const FgTensor* t = M.find(nm);
    if (!t) { printf("missing %s\n", nm); exit(1); }
    return M.bytes(t);
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "gate";
    std::vector<std::string> sh;
    for (int i = 1; i <= 4; i++) {
        char p[256];
        snprintf(p, sizeof p, "E:\\ABU\\MODELS\\llm\\glm-5.3-flash-uncensored\\Q3_K_M_fixed\\"
                              "GLM-5.3-Flash-Uncensored-Q3_K_M-0000%d-of-00004.gguf", i);
        sh.push_back(p);
    }
    if (!M.open(sh)) return 1;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(HID);
    for (auto& v : x) v = nd(rng);

    if (mode == "gate") {
        // layer 19, expert 37: gate/up (Q3_K 2048x4096) and down (Q4_K 4096x2048) vs fp64 on dequantized weights
        int il = 19, e = 37;
        const uint8_t* g = T("blk.%d.ffn_gate_exps.weight", il) + (size_t)e * GE_SLOT;
        const uint8_t* d = T("blk.%d.ffn_down_exps.weight", il) + (size_t)e * DE_SLOT;
        std::vector<float> W((size_t)FF * HID), Wd((size_t)HID * FF);
        fg_deq_q3_k(g, W.data(), W.size());
        fg_deq_q4_k(d, Wd.data(), Wd.size());
        double worst = 0, n2 = 0, e2 = 0;
        std::vector<float> h(FF);
        for (int i = 0; i < FF; i++) {
            double ref = 0;
            for (int c = 0; c < HID; c++) ref += (double)W[(size_t)i * HID + c] * x[c];
            float got = dot_q3k(g + (size_t)i * 16 * 110, x.data(), 16);
            worst = fmax(worst, fabs(got - ref));
            n2 += ref * ref;
            e2 += (got - ref) * (got - ref);
            h[i] = (float)ref;
        }
        printf("Q3_K gate GEMV: rel L2 err %.3e  max abs %.3e\n", sqrt(e2 / n2), worst);
        std::vector<float> hs(FF / 32);
        for (int k = 0; k < FF / 32; k++) {
            float s = 0;
            for (int t = 0; t < 32; t++) s += h[k * 32 + t];
            hs[k] = s;
        }
        worst = n2 = e2 = 0;
        for (int o = 0; o < HID; o++) {
            double ref = 0;
            for (int c = 0; c < FF; c++) ref += (double)Wd[(size_t)o * FF + c] * h[c];
            float got = dot_q4k(d + (size_t)o * 8 * 144, h.data(), hs.data(), 8);
            worst = fmax(worst, fabs(got - ref));
            n2 += ref * ref;
            e2 += (got - ref) * (got - ref);
        }
        printf("Q4_K down GEMV: rel L2 err %.3e  max abs %.3e\n", sqrt(e2 / n2), worst);
        return 0;
    }

    int reps = argc > 2 ? atoi(argv[2]) : 5, ne = argc > 3 ? atoi(argv[3]) : 8;
    std::vector<const uint8_t*> G(45), U(45), D(45);
    for (int il = 3; il < 45; il++) {
        G[il] = T("blk.%d.ffn_gate_exps.weight", il);
        U[il] = T("blk.%d.ffn_up_exps.weight", il);
        D[il] = T("blk.%d.ffn_down_exps.weight", il);
    }
    std::vector<int> picks(45 * 8);
    for (auto& p : picks) p = rng() % 288;
    std::vector<float> wt(8, 0.3125f), y(HID), h((size_t)8 * FF);
    printf("threads %d, experts/layer %d\n", omp_get_max_threads(), ne);
    for (int r = 0; r < reps; r++) {
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int il = 3; il < 45; il++)
            layer_experts(G[il], U[il], D[il], &picks[il * 8], wt.data(), ne, x.data(), y.data(), h.data());
        double s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        double bytes = 42.0 * ne * (2 * GE_SLOT + DE_SLOT);
        printf("pass %d: %.1f ms/token (%.2f ms/layer)  %.1f GB/s  (%.2f GB)\n", r, s * 1e3, s * 1e3 / 42,
               bytes / s / 1e9, bytes / 1e9);
    }
    return 0;
}
