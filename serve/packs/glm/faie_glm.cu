#include <algorithm>
// faie_glm v0: native GLM-5.3 decode engine (single binary, no python).
// Verbatim-include assembly: every kernel below passed its own measured
// gate (CUDA-1..6b, deq, indexer). v0 strategy: mmap quants + QK-native
// projections, fused weights dequantized once and pinned on GPU, routed
// experts packed per step, full-prefix prefill per step (KDA-carry and
// MLA-cache arrive in v0.1 as pure speed opts). CLI: ids in, ids out.
//
// Layer rule (upstream config.json text_config, probed 2026-10-31):
//   MLA iff il % 4 == 3 (11 layers); dense iff il < 3; else KDA+MoE.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <vector>

struct FgT {
    double route_cpu = 0, pack_memcpy = 0, pack_h2d = 0, indexer = 0, moe_gpu = 0;
    double attn = 0, dense = 0, dec = 0;
    double mhc = 0, qk = 0;
    double kconv = 0, kelem = 0, kstep = 0, ksum = 0, kmla = 0;
    double mh1 = 0, mx1 = 0, mh2 = 0, mx2 = 0, mxa = 0;
};
static FgT fg_t;
static bool fg_timed = false;
static FILE* fg_rlog = nullptr;  // FG_ROUTE_LOG: routed expert ids per token per layer
static int fg_il = -1, fg_rpos0 = 0;
static char fg_rphase = 'p';
static std::vector<std::chrono::steady_clock::time_point> fg_stack;
#define FG_TIC()                                                                              \
    do {                                                                                              \
        if (fg_timed) cudaDeviceSynchronize();                                                        \
        fg_stack.push_back(std::chrono::steady_clock::now());                                         \
    } while (0)
#define FG_TOC(acc)                                                                              \
    do {                                                                                         \
        if (fg_timed) {                                                                          \
            cudaDeviceSynchronize();                                                             \
            fg_t.acc +=                                                                           \
                std::chrono::duration<double>(std::chrono::steady_clock::now() - fg_stack.back()) \
                    .count();                                                                    \
            fg_stack.pop_back();                                                                 \
        } else if (!fg_stack.empty()) fg_stack.pop_back();                                        \
    } while (0)

#include "faie_glm_loader.h"
#include "faie_deq.h"
#include "faie_indexer.h"

// ---- verbatim proven kernels (mains + helpers renamed, macros scoped) ----
#define read_npy bk_read_npy
#define read_bin bk_read_bin
#define CUalloc bk_CUalloc
#define qk_call bk_qk_call
#define main bk_disabled_main
#include "block_kda_cuda.cu"
#undef read_npy
#undef read_bin
#undef CUalloc
#undef qk_call
#undef main
#undef NH
#undef HD
#undef DD
#undef QD
#undef NS
#undef MD
#undef ITERS
#undef H2D
#undef CU

#define read_npy ck_read_npy
#define read_npy_i32 ck_read_npy_i32
#define read_bin ck_read_bin
#define CUalloc ck_CUalloc
#define qk_call ck_qk_call
#define main ck_disabled_main
#include "block_mla_cuda.cu"
#undef read_npy
#undef read_npy_i32
#undef read_bin
#undef CUalloc
#undef qk_call
#undef main
#undef NH
#undef HD
#undef DD
#undef QD
#undef NS
#undef SMAX
#undef MID
#undef TOPK
#undef ITERS
#undef H2D

#define read_npy dk_read_npy
#define main dk_disabled_main
#include "dec_cuda.cu"
#undef read_npy
#undef main
#undef NS
#undef DD
#undef VV

#define read_npy ek_read_npy
#define read_bin ek_read_bin
#define CUalloc ek_CUalloc
#define qk_call ek_qk_call
#define main ek_disabled_main
#include "kda_decode.cu"
#undef read_npy
#undef read_bin
#undef CUalloc
#undef qk_call
#undef main
#undef NH
#undef HD
#undef DD
#undef QD

#define FNH 64
#define FNHD_KDA 128
#define FNHD_MLA 256
#define FND 4096
#define FNNS 4

// ---- weight cache (host fp32 + GPU mirrors + mmap raw) ----
struct FgGpuBuf {
    void* d = nullptr;
    size_t n4 = 0;  // float count (x4 = bytes) for fp32; bytes for raw
    bool raw = false;
};

static FgGpuBuf fg_push_f32(const float* h, size_t n) {
    FgGpuBuf b;
    b.n4 = n;
    cudaMalloc(&b.d, n * 4);
    cudaMemcpy(b.d, h, n * 4, cudaMemcpyHostToDevice);
    return b;
}

static FgGpuBuf fg_push_raw(const uint8_t* h, size_t nbytes) {
    FgGpuBuf b;
    b.n4 = nbytes;
    b.raw = true;
    cudaMalloc(&b.d, nbytes);
    cudaMemcpy(b.d, h, nbytes, cudaMemcpyHostToDevice);
    return b;
}

struct FgLayer {
    bool mla = false, moe = true;
    // mHC + norms (fp32 host + gpu)
    std::vector<float> afn_h, abase_h, ascale_h, ffn_h, fbase_h, fscale_h, anorm_h, fnorm_h;
    FgGpuBuf afn, abase, ascale, ffn, fbase, fscale, anorm, fnorm;
    // KDA
    int DTq = 11, DTk = 11, DTv = 12, DTb = 8, DTfa = 8, DTfb = 8, DTga = 8, DTgb = 8;
    FgGpuBuf qW, kW, vW, betaW, faW, fbW, gaW, gbW;
    std::vector<float> conv_h, A_h, dt_h, onorm_h, oproj_h;
    FgGpuBuf conv, fA, fdt, onorm, oproj;
    // MLA
    int DTqa = 11, DTqb = 11, DTkva = 11;
    FgGpuBuf qaW, qbW, kvaW;
    std::vector<float> qan_h, kan_h, kb_h, vb_h, ao_h;
    FgGpuBuf qan, kan, kb, vb, ao;
    std::vector<float> wqb_h, wk_h, knw_h, knb_h, gate_h, proj_h, ape_h;  // indexer host
    // MoE
    std::vector<float> inp_h, bias_h, gs_h, us_h, ds_h;
    FgGpuBuf gs, us, ds, inp, bias;
    const uint8_t *ge_raw = nullptr, *ue_raw = nullptr, *de_raw = nullptr;  // mmap refs
    int DTge = 11, DTue = 11, DTde = 12;
    // dense
    std::vector<float> dg_h, du_h, dd_h;
    FgGpuBuf dg, du, dd;
};

static size_t fg_raw_size(const FgTensor* t) {
    if (t->dt == 0) return t->n * 4;
    if (t->dt == 1) return t->n * 2;
    if (t->dt == 8) return t->n / 32 * 34;
    if (t->dt == 11) return t->n / 256 * 110;
    if (t->dt == 12) return t->n / 256 * 144;
    if (t->dt == 13) return t->n / 256 * 176;
    if (t->dt == 14) return t->n / 256 * 210;
    return 0;
}

// dequant tensor from mmap -> host fp32 (any DT)
static std::vector<float> fg_pull(const FgModel& m, const char* name) {
    const FgTensor* t = m.find(name);
    if (!t) {
        printf("missing tensor %s\n", name);
        exit(1);
    }
    std::vector<float> out(t->n);
    fg_deq(m.bytes(t), out.data(), t->n, t->dt);
    return out;
}

static const uint8_t* fg_rawptr(const FgModel& m, const char* name, int* dt) {
    const FgTensor* t = m.find(name);
    if (!t) {
        printf("missing tensor %s\n", name);
        exit(1);
    }
    if (dt) *dt = t->dt;
    return m.bytes(t);
}

static FgLayer fg_load_layer(const FgModel& m, int il) {
    char P[32];
    snprintf(P, sizeof P, "blk.%d.", il);
    auto nm = [&](const char* s) { return std::string(P) + s; };
    FgLayer L;
    L.mla = (il % 4 == 3);
    L.moe = (il >= 3);
    L.afn_h = fg_pull(m, nm("hc_attn_fn.weight").c_str());
    L.abase_h = fg_pull(m, nm("hc_attn_base.weight").c_str());
    L.ascale_h = fg_pull(m, nm("hc_attn_scale.weight").c_str());
    L.ffn_h = fg_pull(m, nm("hc_ffn_fn.weight").c_str());
    L.fbase_h = fg_pull(m, nm("hc_ffn_base.weight").c_str());
    L.fscale_h = fg_pull(m, nm("hc_ffn_scale.weight").c_str());
    L.anorm_h = fg_pull(m, nm("attn_norm.weight").c_str());
    L.fnorm_h = fg_pull(m, nm("ffn_norm.weight").c_str());
    L.afn = fg_push_f32(L.afn_h.data(), L.afn_h.size());
    L.abase = fg_push_f32(L.abase_h.data(), L.abase_h.size());
    L.ascale = fg_push_f32(L.ascale_h.data(), L.ascale_h.size());
    L.ffn = fg_push_f32(L.ffn_h.data(), L.ffn_h.size());
    L.fbase = fg_push_f32(L.fbase_h.data(), L.fbase_h.size());
    L.fscale = fg_push_f32(L.fscale_h.data(), L.fscale_h.size());
    L.anorm = fg_push_f32(L.anorm_h.data(), L.anorm_h.size());
    L.fnorm = fg_push_f32(L.fnorm_h.data(), L.fnorm_h.size());
    if (!L.mla) {
        const FgTensor* tq = m.find(nm("attn_q.weight"));
        const FgTensor* tk = m.find(nm("attn_k.weight"));
        const FgTensor* tv = m.find(nm("attn_v.weight"));
        const FgTensor* tb = m.find(nm("ssm_beta.weight"));
        const FgTensor* tfa = m.find(nm("ssm_f_a.weight"));
        const FgTensor* tfb = m.find(nm("ssm_f_b.weight"));
        const FgTensor* tga = m.find(nm("ssm_g_a.weight"));
        const FgTensor* tgb = m.find(nm("ssm_g_b.weight"));
        L.DTq = tq->dt;
        L.DTk = tk->dt;
        L.DTv = tv->dt;
        L.DTb = tb->dt;
        L.DTfa = tfa->dt;
        L.DTfb = tfb->dt;
        L.DTga = tga->dt;
        L.DTgb = tgb->dt;
        L.qW = fg_push_raw(m.bytes(tq), fg_raw_size(tq));
        L.kW = fg_push_raw(m.bytes(tk), fg_raw_size(tk));
        L.vW = fg_push_raw(m.bytes(tv), fg_raw_size(tv));
        L.betaW = fg_push_raw(m.bytes(tb), fg_raw_size(tb));
        L.faW = fg_push_raw(m.bytes(tfa), fg_raw_size(tfa));
        L.fbW = fg_push_raw(m.bytes(tfb), fg_raw_size(tfb));
        L.gaW = fg_push_raw(m.bytes(tga), fg_raw_size(tga));
        L.gbW = fg_push_raw(m.bytes(tgb), fg_raw_size(tgb));
        // conv (8192,1,4) -> (8192,4)
        {
            std::vector<float> cqw = fg_pull(m, nm("ssm_conv1d_q.weight").c_str());
            std::vector<float> ckw = fg_pull(m, nm("ssm_conv1d_k.weight").c_str());
            std::vector<float> cvw = fg_pull(m, nm("ssm_conv1d_v.weight").c_str());
            L.conv_h.resize(3 * 8192 * 4);
            memcpy(&L.conv_h[0], cqw.data(), 8192 * 4 * 4);
            memcpy(&L.conv_h[8192 * 4], ckw.data(), 8192 * 4 * 4);
            memcpy(&L.conv_h[2 * 8192 * 4], cvw.data(), 8192 * 4 * 4);
        }
        L.A_h = fg_pull(m, nm("ssm_a").c_str());
        L.dt_h = fg_pull(m, nm("ssm_dt.bias").c_str());
        L.onorm_h = fg_pull(m, nm("ssm_norm.weight").c_str());
        L.oproj_h = fg_pull(m, nm("attn_output.weight").c_str());
        L.conv = fg_push_f32(L.conv_h.data(), L.conv_h.size());
        L.fA = fg_push_f32(L.A_h.data(), L.A_h.size());
        L.fdt = fg_push_f32(L.dt_h.data(), L.dt_h.size());
        L.onorm = fg_push_f32(L.onorm_h.data(), L.onorm_h.size());
        {
            // transpose oproj (4096,8192) -> (64,4096,128) for coalesced reads, no atomics
            std::vector<float> oT(L.oproj_h.size());
            for (int h = 0; h < 64; h++)
                for (int c = 0; c < 4096; c++)
                    for (int rr = 0; rr < 128; rr++)
                        oT[((size_t)h * 4096 + c) * 128 + rr] =
                            L.oproj_h[(size_t)c * 8192 + h * 128 + rr];
            L.oproj = fg_push_f32(oT.data(), oT.size());
        }
    } else {
        const FgTensor* tqa = m.find(nm("attn_q_a.weight"));
        const FgTensor* tqb = m.find(nm("attn_q_b.weight"));
        const FgTensor* tkva = m.find(nm("attn_kv_a_mqa.weight"));
        L.DTqa = tqa->dt;
        L.DTqb = tqb->dt;
        L.DTkva = tkva->dt;
        L.qaW = fg_push_raw(m.bytes(tqa), fg_raw_size(tqa));
        L.qbW = fg_push_raw(m.bytes(tqb), fg_raw_size(tqb));
        L.kvaW = fg_push_raw(m.bytes(tkva), fg_raw_size(tkva));
        L.qan_h = fg_pull(m, nm("attn_q_a_norm.weight").c_str());
        L.kan_h = fg_pull(m, nm("attn_kv_a_norm.weight").c_str());
        L.kb_h = fg_pull(m, nm("attn_k_b.weight").c_str());
        L.vb_h = fg_pull(m, nm("attn_v_b.weight").c_str());
        L.ao_h = fg_pull(m, nm("attn_output.weight").c_str());
        L.qan = fg_push_f32(L.qan_h.data(), L.qan_h.size());
        L.kan = fg_push_f32(L.kan_h.data(), L.kan_h.size());
        L.kb = fg_push_f32(L.kb_h.data(), L.kb_h.size());
        L.vb = fg_push_f32(L.vb_h.data(), L.vb_h.size());
        L.ao = fg_push_f32(L.ao_h.data(), L.ao_h.size());
        L.wqb_h = fg_pull(m, nm("indexer.attn_q_b.weight").c_str());
        L.wk_h = fg_pull(m, nm("indexer.attn_k.weight").c_str());
        L.knw_h = fg_pull(m, nm("indexer.k_norm.weight").c_str());
        L.knb_h = fg_pull(m, nm("indexer.k_norm.bias").c_str());
        L.gate_h = fg_pull(m, nm("indexer_compressor_gate.weight").c_str());
        L.proj_h = fg_pull(m, nm("indexer.proj.weight").c_str());
        L.ape_h = fg_pull(m, nm("indexer_compressor_ape.weight").c_str());
    }
    if (!L.moe) {
        L.dg_h = fg_pull(m, nm("ffn_gate.weight").c_str());
        L.du_h = fg_pull(m, nm("ffn_up.weight").c_str());
        L.dd_h = fg_pull(m, nm("ffn_down.weight").c_str());
        L.dg = fg_push_f32(L.dg_h.data(), L.dg_h.size());
        L.du = fg_push_f32(L.du_h.data(), L.du_h.size());
        L.dd = fg_push_f32(L.dd_h.data(), L.dd_h.size());
    } else {
        L.inp_h = fg_pull(m, nm("ffn_gate_inp.weight").c_str());
        L.bias_h = fg_pull(m, nm("exp_probs_b.bias").c_str());
        L.gs_h = fg_pull(m, nm("ffn_gate_shexp.weight").c_str());
        L.us_h = fg_pull(m, nm("ffn_up_shexp.weight").c_str());
        L.ds_h = fg_pull(m, nm("ffn_down_shexp.weight").c_str());
        L.gs = fg_push_f32(L.gs_h.data(), L.gs_h.size());
        L.us = fg_push_f32(L.us_h.data(), L.us_h.size());
        L.ds = fg_push_f32(L.ds_h.data(), L.ds_h.size());
        L.inp = fg_push_f32(L.inp_h.data(), L.inp_h.size());
        L.bias = fg_push_f32(L.bias_h.data(), L.bias_h.size());
        const FgTensor* tge = m.find(nm("ffn_gate_exps.weight"));
        const FgTensor* tue = m.find(nm("ffn_up_exps.weight"));
        const FgTensor* tde = m.find(nm("ffn_down_exps.weight"));
        L.DTge = tge->dt;
        L.DTue = tue->dt;
        L.DTde = tde->dt;
        L.ge_raw = m.bytes(tge);
        L.ue_raw = m.bytes(tue);
        L.de_raw = m.bytes(tde);
    }
    return L;
}

// per-step GPU workspace (sized by S)
struct FgWs {
    float *post = nullptr, *comb = nullptr, *col = nullptr, *h = nullptr;
    float *P = nullptr, *braw = nullptr, *fa = nullptr, *fbo = nullptr, *gao = nullptr, *gbo = nullptr;
    float *qn = nullptr, *kn = nullptr, *vv = nullptr, *bet = nullptr, *gfin = nullptr;
    float *ko = nullptr, *state = nullptr, *st2 = nullptr;
    float *qar = nullptr, *qrn = nullptr, *qq = nullptr, *kvar = nullptr, *kvn = nullptr;
    float *kk = nullptr, *v2 = nullptr, *O = nullptr, *ao2 = nullptr;
    int32_t* sel = nullptr;
    float *h2 = nullptr, *dH = nullptr, *dout = nullptr, *mo = nullptr, *tw = nullptr, *out = nullptr;
    float* mop = nullptr;
    float* kpart = nullptr;
    float *moh = nullptr, *mohs = nullptr;
    int32_t* msl = nullptr;
    float *sco = nullptr;
    uint8_t *GE = nullptr, *UE = nullptr, *DE = nullptr;
    uint8_t *Pge_h = nullptr, *Pue_h = nullptr, *Pde_h = nullptr;
};

static void fg_ws_alloc(FgWs& w, int S, int KSEL) {
    auto A = [&](size_t n) {
        void* p = nullptr;
        cudaMalloc(&p, n * 4);
        return (float*)p;
    };
    w.post = A(S * FNNS);
    w.comb = A(S * FNNS * FNNS);
    w.col = A(S * FND);
    w.h = A(S * FND);
    w.P = A(S * 3 * 8192);
    w.braw = A(S * FNH);
    w.fa = A(S * 128);
    w.fbo = A(S * 8192);
    w.gao = A(S * 128);
    w.gbo = A(S * 8192);
    w.qn = A(S * 8192);
    w.kn = A(S * 8192);
    w.vv = A(S * 8192);
    w.bet = A(S * FNH);
    w.gfin = A(S * 8192);
    w.ko = A(S * FND);
    w.state = A(FNH * FNHD_KDA * FNHD_KDA);
    w.st2 = A(S * FNNS * FND);
    w.qar = A(S * 1536);
    w.qrn = A(S * 1536);
    w.qq = A(S * 16384);
    w.kvar = A(S * 512);
    w.kvn = A(S * 512);
    w.kk = A(FNH * S * FNHD_MLA);
    w.v2 = A(FNH * S * FNHD_MLA);
    w.O = A(FNH * S * FNHD_MLA);
    w.ao2 = A(S * FND);
    cudaMalloc((void**)&w.sel, (size_t)S * KSEL * 4);
    w.h2 = A(S * FND);
    w.dH = A(S * 12288);
    w.dout = A(S * FND);
    w.mo = A(S * FND);
    w.mop = A(S * 9 * FND);
    w.kpart = A(64 * 4096);
    w.moh = A(S * 8 * 2048);
    w.mohs = A(S * 2048);
    cudaMalloc((void**)&w.msl, (size_t)S * 8 * 4);
    w.tw = A(S * 8);
    w.sco = A(S * 288);
    w.out = A(S * FNNS * FND);
    cudaMalloc((void**)&w.GE, (size_t)S * 8 * 2048 * 16 * 110);
    cudaMalloc((void**)&w.UE, (size_t)S * 8 * 2048 * 16 * 110);
    cudaMalloc((void**)&w.DE, (size_t)S * 8 * 4096 * 8 * 144);
    cudaMallocHost((void**)&w.Pge_h, (size_t)S * 8 * 2048 * 16 * 110);
    cudaMallocHost((void**)&w.Pue_h, (size_t)S * 8 * 2048 * 16 * 110);
    cudaMallocHost((void**)&w.Pde_h, (size_t)S * 8 * 4096 * 8 * 144);
}

static void fg_ws_free(FgWs& w) {
    float* ps[] = {w.post, w.comb, w.col, w.h, w.P, w.braw, w.fa, w.fbo,
                   w.gao, w.gbo, w.qn, w.kn, w.vv, w.bet, w.gfin, w.ko,
                   w.state, w.st2, w.qar, w.qrn, w.qq, w.kvar, w.kvn, w.kk,
                   w.v2, w.O, w.ao2, w.h2, w.dH, w.dout, w.mo, w.mop, w.moh, w.mohs, w.tw, w.sco, w.out, w.kpart};
    for (auto p : ps) cudaFree(p);
    cudaFree(w.sel);
    cudaFree(w.msl);
    cudaFree(w.GE);
    cudaFree(w.UE);
    cudaFree(w.DE);
    cudaFreeHost(w.Pge_h);
    cudaFreeHost(w.Pue_h);
    cudaFreeHost(w.Pde_h);
    memset(&w, 0, sizeof w);
}

static void fg_qk_b(const uint8_t* W, const float* x, float* y, int M, int N, int DT) {
    int SB = (DT == 8) ? 34 : (DT == 12) ? 144 : (DT == 13) ? 176 : 110;
    int SE = (DT == 8) ? 32 : 256;
    b_qk_gemv<<<(M + 255) / 256, 256>>>((const uint8_t*)W, x, y, M, N / SE, SB, SE, DT);
}

static void fg_qk_c(const uint8_t* W, const float* x, float* y, int M, int N, int DT) {
    int SB = (DT == 12) ? 144 : 110;
    c_qk_gemv<<<(M + 255) / 256, 256>>>((const uint8_t*)W, x, y, M, N / 256, SB, DT);
}

// GPU route GEMV + sigmoid (288 experts); top-8 stays on CPU (288 elems)
__global__ void fg_route_gemv(const float* __restrict__ inp, const float* __restrict__ h,
                              float* __restrict__ sc, int S) {
    int s = blockIdx.x, e = threadIdx.x;
    if (s >= S || e >= 288) return;
    float acc = 0;
    for (int j = 0; j < 4096; j++) acc += h[(size_t)s * 4096 + j] * inp[(size_t)e * 4096 + j];
    sc[(size_t)s * 288 + e] = 1.0f / (1.0f + expf(-acc));
}

#define FGSMAX 160
struct FgCache {
    float *kda_state = nullptr, *kda_hist = nullptr;
    float *mla_k = nullptr, *mla_v = nullptr;
    std::vector<float> keys, gsc;
    int mla_len = 0;
};
static void fg_cache_alloc(const FgLayer& L, FgCache& C) {
    if (!L.mla) {
        cudaMalloc((void**)&C.kda_state, (size_t)64 * 128 * 128 * 4);
        cudaMalloc((void**)&C.kda_hist, (size_t)3 * 8192 * 3 * 4);
    } else {
        cudaMalloc((void**)&C.mla_k, (size_t)64 * FGSMAX * 256 * 4);
        cudaMalloc((void**)&C.mla_v, (size_t)64 * FGSMAX * 256 * 4);
        C.keys.assign((size_t)FGSMAX * 128, 0);
        C.gsc.assign((size_t)FGSMAX * 128, 0);
    }
}
static void fg_cache_reset(const FgLayer& L, FgCache& C) {
    if (!L.mla) {
        cudaMemset(C.kda_state, 0, (size_t)64 * 128 * 128 * 4);
        cudaMemset(C.kda_hist, 0, (size_t)3 * 8192 * 3 * 4);
    } else {
        C.mla_len = 0;
    }
}

// GPU route + CPU top-8 + pack + H2D (shared by KDA/MLA MoE paths and v0.1 decode)
// single-query MLA attn over cache (decode): grid NH, query (H,DH), KV (H,C,DH)
__global__ void c_mla_attn_1q(const float* __restrict__ q, const float* __restrict__ k,
                              const float* __restrict__ v, const int32_t* __restrict__ sel,
                              float* __restrict__ O, int C, int KSEL) {
    int h = blockIdx.x;
    int r = threadIdx.x;
    if (h >= 64 || r >= 256) return;
    __shared__ float qv[256], sc[160];
    qv[r] = q[h * 256 + r];
    __syncthreads();
    if (r == 0) {
        for (int j = 0; j < C; j++) {
            float dot = 0;
            const float* kj = k + ((size_t)h * 160 + j) * 256;
            for (int rr = 0; rr < 256; rr++) dot += qv[rr] * kj[rr];
            bool valid = false;
            for (int e = 0; e < KSEL; e++) {
                if (sel[e] == j) { valid = true; break; }
            }
            sc[j] = valid ? dot * (1.0f / 16.0f) : -INFINITY;
        }
        float mx = sc[0];
        for (int j = 1; j < C; j++)
            if (sc[j] > mx) mx = sc[j];
        if (!isfinite(mx)) {
            for (int j = 0; j < C; j++) sc[j] = 0;
        } else {
            float se = 0;
            for (int j = 0; j < C; j++) { sc[j] = expf(sc[j] - mx); se += sc[j]; }
            for (int j = 0; j < C; j++) sc[j] /= se;
        }
    }
    __syncthreads();
    float acc = 0;
    for (int j = 0; j < C; j++) acc += sc[j] * v[((size_t)h * 160 + j) * 256 + r];
    O[h * 256 + r] = acc;
}

// CPU keys/gsc for cache fill (prefill, full S) and single-append (decode)
static void fg_cache_keys(const float* h, const FgLayer& L, float* keys, float* gsc, int S) {
    for (int sp = 0; sp < S; sp++) {
        double kw[128];
        for (int i = 0; i < 128; i++) {
            double acc = 0, acc2 = 0;
            for (int j = 0; j < 4096; j++) {
                acc += h[(size_t)sp * 4096 + j] * L.wk_h[(size_t)i * 4096 + j];
                acc2 += h[(size_t)sp * 4096 + j] * L.gate_h[(size_t)i * 4096 + j];
            }
            kw[i] = acc;
            gsc[(size_t)sp * 128 + i] = (float)acc2;
        }
        double mu = 0;
        for (int i = 0; i < 128; i++) mu += kw[i];
        mu /= 128;
        double va = 0;
        for (int i = 0; i < 128; i++) va += (kw[i] - mu) * (kw[i] - mu);
        va = va / 128 + 1e-6;
        for (int i = 0; i < 128; i++)
            keys[(size_t)sp * 128 + i] = (float)((kw[i] - mu) / sqrt(va) * L.knw_h[i] + L.knb_h[i]);
    }
}

struct FgPool {
    struct Job {
        uint8_t* d;
        const uint8_t* s;
        size_t n;
    };
    std::vector<Job> jobs;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::vector<std::thread> workers;
    size_t next = 0, done = 0, total = 0;
    bool quit = false;
    FgPool(int nw) {
        for (int i = 0; i < nw; i++) workers.emplace_back([this] { this->loop(); });
    }
    ~FgPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv.notify_all();
        for (auto& t : workers) t.join();
    }
    void loop() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [this] { return quit || next < jobs.size(); });
                if (quit) return;
                j = jobs[next++];
            }
            memcpy(j.d, j.s, j.n);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (++done == total) done_cv.notify_one();
            }
        }
    }
    void run(std::vector<Job>& js) {
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs = js;
            next = 0;
            done = 0;
            total = js.size();
        }
        cv.notify_all();
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [this] { return done == total; });
    }
};

static void fg_route_pack(const FgLayer& L, FgWs& w, FgCache& C, const float* d_hsrc, int S) {
    FG_TIC();
    fg_route_gemv<<<S, 288>>>((const float*)L.inp.d, d_hsrc, w.sco, S);
    cudaDeviceSynchronize();
    std::vector<float> hsc((size_t)S * 288);
    cudaMemcpy(hsc.data(), w.sco, hsc.size() * 4, cudaMemcpyDeviceToHost);
    std::vector<float> tw((size_t)S * 8);
    std::vector<int> ti((size_t)S * 8);
    for (int s = 0; s < S; s++) {
        float* sc = &hsc[(size_t)s * 288];
        int idx[288];
        for (int e = 0; e < 288; e++) idx[e] = e;
        for (int a = 0; a < 8; a++)
            for (int b = a + 1; b < 288; b++)
                if (sc[idx[b]] + L.bias_h[idx[b]] > sc[idx[a]] + L.bias_h[idx[a]]) {
                    int t2 = idx[a];
                    idx[a] = idx[b];
                    idx[b] = t2;
                }
        double sw = 0;
        for (int p = 0; p < 8; p++) sw += sc[idx[p]];
        for (int p = 0; p < 8; p++) {
            ti[(size_t)s * 8 + p] = idx[p];
            tw[(size_t)s * 8 + p] = (float)(sc[idx[p]] / (sw + 1e-20) * 2.5);
        }
    }
    FG_TOC(route_cpu);
    if (fg_rlog) {
        for (int s = 0; s < S; s++) {
            fprintf(fg_rlog, "%c %d %d", fg_rphase, fg_rpos0 + s, fg_il);
            for (int p = 0; p < 8; p++) fprintf(fg_rlog, " %d", ti[(size_t)s * 8 + p]);
            fputc('\n', fg_rlog);
        }
        fflush(fg_rlog);
    }
    size_t ge_slot = (size_t)2048 * 16 * 110, de_slot = (size_t)4096 * 8 * 144;
    std::vector<int32_t> msl_h((size_t)S * 8);
    for (int s = 0; s < S; s++)
        for (int pp = 0; pp < 8; pp++) msl_h[(size_t)s * 8 + pp] = s * 8 + pp;
    FG_TIC();
    {
        static FgPool pool(16);
        std::vector<FgPool::Job> jobs;
        jobs.reserve((size_t)S * 24);
        for (int s = 0; s < S; s++)
            for (int pp = 0; pp < 8; pp++) {
                int e = ti[(size_t)s * 8 + pp];
                size_t gp = ((size_t)s * 8 + pp) * ge_slot, dp = ((size_t)s * 8 + pp) * de_slot;
                jobs.push_back({w.Pge_h + gp, L.ge_raw + (size_t)e * ge_slot, ge_slot});
                jobs.push_back({w.Pue_h + gp, L.ue_raw + (size_t)e * ge_slot, ge_slot});
                jobs.push_back({w.Pde_h + dp, L.de_raw + (size_t)e * de_slot, de_slot});
            }
        pool.run(jobs);
    }
    FG_TOC(pack_memcpy);
    FG_TIC();
    cudaMemcpy(w.GE, w.Pge_h, (size_t)S * 8 * ge_slot, cudaMemcpyHostToDevice);
    cudaMemcpy(w.UE, w.Pue_h, (size_t)S * 8 * ge_slot, cudaMemcpyHostToDevice);
    cudaMemcpy(w.DE, w.Pde_h, (size_t)S * 8 * de_slot, cudaMemcpyHostToDevice);
    cudaMemcpy(w.tw, tw.data(), tw.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(w.msl, msl_h.data(), msl_h.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(w.mo, 0, (size_t)S * FND * 4);
    FG_TOC(pack_h2d);
}

// mHC coeff+collapse on CPU (fp64 serial, matches numpy; GPU kernel was 0.75ms single-block)
static void fg_mhc_cpu(const float* st, const float* fn, const float* base, const float* scale,
                       float* post, float* comb, float* col, int S) {
    for (int s = 0; s < S; s++) {
        const float* sts = st + (size_t)s * 16384;
        double ss = 0;
        for (int i = 0; i < 16384; i++) {
            double x = sts[i];
            ss += x * x;
        }
        double inv = 1.0 / sqrt(ss / 16384 + 1e-5);
        double cw[24];
        for (int o = 0; o < 24; o++) {
            double acc = 0;
            const float* fr = fn + (size_t)o * 16384;
            for (int i = 0; i < 16384; i++) acc += sts[i] * inv * fr[i];
            cw[o] = acc;
        }
        double sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
        double pre[4], pst[4], cb[4][4];
        for (int n = 0; n < 4; n++) {
            pre[n] = 1.0 / (1.0 + exp(-(cw[n] * sc0 + base[n]))) + 1e-6;
            pst[n] = 2.0 / (1.0 + exp(-(cw[4 + n] * sc1 + base[4 + n])));
        }
        double mx = -1e300;
        for (int aa = 0; aa < 4; aa++)
            for (int bb = 0; bb < 4; bb++) {
                cb[aa][bb] = cw[8 + aa * 4 + bb] * sc2 + base[8 + aa * 4 + bb];
                if (cb[aa][bb] > mx) mx = cb[aa][bb];
            }
        for (int aa = 0; aa < 4; aa++) {
            double se = 0;
            for (int bb = 0; bb < 4; bb++) { cb[aa][bb] = exp(cb[aa][bb] - mx); se += cb[aa][bb]; }
            for (int bb = 0; bb < 4; bb++) cb[aa][bb] = cb[aa][bb] / se + 1e-6;
        }
        for (int bb = 0; bb < 4; bb++) {
            double cs = 0;
            for (int aa = 0; aa < 4; aa++) cs += cb[aa][bb];
            for (int aa = 0; aa < 4; aa++) cb[aa][bb] /= cs + 1e-6;
        }
        for (int it = 0; it < 19; it++) {
            for (int aa = 0; aa < 4; aa++) {
                double rs = 0;
                for (int bb = 0; bb < 4; bb++) rs += cb[aa][bb];
                for (int bb = 0; bb < 4; bb++) cb[aa][bb] /= rs + 1e-6;
            }
            for (int bb = 0; bb < 4; bb++) {
                double cs = 0;
                for (int aa = 0; aa < 4; aa++) cs += cb[aa][bb];
                for (int aa = 0; aa < 4; aa++) cb[aa][bb] /= cs + 1e-6;
            }
        }
        for (int n = 0; n < 4; n++) post[(size_t)s * 4 + n] = (float)pst[n];
        for (int aa = 0; aa < 4; aa++)
            for (int bb = 0; bb < 4; bb++) comb[((size_t)s * 4 + aa) * 4 + bb] = (float)cb[aa][bb];
        for (int c = 0; c < 4096; c++) {
            double acc = 0;
            for (int n = 0; n < 4; n++) acc += pre[n] * sts[(size_t)n * 4096 + c];
            col[(size_t)s * 4096 + c] = (float)acc;
        }
    }
}

static void fg_mhc_run(const float* d_src, const FgLayer& L, FgWs& w, int S, bool attn_half) {
    static thread_local std::vector<float> sth, coh, poh, cbh;
    sth.resize((size_t)S * 16384);
    coh.resize((size_t)S * 4096);
    poh.resize((size_t)S * 4);
    cbh.resize((size_t)S * 16);
    cudaMemcpy(sth.data(), d_src, sth.size() * 4, cudaMemcpyDeviceToHost);
    const float *fn = attn_half ? L.afn_h.data() : L.ffn_h.data();
    const float *ba = attn_half ? L.abase_h.data() : L.fbase_h.data();
    const float *sc = attn_half ? L.ascale_h.data() : L.fscale_h.data();
    fg_mhc_cpu(sth.data(), fn, ba, sc, poh.data(), cbh.data(), coh.data(), S);
    cudaMemcpy(w.post, poh.data(), poh.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(w.comb, cbh.data(), cbh.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(w.col, coh.data(), coh.size() * 4, cudaMemcpyHostToDevice);
}

// KDA block step (prefill over S): streams in/out on GPU
// one KDA dd_ position (prefill loop body AND decode step share it)
static void fg_kda_dd_pos(const FgLayer& L, FgWs& w, FgCache& C, const float* h1, float* out1) {
    FG_TIC();
    fg_qk_b((uint8_t*)L.qW.d, h1, w.P + 0 * 8192, 8192, 4096, L.DTq);
    fg_qk_b((uint8_t*)L.kW.d, h1, w.P + 1 * 8192, 8192, 4096, L.DTk);
    fg_qk_b((uint8_t*)L.vW.d, h1, w.P + 2 * 8192, 8192, 4096, L.DTv);
    fg_qk_b((uint8_t*)L.betaW.d, h1, w.braw, 64, 4096, L.DTb);
    fg_qk_b((uint8_t*)L.faW.d, h1, w.fa, 128, 4096, L.DTfa);
    fg_qk_b((uint8_t*)L.fbW.d, w.fa, w.fbo, 8192, 128, L.DTfb);
    fg_qk_b((uint8_t*)L.gaW.d, h1, w.gao, 128, 4096, L.DTga);
    fg_qk_b((uint8_t*)L.gbW.d, w.gao, w.gbo, 8192, 128, L.DTgb);
    FG_TOC(qk);
    FG_TIC();
    dd_conv1<<<3, 256>>>(w.P, (const float*)L.conv.d, C.kda_hist, w.qn, w.kn, w.vv);
    FG_TOC(kconv);
    FG_TIC();
    FG_TIC();
    dd_elem1<<<1, 128>>>(w.braw, w.fbo, (const float*)L.fdt.d, (const float*)L.fA.d, w.bet, w.gfin);
    FG_TOC(kelem);
    FG_TIC();
    cudaMemset(out1, 0, 4096 * 4);
    dd_kda_step<<<64, 128>>>(w.qn, w.kn, w.vv, w.bet, w.gfin, w.gbo, (const float*)L.onorm.d,
                             (const float*)L.oproj.d, w.kpart, C.kda_state);
    FG_TOC(kstep);
    FG_TIC();
    dd_oproj_sum<<<16, 256>>>(w.kpart, out1);
    FG_TOC(ksum);
}

// KDA block via dd_ loop (S positions; S=1 for decode — same function)
static void fg_block_kda(const FgLayer& L, FgWs& w, FgCache& C, float* d_streams, int S) {
    FG_TIC();
    float *d_afn = (float*)L.afn.d, *d_ab = (float*)L.abase.d, *d_as = (float*)L.ascale.d;
    float *d_ffn = (float*)L.ffn.d, *d_fbb = (float*)L.fbase.d, *d_fs = (float*)L.fscale.d;
    float *d_an = (float*)L.anorm.d, *d_fn = (float*)L.fnorm.d;
    fg_mhc_run(d_streams, L, w, S, true);
    b_rms<<<S, 256>>>(w.col, d_an, w.h, S);
    FG_TOC(mh1);
    for (int s = 0; s < S; s++) fg_kda_dd_pos(L, w, C, w.h + (size_t)s * FND, w.ko + (size_t)s * FND);
    FG_TIC();
    b_mix<<<S, 256>>>(w.post, w.comb, w.ko, d_streams, w.st2, S);
    FG_TOC(mx1);
    FG_TIC();
    fg_mhc_run(w.st2, L, w, S, false);
    b_rms<<<S, 256>>>(w.col, d_fn, w.h, S);
    FG_TOC(mh2);
    if (!L.moe) {
        FG_TIC();
        b_dense_gu_x<<<S * 48, 256>>>(w.h, (float*)L.dg.d, (float*)L.du.d, w.dH, S);
        b_dense_dn_x<<<S * 16, 256>>>(w.dH, (float*)L.dd.d, w.dout, S);
        b_mix<<<S, 256>>>(w.post, w.comb, w.dout, w.st2, w.out, S);
        FG_TOC(dense);
    } else {
        fg_route_pack(L, w, C, w.h, S);
        FG_TIC();
        c_moe_gu<<<S * 64, 256>>>(w.h, w.GE, w.UE, w.msl, w.moh, S);
        c_moe_dn<<<S * 128, 256>>>(w.DE, w.msl, w.moh, w.tw, w.mop, S);
        c_moe_shgu<<<S * 8, 256>>>(w.h, (float*)L.gs.d, (float*)L.us.d, w.mohs, S);
        c_moe_shdn<<<S * 16, 256>>>(w.mohs, (float*)L.ds.d, w.mop, S);
        c_moe_sum<<<S, 256>>>(w.mop, w.mo, S);
        FG_TOC(moe_gpu);
        FG_TIC();
        b_mix<<<S, 256>>>(w.post, w.comb, w.mo, w.st2, w.out, S);
        FG_TOC(mx2);
    }
    FG_TIC();
    cudaMemcpy(d_streams, w.out, (size_t)S * FNNS * FND * 4, cudaMemcpyDeviceToDevice);
    FG_TOC(mx2);
}

// MLA block prefill (full S) + cache fill
static void fg_block_mla_pre(const FgLayer& L, FgWs& w, FgCache& C, float* d_streams, int S,
                             int KSEL) {
    FG_TIC();
    float *d_afn = (float*)L.afn.d, *d_ab = (float*)L.abase.d, *d_as = (float*)L.ascale.d;
    float *d_ffn = (float*)L.ffn.d, *d_fbb = (float*)L.fbase.d, *d_fs = (float*)L.fscale.d;
    float *d_an = (float*)L.anorm.d, *d_fn = (float*)L.fnorm.d;
    fg_mhc_run(d_streams, L, w, S, true);
    c_rmsn<<<S, 256>>>(w.col, d_an, w.h, S, FND);
    for (int s = 0; s < S; s++)
        fg_qk_c((uint8_t*)L.qaW.d, w.h + (size_t)s * FND, w.qar + (size_t)s * 1536, 1536, 4096, L.DTqa);
    c_rmsn<<<S, 256>>>(w.qar, (float*)L.qan.d, w.qrn, S, 1536);
    for (int s = 0; s < S; s++) {
        fg_qk_c((uint8_t*)L.qbW.d, w.qrn + (size_t)s * 1536, w.qq + (size_t)s * 16384, 16384, 1536,
                L.DTqb);
        fg_qk_c((uint8_t*)L.kvaW.d, w.h + (size_t)s * FND, w.kvar + (size_t)s * 512, 512, 4096,
                L.DTkva);
    }
    c_rmsn<<<S, 256>>>(w.kvar, (float*)L.kan.d, w.kvn, S, 512);
    c_kbvb<<<S * FNH, 256>>>(w.kvn, (float*)L.kb.d, (float*)L.vb.d, w.kk, w.v2, S);
    // cache fill: k/v per-head D2D into (H,160,DH) slots
    for (int h = 0; h < FNH; h++) {
        cudaMemcpy(C.mla_k + ((size_t)h * FGSMAX) * 256, w.kk + ((size_t)h * S) * 256,
                   (size_t)S * 256 * 4, cudaMemcpyDeviceToDevice);
        cudaMemcpy(C.mla_v + ((size_t)h * FGSMAX) * 256, w.v2 + ((size_t)h * S) * 256,
                   (size_t)S * 256 * 4, cudaMemcpyDeviceToDevice);
    }
    FG_TOC(attn);
    // CPU indexer on (h, qr)
    FG_TIC();
    cudaDeviceSynchronize();
    std::vector<float> hh((size_t)S * FND), qqr((size_t)S * 1536);
    cudaMemcpy(hh.data(), w.h, hh.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(qqr.data(), w.qrn, qqr.size() * 4, cudaMemcpyDeviceToHost);
    fg_cache_keys(hh.data(), L, C.keys.data(), C.gsc.data(), S);
    C.mla_len = S;
    std::vector<int32_t> sel((size_t)S * KSEL);
    fg_indexer(hh.data(), qqr.data(), L.wqb_h.data(), L.wk_h.data(), L.knw_h.data(), L.knb_h.data(),
               L.gate_h.data(), L.proj_h.data(), L.ape_h.data(), S, 2048, sel.data());
    cudaMemcpy(w.sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice);
    FG_TOC(indexer);
    FG_TIC();
    c_mla_attn<<<FNH * S, FNHD_MLA>>>(w.qq, w.kk, w.v2, w.sel, w.O, S, KSEL);
    c_mla_oproj_x<<<S * 16, 256>>>(w.O, (float*)L.ao.d, w.ao2, S);
    c_mix<<<S, 256>>>(w.post, w.comb, w.ao2, d_streams, w.st2, S);
    FG_TOC(attn);
    fg_mhc_run(w.st2, L, w, S, false);
    c_rmsn<<<S, 256>>>(w.col, d_fn, w.h2, S, FND);
    fg_route_pack(L, w, C, w.h2, S);
    FG_TIC();
    c_moe_gu<<<S * 64, 256>>>(w.h2, w.GE, w.UE, w.msl, w.moh, S);
    c_moe_dn<<<S * 128, 256>>>(w.DE, w.msl, w.moh, w.tw, w.mop, S);
    c_moe_shgu<<<S * 8, 256>>>(w.h2, (float*)L.gs.d, (float*)L.us.d, w.mohs, S);
    c_moe_shdn<<<S * 16, 256>>>(w.mohs, (float*)L.ds.d, w.mop, S);
    c_moe_sum<<<S, 256>>>(w.mop, w.mo, S);
    c_mix<<<S, 256>>>(w.post, w.comb, w.mo, w.st2, w.out, S);
    FG_TOC(moe_gpu);
    cudaMemcpy(d_streams, w.out, (size_t)S * FNNS * FND * 4, cudaMemcpyDeviceToDevice);
}

// MLA block decode (1 new position, cache len C -> C+1)
static void fg_block_mla_dec(const FgLayer& L, FgWs& w, FgCache& C, float* d_st1, int KSEL) {
    FG_TIC();
    float *d_afn = (float*)L.afn.d, *d_ab = (float*)L.abase.d, *d_as = (float*)L.ascale.d;
    float *d_ffn = (float*)L.ffn.d, *d_fbb = (float*)L.fbase.d, *d_fs = (float*)L.fscale.d;
    float *d_an = (float*)L.anorm.d, *d_fn = (float*)L.fnorm.d;
    fg_mhc_run(d_st1, L, w, 1, true);
    c_rmsn<<<1, 256>>>(w.col, d_an, w.h, 1, FND);
    FG_TOC(mh1);
    FG_TIC();
    fg_qk_c((uint8_t*)L.qaW.d, w.h, w.qar, 1536, 4096, L.DTqa);
    c_rmsn<<<1, 256>>>(w.qar, (float*)L.qan.d, w.qrn, 1, 1536);
    fg_qk_c((uint8_t*)L.qbW.d, w.qrn, w.qq, 16384, 1536, L.DTqb);
    fg_qk_c((uint8_t*)L.kvaW.d, w.h, w.kvar, 512, 4096, L.DTkva);
    FG_TOC(qk);
    FG_TIC();
    c_rmsn<<<1, 256>>>(w.kvar, (float*)L.kan.d, w.kvn, 1, 512);
    c_kbvb<<<FNH, 256>>>(w.kvn, (float*)L.kb.d, (float*)L.vb.d, w.kk, w.v2, 1);
    FG_TOC(kmla);
    FG_TIC();
    int C0 = C.mla_len;
    for (int h = 0; h < FNH; h++) {
        cudaMemcpy(C.mla_k + ((size_t)h * FGSMAX + C0) * 256, w.kk + (size_t)h * 256, 256 * 4,
                   cudaMemcpyDeviceToDevice);
        cudaMemcpy(C.mla_v + ((size_t)h * FGSMAX + C0) * 256, w.v2 + (size_t)h * 256, 256 * 4,
                   cudaMemcpyDeviceToDevice);
    }
    FG_TOC(mxa);
    FG_TIC();
    cudaDeviceSynchronize();
    float h1[FND], q1[16384];
    cudaMemcpy(h1, w.h, FND * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(q1, w.qq, 16384 * 4, cudaMemcpyDeviceToHost);
    fg_cache_keys(h1, L, C.keys.data() + (size_t)C0 * 128, C.gsc.data() + (size_t)C0 * 128, 1);
    C.mla_len = C0 + 1;
    std::vector<int32_t> sel1(KSEL);
    fg_indexer_1q(q1, h1, C.keys.data(), C.gsc.data(), L.proj_h.data(), L.ape_h.data(), C0 + 1, 2048,
                  sel1.data());
    cudaMemcpy(w.sel, sel1.data(), sel1.size() * 4, cudaMemcpyHostToDevice);
    FG_TOC(indexer);
    FG_TIC();
    c_mla_attn_1q<<<FNH, FNHD_MLA>>>(w.qq, C.mla_k, C.mla_v, w.sel, w.O, C0 + 1, KSEL);
    c_mla_oproj_x<<<16, 256>>>(w.O, (float*)L.ao.d, w.ao2, 1);
    FG_TOC(kmla);
    FG_TIC();
    c_mix<<<1, 256>>>(w.post, w.comb, w.ao2, d_st1, w.st2, 1);
    FG_TOC(mx1);
    FG_TIC();
    fg_mhc_run(w.st2, L, w, 1, false);
    c_rmsn<<<1, 256>>>(w.col, d_fn, w.h2, 1, FND);
    FG_TOC(mh2);
    fg_route_pack(L, w, C, w.h2, 1);
    FG_TIC();
    c_moe_gu<<<64, 256>>>(w.h2, w.GE, w.UE, w.msl, w.moh, 1);
    c_moe_dn<<<128, 256>>>(w.DE, w.msl, w.moh, w.tw, w.mop, 1);
    c_moe_shgu<<<8, 256>>>(w.h2, (float*)L.gs.d, (float*)L.us.d, w.mohs, 1);
    c_moe_shdn<<<16, 256>>>(w.mohs, (float*)L.ds.d, w.mop, 1);
    c_moe_sum<<<1, 256>>>(w.mop, w.mo, 1);
    FG_TOC(moe_gpu);
    FG_TIC();
    c_mix<<<1, 256>>>(w.post, w.comb, w.mo, w.st2, w.out, 1);
    cudaMemcpy(d_st1, w.out, (size_t)FNNS * FND * 4, cudaMemcpyDeviceToDevice);
    FG_TOC(mx2);
}


static int fg_sample(const float* logits, int V, float temp, float topp, unsigned long long* rng) {
    if (temp <= 0) {
        int bi = 0;
        for (int i = 1; i < V; i++)
            if (logits[i] > logits[bi]) bi = i;
        return bi;
    }
    // top-p + temp (deterministic LCG for repeatability)
    std::vector<int> idx(V);
    for (int i = 0; i < V; i++) idx[i] = i;
    std::vector<float> sc(V);
    float mx = logits[0];
    for (int i = 1; i < V; i++)
        if (logits[i] > mx) mx = logits[i];
    double se = 0;
    for (int i = 0; i < V; i++) {
        sc[i] = expf((logits[i] - mx) / temp);
        se += sc[i];
    }
    for (int i = 0; i < V; i++) sc[i] = (float)(sc[i] / se);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return sc[a] > sc[b]; });
    double cum = 0;
    int keep = V;
    for (int i = 0; i < V; i++) {
        cum += sc[idx[i]];
        if (cum >= topp) {
            keep = i + 1;
            break;
        }
    }
    double rs = 0;
    for (int i = 0; i < keep; i++) rs += sc[idx[i]];
    *rng = *rng * 6364136223846793005ULL + 1442695040888963407ULL;
    double r = (double)(*rng >> 33) / (double)(1ULL << 31) * rs;
    for (int i = 0; i < keep; i++) {
        r -= sc[idx[i]];
        if (r <= 0) return idx[i];
    }
    return idx[keep - 1];
}

int main(int argc, char** argv) {
    // faie_glm ids.csv new_tokens [temp] [topp]
    if (argc < 3) {
        printf("usage: %s <ids.csv> <new_tokens> [temp=0] [topp=1.0]\n", argv[0]);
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
    int NNEW = atoi(argv[2]);
    float temp = argc > 3 ? (float)atof(argv[3]) : 0;
    float topp = argc > 4 ? (float)atof(argv[4]) : 1.0f;
    const char* shards[4] = {
        "E:\\ABU\\MODELS\\llm\\glm-5.3-flash-uncensored\\Q3_K_M_fixed\\"
        "GLM-5.3-Flash-Uncensored-Q3_K_M-00001-of-00004.gguf",
        "E:\\ABU\\MODELS\\llm\\glm-5.3-flash-uncensored\\Q3_K_M_fixed\\"
        "GLM-5.3-Flash-Uncensored-Q3_K_M-00002-of-00004.gguf",
        "E:\\ABU\\MODELS\\llm\\glm-5.3-flash-uncensored\\Q3_K_M_fixed\\"
        "GLM-5.3-Flash-Uncensored-Q3_K_M-00003-of-00004.gguf",
        "E:\\ABU\\MODELS\\llm\\glm-5.3-flash-uncensored\\Q3_K_M_fixed\\"
        "GLM-5.3-Flash-Uncensored-Q3_K_M-00004-of-00004.gguf",
    };
    FgModel m;
    if (!m.open({shards[0], shards[1], shards[2], shards[3]})) return 1;
    printf("loading 45 layers (dequant fused + pin)...\n");
    fflush(stdout);
    std::vector<FgLayer> layers;
    for (int il = 0; il < 45; il++) {
        layers.push_back(fg_load_layer(m, il));
        if (il % 9 == 8) {
            printf("  layer %d\n", il);
            fflush(stdout);
        }
    }
    std::vector<float> emb = fg_pull(m, "token_embd.weight");
    std::vector<float> onorm = fg_pull(m, "output_norm.weight");
    FgGpuBuf d_onorm = fg_push_f32(onorm.data(), onorm.size());
    // output head stays Q6_K on GPU (520MB; was 2.5GB fp32)
    const FgTensor* ht = m.find("output.weight");
    if (!ht || ht->dt != 14 || ht->dims.size() != 2 || ht->dims[0] != 4096 || ht->dims[1] != 154880) {
        printf("FATAL: output.weight is not Q6_K (4096,154880)\n");
        return 1;
    }
    size_t head_nbytes = (size_t)(ht->n / 256) * 210;
    FgGpuBuf d_head = fg_push_raw(m.bytes(ht), head_nbytes);
    const int KSEL = 2048 + 3;
    unsigned long long rng = 0x12345678;
    double t_gen = 0;
    // ---- v0.1 caches (KDA state+hist, MLA k/v + keys/gsc) ----
    std::vector<FgCache> caches(45);
    for (int il = 0; il < 45; il++) {
        fg_cache_alloc(layers[il], caches[il]);
        fg_cache_reset(layers[il], caches[il]);
    }
    // ---- prefill: full prompt once ----
    fg_timed = (getenv("FG_TIMED") != nullptr);
    if (getenv("FG_ROUTE_LOG") && !fg_rlog) fg_rlog = fopen(getenv("FG_ROUTE_LOG"), "a");
    fg_rphase = 'p';
    fg_rpos0 = 0;
    fg_t = FgT();
    fg_stack.clear();
    int S0 = (int)tokens.size();
    if (S0 > 160) {
        printf("v0.1 prefix cap 160 exceeded\n");
        return 1;
    }
    {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        cudaEventRecord(e0);
        std::vector<float> st((size_t)S0 * FNNS * FND);
        for (int s = 0; s < S0; s++)
            for (int n = 0; n < FNNS; n++)
                memcpy(&st[((size_t)s * FNNS + n) * FND], &emb[(size_t)tokens[s] * FND], FND * 4);
        float* d_st = nullptr;
        cudaMalloc((void**)&d_st, st.size() * 4);
        cudaMemcpy(d_st, st.data(), st.size() * 4, cudaMemcpyHostToDevice);
        FgWs w;
        fg_ws_alloc(w, S0, KSEL);
        bool dump = getenv("FG_DUMP_LAYERS") != nullptr;
        for (int il = 0; il < 45; il++) {
            fg_il = il;
            if (layers[il].mla) fg_block_mla_pre(layers[il], w, caches[il], d_st, S0, KSEL);
            else fg_block_kda(layers[il], w, caches[il], d_st, S0);
            if (dump) {
                char np[256];
                snprintf(np, sizeof np, "E:\\ABU\\FAIE2\\serve\\packs\\glm\\_fg_L%02d.npy", il);
                std::vector<float> ls((size_t)S0 * FNNS * FND);
                cudaMemcpy(ls.data(), d_st, ls.size() * 4, cudaMemcpyDeviceToHost);
                std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                                  std::to_string(S0) + ", " + std::to_string(FNNS * FND) + "), }";
                hdr += std::string(64 - (10 + hdr.size() + 1) % 64, ' ');
                hdr += '\n';
                std::ofstream lf(np, std::ios::binary);
                lf.write("\x93NUMPY\x01\x00", 8);
                uint16_t lh = (uint16_t)hdr.size();
                lf.write((char*)&lh, 2);
                lf.write(hdr.data(), hdr.size());
                lf.write((char*)ls.data(), ls.size() * 4);
            }
        }
        float* d_lg = nullptr;
        int* d_t1 = nullptr;
        cudaMalloc((void**)&d_lg, (size_t)S0 * 154880 * 4);
        cudaMalloc((void**)&d_t1, (size_t)S0 * 4);
        FG_TIC();
        k_dec_qk<<<S0 * 606, 256>>>(d_st, (float*)d_onorm.d, (uint8_t*)d_head.d, d_lg, S0);
        k_top1<<<S0, 256>>>(d_lg, d_t1, S0);
        std::vector<float> lg((size_t)S0 * 154880);
        std::vector<int> t1(S0);
        cudaMemcpy(lg.data(), d_lg, lg.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(t1.data(), d_t1, t1.size() * 4, cudaMemcpyDeviceToHost);
        FG_TOC(dec);
        int nx0;
        if (temp <= 0) {
            nx0 = t1[S0 - 1];
            const float* last = &lg[(size_t)(S0 - 1) * 154880];
            int bi = 0;
            for (int i = 1; i < 154880; i++)
                if (last[i] > last[bi]) bi = i;
            if (bi != nx0) printf("WARN: cpu/gpu top1 disagree %d vs %d\n", bi, nx0);
        } else {
            nx0 = fg_sample(&lg[(size_t)(S0 - 1) * 154880], 154880, temp, topp, &rng);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        t_gen += ms / 1000.0;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        tokens.push_back(nx0);
        printf("prefill S=%d: tok=%d (%.2fs)\n", S0, nx0, ms / 1000.0);
        if (fg_timed) {
            double tot = fg_t.route_cpu + fg_t.pack_memcpy + fg_t.pack_h2d + fg_t.indexer +
                         fg_t.moe_gpu + fg_t.attn + fg_t.dense + fg_t.dec + fg_t.mhc + fg_t.qk + fg_t.kconv + fg_t.kelem + fg_t.kstep + fg_t.ksum + fg_t.kmla + fg_t.mh1 + fg_t.mx1 + fg_t.mh2 + fg_t.mx2 + fg_t.mxa;
            printf("  timed: attn=%.2f route=%.2f pack=%.2f h2d=%.2f idx=%.2f moegpu=%.2f "
                   "dn=%.2f de=%.2f mhc=%.2f qk=%.2f mxa=%.2f mh1=%.2f mx1=%.2f mh2=%.2f mx2=%.2f rest=%.2f\n",
                   fg_t.attn, fg_t.route_cpu, fg_t.pack_memcpy, fg_t.pack_h2d, fg_t.indexer,
                   fg_t.moe_gpu, fg_t.dense, fg_t.dec, fg_t.mhc, fg_t.qk, fg_t.mxa, fg_t.mh1, fg_t.mx1, fg_t.mh2, fg_t.mx2, ms / 1000.0 - tot);
        }
        {
            const float* last = &lg[(size_t)(S0 - 1) * 154880];
            int rep[5] = {-1, -1, -1, -1, -1};
            for (int r = 0; r < 5; r++) {
                int bi = -1;
                for (int i = 0; i < 154880; i++) {
                    bool seen = false;
                    for (int u = 0; u < r; u++)
                        if (rep[u] == i) seen = true;
                    if (seen) continue;
                    if (bi < 0 || last[i] > last[bi]) bi = i;
                }
                rep[r] = bi;
                printf("  top%d: id=%d logit=%.2f\n", r + 1, bi, last[bi]);
            }
            printf("  logit[154822]=%.2f\n", last[154822]);
        }
        fflush(stdout);
        cudaFree(d_st);
        cudaFree(d_lg);
        cudaFree(d_t1);
        // ---- decode: 1 new token per step, caches carry ----
        float* d_st1 = nullptr;
        cudaMalloc((void**)&d_st1, (size_t)FNNS * FND * 4);
        float* d_lg1 = nullptr;
        int* d_t11 = nullptr;
        cudaMalloc((void**)&d_lg1, (size_t)154880 * 4);
        cudaMalloc((void**)&d_t11, 4);
        for (int step = 1; step < NNEW; step++) {
            fg_timed = (getenv("FG_TIMED") != nullptr);
            fg_t = FgT();
            fg_stack.clear();
            cudaEvent_t f0, f1;
            cudaEventCreate(&f0);
            cudaEventCreate(&f1);
            cudaEventRecord(f0);
            std::vector<float> st1((size_t)FNNS * FND);
            for (int n = 0; n < FNNS; n++)
                memcpy(&st1[(size_t)n * FND], &emb[(size_t)tokens.back() * FND], FND * 4);
            cudaMemcpy(d_st1, st1.data(), st1.size() * 4, cudaMemcpyHostToDevice);
            fg_rphase = 'd';
            fg_rpos0 = (int)tokens.size() - 1;
            for (int il = 0; il < 45; il++) {
                fg_il = il;
                if (layers[il].mla) fg_block_mla_dec(layers[il], w, caches[il], d_st1, KSEL);
                else fg_block_kda(layers[il], w, caches[il], d_st1, 1);
            }
            FG_TIC();
            k_dec_qk<<<606, 256>>>(d_st1, (float*)d_onorm.d, (uint8_t*)d_head.d, d_lg1, 1);
            k_top1<<<1, 256>>>(d_lg1, d_t11, 1);
            std::vector<float> lg1(154880);
            int t11 = -1;
            cudaMemcpy(lg1.data(), d_lg1, lg1.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(&t11, d_t11, 4, cudaMemcpyDeviceToHost);
            FG_TOC(dec);
            int nx;
            if (temp <= 0) nx = t11;
            else nx = fg_sample(lg1.data(), 154880, temp, topp, &rng);
            cudaEventRecord(f1);
            cudaEventSynchronize(f1);
            float dms = 0;
            cudaEventElapsedTime(&dms, f0, f1);
            t_gen += dms / 1000.0;
            cudaEventDestroy(f0);
            cudaEventDestroy(f1);
            tokens.push_back(nx);
            printf("step %d: tok=%d (%.2fs)\n", step, nx, dms / 1000.0);
            if (fg_timed) {
                double dtot = fg_t.route_cpu + fg_t.pack_memcpy + fg_t.pack_h2d + fg_t.indexer +
                              fg_t.moe_gpu + fg_t.attn + fg_t.dense + fg_t.dec + fg_t.mhc + fg_t.qk + fg_t.kconv + fg_t.kelem + fg_t.kstep + fg_t.ksum + fg_t.kmla + fg_t.mh1 + fg_t.mx1 + fg_t.mh2 + fg_t.mx2 + fg_t.mxa;
                printf("  timed: attn=%.2f route=%.2f pack=%.2f h2d=%.2f idx=%.2f moegpu=%.2f "
                       "dn=%.2f de=%.2f mhc=%.2f qk=%.2f mxa=%.2f mh1=%.2f mx1=%.2f mh2=%.2f mx2=%.2f rest=%.2f\n",
                       fg_t.attn, fg_t.route_cpu, fg_t.pack_memcpy, fg_t.pack_h2d, fg_t.indexer,
                       fg_t.moe_gpu, fg_t.dense, fg_t.dec, fg_t.mhc, fg_t.qk, fg_t.mxa, fg_t.mh1, fg_t.mx1, fg_t.mh2, fg_t.mx2, dms / 1000.0 - dtot);
            }
            fflush(stdout);
        }
        cudaFree(d_st1);
        cudaFree(d_lg1);
        cudaFree(d_t11);
        fg_ws_free(w);
        cudaError_t le = cudaGetLastError();
        if (le) {
            printf("CUDA err %d\n", (int)le);
            return 1;
        }
    }
    printf("ids:");
    for (int t : tokens) printf(" %d", t);
    printf("\ntok/s = %.3f (%d new in %.2fs, load excluded)\n", NNEW / t_gen, NNEW, t_gen);
    return 0;
}
