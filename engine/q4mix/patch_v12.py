import re, sys
p = 'faie_qmma.cuh'; s = open(p, encoding='utf-8').read()
def rep(a, b, n=1):
    global s
    c = s.count(a)
    if c != n: sys.exit(f"count {c} != {n} for: {a[:80]!r}")
    s = s.replace(a, b)
rep('#include <stdlib.h>\n', '#include <stdlib.h>\n#include <cooperative_groups.h>\n')
rep('                                                     int nt, int accumulate, int tm) {\n    constexpr int QK = Fmt<T>::QK, BB = Fmt<T>::BB;\n    constexpr int S = QK == 256 ? BB : 8 * BB;           // bytes per row per 256 values\n    constexpr bool STG',
    '                                                     int nt, int accumulate, int tm, int ks) {\n    constexpr int QK = Fmt<T>::QK, BB = Fmt<T>::BB;\n    constexpr int S = QK == 256 ? BB : 8 * BB;           // bytes per row per 256 values\n    constexpr bool STG')
rep('    for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {\n',
    '    // v12 split-K: ks CTAs (one thread-block cluster) share a row tile; CTA kp takes super-blocks [sb0, sb1). ks is\n'
    '    // chosen from the shape only, so values stay independent of nt. ks 1 is exactly v11.\n'
    '    const int kp = blockIdx.x % ks;\n'
    '    for (int tile = blockIdx.x / ks; tile < ntiles; tile += gridDim.x / ks) {\n')
rep('    const int nsb = cols >> 8;\n', '    const int nsb = cols >> 8, sb0 = kp * nsb / ks, sb1 = (kp + 1) * nsb / ks;\n')
rep('for (int p = 0; p < NS - 1; ++p) { if (warp + p * QM_NW < nsb) issue(warp + p * QM_NW, p); qm_commit(); }',
    'for (int p = 0; p < NS - 1; ++p) { if (sb0 + warp + p * QM_NW < sb1) issue(sb0 + warp + p * QM_NW, p); qm_commit(); }')
rep('for (int sb = warp; sb < nsb; sb += QM_NW, ++it) {', 'for (int sb = sb0 + warp; sb < sb1; sb += QM_NW, ++it) {')
rep('if (sb + (NS - 1) * QM_NW < nsb) issue(', 'if (sb + (NS - 1) * QM_NW < sb1) issue(')
rep('            if (sb + QM_NW < nsb) {                      // L2 prefetch', '            if (sb + QM_NW < sb1) {                      // L2 prefetch')
old_ep = '''    for (int idx = threadIdx.x; idx < MT * NG * 128; idx += QM_NW * 32) {
        const int m = idx / (NG * 128), j = (idx >> 7) % NG, ln = (idx >> 2) & 31, i = idx & 3;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < QM_NW; ++w) s += part[(((w * MT + m) * NG + j) * 32 + ln) * 4 + i];
        const int row = tile * RT + m * 16 + (ln >> 2) + (i >> 1) * 8, t = j * 8 + 2 * (ln & 3) + (i & 1);
        if (t < nt) {
            float * dst = y + (size_t) t * rows + row;
            *dst = accumulate ? *dst + s : s;
        }
    }
'''
new_ep = '''    constexpr int NV = MT * NG * 128, NI = (NV + QM_NW * 32 - 1) / (QM_NW * 32);
    float sv[NI];
#pragma unroll
    for (int ii = 0; ii < NI; ++ii) {
        const int idx = threadIdx.x + ii * QM_NW * 32;
        float s = 0.0f;
        if (idx < NV) {
            const int m = idx / (NG * 128), j = (idx >> 7) % NG, ln = (idx >> 2) & 31, i = idx & 3;
#pragma unroll
            for (int w = 0; w < QM_NW; ++w) s += part[(((w * MT + m) * NG + j) * 32 + ln) * 4 + i];
        }
        sv[ii] = s;
    }
    if (ks > 1) {                                        // cluster reduce in rank order: CTA0 + CTA1 + ... (deterministic)
        namespace cg = cooperative_groups;
        cg::cluster_group cl = cg::this_cluster();
        __syncthreads();                                 // everyone done reading the warp partials
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) { const int idx = threadIdx.x + ii * QM_NW * 32; if (idx < NV) part[idx] = sv[ii]; }
        cl.sync();
        if (kp == 0) {
            for (int r = 1; r < ks; ++r) {
                const float * rp = cl.map_shared_rank(part, r);
#pragma unroll
                for (int ii = 0; ii < NI; ++ii) { const int idx = threadIdx.x + ii * QM_NW * 32; if (idx < NV) sv[ii] += rp[idx]; }
            }
        }
        cl.sync();                                       // peers keep their shared memory until rank 0 has read it
    }
    if (kp == 0) {
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) {
            const int idx = threadIdx.x + ii * QM_NW * 32;
            if (idx >= NV) continue;
            const int m = idx / (NG * 128), j = (idx >> 7) % NG, ln = (idx >> 2) & 31, i = idx & 3;
            const int row = tile * RT + m * 16 + (ln >> 2) + (i >> 1) * 8, t = j * 8 + 2 * (ln & 3) + (i & 1);
            if (t < nt) {
                float * dst = y + (size_t) t * rows + row;
                *dst = accumulate ? *dst + sv[ii] : sv[ii];
            }
        }
    }
'''
rep(old_ep, new_ep)
old_l = '''    const int ntiles = rows / (16 * MT);
    switch ((nt + 7) / 8) {
#define QM_G(N) case N: { static const int slots = qm_occ((const void *) k_qmma<T, N, MT>); \\
        k_qmma<T, N, MT><<<qm_grid(ntiles, slots), QM_NW * 32, 0, s>>>(W, rows, cols, x16, y, nt, acc, tm); } break;'''
new_l = '''    const int ntiles = rows / (16 * MT), ks = qm_ks(ntiles, cols >> 8);
    switch ((nt + 7) / 8) {
#define QM_G(N) case N: { static const int slots = qm_occ((const void *) k_qmma<T, N, MT>); \\
        if (ks == 1) k_qmma<T, N, MT><<<qm_grid(ntiles, slots), QM_NW * 32, 0, s>>>(W, rows, cols, x16, y, nt, acc, tm, 1); \\
        else qm_launch_ks(k_qmma<T, N, MT>, ntiles, ks, s, W, rows, cols, x16, y, nt, acc, tm); } break;'''
rep(old_l, new_l)
helpers = '''// v12 split-K factor from the shape and SM count only (never nt): double ks while the grid is under QM_KSF (default 3)
// CTAs per SM and each CTA keeps >= 2 super-blocks; max 8 (portable cluster size). QM_KS=1/2/4/8 forces (A/B, tests).
static inline int qm_nsm() { static const int n = [] { int d = 0, v = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d); return v > 0 ? v : 1; }(); return n; }
static inline int qm_ks(int ntiles, int nsb) {
    static const int force = [] { const char * e = getenv("QM_KS"); return e ? atoi(e) : 0; }();
    static const int f = [] { const char * e = getenv("QM_KSF"); return e ? atoi(e) : 3; }();
    int ks = 1;
    if (force == 1 || force == 2 || force == 4 || force == 8) ks = force;
    else while (ks < 8 && ntiles * ks < f * qm_nsm() && nsb >= 4 * ks) ks *= 2;
    while (ks > 1 && ks > nsb) ks >>= 1;
    return ks;
}
template <typename K> static void qm_launch_ks(K kern, int ntiles, int ks, cudaStream_t s, const uint8_t * W, int rows, int cols,
                                               const __half * x16, float * y, int nt, int acc, int tm) {
    cudaLaunchConfig_t cfg = {}; cudaLaunchAttribute at[1];
    cfg.gridDim = dim3(ntiles * ks); cfg.blockDim = dim3(QM_NW * 32); cfg.dynamicSmemBytes = 0; cfg.stream = s;
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = ks; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kern, W, rows, cols, x16, y, nt, acc, tm, ks);
}
template <int T, int MT> static void qm_launch_mt('''
rep('template <int T, int MT> static void qm_launch_mt(', helpers)
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("PATCH_OK")
