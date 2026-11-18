import re
p = 'faie_qtables.h'; t = open(p, encoding='utf-8').read()
for n in ('g_iq3xxs', 'g_iq3s', 'g_iq2xs', 'g_iq2s', 'g_ksigns'):
    a = f'__device__ const uint8_t {n}['
    assert t.count(a) == 1, n; t = t.replace(a, f'__device__ __align__(16) const uint8_t {n}[')
open(p, 'w', encoding='utf-8', newline='\n').write(t)
p = 'faie_qmma.cuh'; s = open(p, encoding='utf-8').read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:70]); s = s.replace(a, b)
# shared copies of the grid tables + init
rep('__shared__ int8_t g_skv[16];\n', '''__shared__ int8_t g_skv[16];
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
''')
# IQ3_XXS
rep('const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;\n    const int g = (j0 & 31) >> 3; const uint8_t sg = g_ksigns[(aux >> (7 * g)) & 127];\n    const uint8_t * e0 = g_iq3xxs + 4 * qs[j0 >> 2], * e1 = g_iq3xxs + 4 * qs[(j0 >> 2) + 1];\n    #pragma unroll\n    for (int t = 0; t < 8; ++t) v[t] = db * (float) (t < 4 ? e0[t] : e1[t - 4]) * ((sg >> t) & 1 ? -1.f : 1.f);',
    'const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;\n    const int g = (j0 & 31) >> 3; const uint8_t sg = s_ksigns[(aux >> (7 * g)) & 127];\n    const uint32_t w0 = *(const uint32_t *) (s_iq3xxs + 4 * qs[j0 >> 2]), w1 = *(const uint32_t *) (s_iq3xxs + 4 * qs[(j0 >> 2) + 1]);\n    #pragma unroll\n    for (int t = 0; t < 8; ++t) v[t] = db * (float) (((t < 4 ? w0 : w1) >> (8 * (t & 3))) & 0xFF) * ((sg >> t) & 1 ? -1.f : 1.f);')
# IQ3_S
rep('''    const uint8_t * e0 = g_iq3s + 4 * (qs[k0] | (((qh[k0 >> 3] >> (k0 & 7)) & 1) << 8));
    const uint8_t * e1 = g_iq3s + 4 * (qs[k1] | (((qh[k1 >> 3] >> (k1 & 7)) & 1) << 8));
    const uint8_t s8 = sgn[j0 >> 3];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) (t < 4 ? e0[t] : e1[t - 4]) * ((s8 >> t) & 1 ? -1.f : 1.f);''',
'''    const uint32_t w0 = *(const uint32_t *) (s_iq3s + 4 * (qs[k0] | (((qh[k0 >> 3] >> (k0 & 7)) & 1) << 8)));
    const uint32_t w1 = *(const uint32_t *) (s_iq3s + 4 * (qs[k1] | (((qh[k1 >> 3] >> (k1 & 7)) & 1) << 8)));
    const uint8_t s8 = sgn[j0 >> 3];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) (((t < 4 ? w0 : w1) >> (8 * (t & 3))) & 0xFF) * ((s8 >> t) & 1 ? -1.f : 1.f);''')
# IQ2_XS
rep('''    const uint8_t * e = g_iq2xs + 8 * (q & 511); const uint8_t sg = g_ksigns[q >> 9];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) e[t] * ((sg >> t) & 1 ? -1.f : 1.f);''',
'''    const uint2 e = *(const uint2 *) (s_iq2xs + 8 * (q & 511)); const uint8_t sg = s_ksigns[q >> 9];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) (((t < 4 ? e.x : e.y) >> (8 * (t & 3))) & 0xFF) * ((sg >> t) & 1 ? -1.f : 1.f);''')
# IQ2_S
rep('''    const uint8_t * g = g_iq2s + 8 * (qs[e] | (((qh[e >> 2] >> (2 * (e & 3))) & 3) << 8)); const uint8_t sg = sgn[e];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) g[t] * ((sg >> t) & 1 ? -1.f : 1.f);''',
'''    const uint2 gw = *(const uint2 *) (s_iq2s + 8 * (qs[e] | (((qh[e >> 2] >> (2 * (e & 3))) & 3) << 8))); const uint8_t sg = sgn[e];
    #pragma unroll
    for (int t = 0; t < 8; ++t) v[t] = db * (float) (((t < 4 ? gw.x : gw.y) >> (8 * (t & 3))) & 0xFF) * ((sg >> t) & 1 ? -1.f : 1.f);''')
rep('    if (threadIdx.x < 16) g_skv[threadIdx.x] = c_kv4[threadIdx.x];\n    __syncthreads();\n',
    '    if (threadIdx.x < 16) g_skv[threadIdx.x] = c_kv4[threadIdx.x];\n    qm_tables_init<T>();\n    __syncthreads();\n', 2)
open(p, 'w', encoding='utf-8', newline='\n').write(s); print('ok')
