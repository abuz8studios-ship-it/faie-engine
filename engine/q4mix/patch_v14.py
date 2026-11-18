import re
p = 'faie_qmma.cuh'; s = open(p, encoding='utf-8').read()
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (s.count(a), a[:70]); s = s.replace(a, b)
rep('constexpr int QM_NW = QM_NW_DEF;    // warps per CTA (split the super-blocks: warp w takes w, w+NW, ...)\n',
    'constexpr int QM_NW = QM_NW_DEF;    // warps per CTA (split the super-blocks: warp w takes w, w+NW, ...)\n'
    '#ifndef QM_NW_BIG\n#define QM_NW_BIG 4\n#endif\n'
    '// v14: warps per CTA per format (Q4_K/Q5_K/IQ4_XS may use QM_NW_BIG); fixed per format, so values never depend on nt\n'
    'template <int T> struct QNW { enum { v = (T == 12 || T == 13 || T == 23) ? QM_NW_BIG : QM_NW }; };\n')
# kernel body: from 'template <int T, int NG, int MT>\n__global__' to the k_embed_q comment
a = s.index('__global__ void __launch_bounds__(QM_NW * 32) k_qmma(')
b = s.index('// x[t][0..n) = dequantized row ids[t]')
body = s[a:b]
body = body.replace('__launch_bounds__(QM_NW * 32)', '__launch_bounds__(QNW<T>::v * 32)', 1)
body = body.replace('    constexpr int QK = Fmt<T>::QK, BB = Fmt<T>::BB;\n', '    constexpr int QK = Fmt<T>::QK, BB = Fmt<T>::BB, NW = QNW<T>::v;\n', 1)
body = re.sub(r'\bQM_NW\b', 'NW', body)
s = s[:a] + body + s[b:]
rep('static inline int qm_occ(const void * fn, bool staged) {', 'static inline int qm_occ(const void * fn, bool staged, int threads) {')
rep('cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, QM_NW * 32, 0)', 'cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, threads, 0)')
rep('template <typename K> static void qm_launch_ks(K kern, int ntiles, int ks, cudaStream_t s,', 'template <typename K> static void qm_launch_ks(K kern, int threads, int ntiles, int ks, cudaStream_t s,')
rep('cfg.blockDim = dim3(QM_NW * 32);', 'cfg.blockDim = dim3(threads);')
rep('static const int slots = qm_occ((const void *) k_qmma<T, N, MT>, QStage<T>::on);', 'static const int slots = qm_occ((const void *) k_qmma<T, N, MT>, QStage<T>::on, QNW<T>::v * 32);')
rep('k_qmma<T, N, MT><<<qm_grid(ntiles, slots), QM_NW * 32, 0, s>>>', 'k_qmma<T, N, MT><<<qm_grid(ntiles, slots), QNW<T>::v * 32, 0, s>>>')
rep('else qm_launch_ks(k_qmma<T, N, MT>, ntiles,', 'else qm_launch_ks(k_qmma<T, N, MT>, QNW<T>::v * 32, ntiles,')
rep('if constexpr (!QStage<T>::on || 4 * QM_NW * 16 * S <= 49152) {', 'if constexpr (!QStage<T>::on || 4 * QNW<T>::v * 16 * S <= 49152) {')
open(p, 'w', encoding='utf-8', newline='\n').write(s); print('ok', s.count('QM_NW'))
p = 'qmma_test.cu'; t = open(p, encoding='utf-8').read()
t += r'''
// v14: pure DRAM read of `bytes` (grid-stride 16 B loads), per-launch event timing like faie_qmma_time; per[i] ms
API int faie_read_time(size_t bytes, int iters, int blocks, float * per) {
    int copies = (int) ((256ull << 20) / bytes) + 1; if (copies > 64) copies = 64;
    uint8_t * d; uint32_t * o;
    if (cudaMalloc(&d, bytes * copies) || cudaMalloc(&o, 4)) return -2;
    cudaMemset(d, 1, bytes * copies);
    cudaEvent_t * ev = (cudaEvent_t *) malloc(sizeof(cudaEvent_t) * (iters + 1));
    for (int i = 0; i <= iters; ++i) cudaEventCreate(&ev[i]);
    k_read<<<blocks, 256>>>((const uint4 *) d, bytes / 16, o);
    cudaEventRecord(ev[0]);
    for (int i = 0; i < iters; ++i) { k_read<<<blocks, 256>>>((const uint4 *) (d + (size_t) (i % copies) * bytes), bytes / 16, o); cudaEventRecord(ev[i + 1]); }
    cudaEventSynchronize(ev[iters]);
    for (int i = 0; i < iters; ++i) cudaEventElapsedTime(&per[i], ev[i], ev[i + 1]);
    for (int i = 0; i <= iters; ++i) cudaEventDestroy(ev[i]);
    free(ev); cudaFree(d); cudaFree(o);
    return cudaGetLastError() ? -4 : 0;
}
'''
open(p, 'w', encoding='utf-8', newline='\n').write(t); print('test ok')
