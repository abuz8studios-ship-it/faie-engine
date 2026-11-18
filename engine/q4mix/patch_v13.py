p = 'faie_qmma.cuh'; s = open(p, encoding='utf-8').read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:60]; s = s.replace(a, b)
rep('static inline int qm_occ(const void * fn) {', 'static inline int qm_occ(const void * fn, bool staged) {')
rep('    if (carve) cudaFuncSetAttribute(fn,', '    // v13: only cp.async-staged formats; the direct-read formats (Q6_K, Q3_K, IQ2/IQ3) need the L1 (v11 carveout-for-all cost them 1.4-3.5x)\n    if (carve == 2 || (carve == 1 && staged)) cudaFuncSetAttribute(fn,')
rep('static const int slots = qm_occ((const void *) k_qmma<T, N, MT>);', 'static const int slots = qm_occ((const void *) k_qmma<T, N, MT>, QStage<T>::on);')
open(p, 'w', encoding='utf-8', newline='\n').write(s); print('ok')
