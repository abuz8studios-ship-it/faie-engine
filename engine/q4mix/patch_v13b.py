p = 'faie_qmma.cuh'; s = open(p, encoding='utf-8').read()
a = '    else while (ks < 8 && ntiles * ks < f * qm_nsm() && nsb >= 4 * ks) ks *= 2;'
assert s.count(a) == 1
s = s.replace(a, '    else while (ks < 8 && 4 * ntiles * ks < f * qm_nsm() && nsb >= 4 * ks) ks *= 2;   // v13: tiny tensors only (A/B: ks 2 on 320-640 tiles cost 5-20%)')
s = s.replace('static const int f = [] { const char * e = getenv("QM_KSF"); return e ? atoi(e) : 3; }();', 'static const int f = [] { const char * e = getenv("QM_KSF"); return e ? atoi(e) : 1; }();')
s = s.replace('// v12 split-K factor from the shape and SM count only (never nt): double ks while the grid is under QM_KSF (default 3)\n// CTAs per SM', '// v12 split-K factor from the shape and SM count only (never nt): double ks while 4 x grid is under QM_KSF (default 1) x SMs,\n// i.e. only tiny tensors (48-row Q8_0: ks 8). Each CTA')
open(p, 'w', encoding='utf-8', newline='\n').write(s); print('ok')
