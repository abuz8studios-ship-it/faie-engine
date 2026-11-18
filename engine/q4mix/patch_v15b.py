import re
p = 'faie_qmma.cuh'; s = open(p, encoding='utf-8').read()
n0 = len(re.findall(r'void deq8<(T_\w+)>\(const uint8_t \* b, int j0, float \* v\)', s))
s = re.sub(r'void deq8<(T_\w+)>\(const uint8_t \* b, int j0, float \* v\)', r'void deq8<\1>(const uint8_t * b, int j0, float * v, int sm)', s)
a = 'template <int T> __device__ __forceinline__ void deq8(const uint8_t * b, int j0, float * v);'
assert s.count(a) == 1; s = s.replace(a, '// sm (compile-time after inlining): 1 = IQ2/IQ3 grid tables from shared memory (kernel instances with NG >= 2), 0 = global/L1\ntemplate <int T> __device__ __forceinline__ void deq8(const uint8_t * b, int j0, float * v, int sm = 0);')
n1 = len(re.findall(r'void deqw<(T_\w+)>\(const uint8_t \* b, const QHdr<T_\w+> & H, int w, int q, float \* v\)', s))
s = re.sub(r'void deqw<(T_\w+)>\(const uint8_t \* b, const QHdr<(T_\w+)> & H, int w, int q, float \* v\)', r'void deqw<\1>(const uint8_t * b, const QHdr<\2> & H, int w, int q, float * v, int sm)', s)
a = 'template <int T> __device__ __forceinline__ void deqw(const uint8_t * b, const QHdr<T> & H, int w, int q, float * v) {\n    deq8<T>(b, w * 32 + 8 * q, v);'
assert s.count(a) == 1; s = s.replace(a, 'template <int T> __device__ __forceinline__ void deqw(const uint8_t * b, const QHdr<T> & H, int w, int q, float * v, int sm = 0) {\n    deq8<T>(b, w * 32 + 8 * q, v, sm);')
for g, sh in (('s_iq3xxs', 'g_iq3xxs'), ('s_iq3s', 'g_iq3s'), ('s_iq2xs', 'g_iq2xs'), ('s_iq2s', 'g_iq2s'), ('s_ksigns', 'g_ksigns')):
    # inside deq8 bodies: replace direct s_ table refs with a selected pointer
    s = s.replace(f'*(const uint32_t *) ({g} +', f'*(const uint32_t *) ((sm ? {g} : {sh}) +')
    s = s.replace(f'*(const uint2 *) ({g} +', f'*(const uint2 *) ((sm ? {g} : {sh}) +')
    s = s.replace(f'{g}[', f'(sm ? {g} : {sh})[')
# fix the table declarations / init that got rewritten
s = s.replace('__shared__ __align__(16) uint8_t (sm ? ', '__shared__ __align__(16) uint8_t (SMFIX ? ')
for g, sh, n in (('s_iq3xxs', 'g_iq3xxs', 1024), ('s_iq3s', 'g_iq3s', 2048), ('s_iq2xs', 'g_iq2xs', 4096), ('s_iq2s', 'g_iq2s', 8192), ('s_ksigns', 'g_ksigns', 128)):
    s = s.replace(f'__shared__ __align__(16) uint8_t (SMFIX ? {g} : {sh})[{n}];', f'__shared__ __align__(16) uint8_t {g}[{n}];')
assert 'SMFIX' not in s
# call sites in k_qmma
a = 'if (QK == 256) { deqw<T>(b0, H[m][0], w, q, v0); deqw<T>(b1, H[m][1], w, q, v1); }\n                else { deq8<T>(b0 + w * BB, 8 * q, v0); deq8<T>(b1 + w * BB, 8 * q, v1); }'
assert s.count(a) == 1
s = s.replace(a, 'if (QK == 256) { deqw<T>(b0, H[m][0], w, q, v0, NG >= 2); deqw<T>(b1, H[m][1], w, q, v1, NG >= 2); }\n                else { deq8<T>(b0 + w * BB, 8 * q, v0, NG >= 2); deq8<T>(b1 + w * BB, 8 * q, v1, NG >= 2); }')
a = '    if (threadIdx.x < 16) g_skv[threadIdx.x] = c_kv4[threadIdx.x];\n    qm_tables_init<T>();\n    __syncthreads();\n'
assert s.count(a) == 2
i = s.index(a); s = s[:i] + '    if (threadIdx.x < 16) g_skv[threadIdx.x] = c_kv4[threadIdx.x];\n    if constexpr (NG >= 2) qm_tables_init<T>();   // v15: shared grid tables only where L1 thrashed (nt > 8)\n    __syncthreads();\n' + s[i + len(a):]
s = s.replace(a, '    if (threadIdx.x < 16) g_skv[threadIdx.x] = c_kv4[threadIdx.x];\n    __syncthreads();\n')
open(p, 'w', encoding='utf-8', newline='\n').write(s); print('ok', n0, n1)
