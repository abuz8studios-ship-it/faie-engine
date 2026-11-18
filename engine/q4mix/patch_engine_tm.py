p = 'faie2_q4mix_experiment.cu'; s = open(p, encoding='utf-8').read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]; s = s.replace(a, b)
rep('struct QMixPart { const uint8_t * w = nullptr; int rows = 0, type = 0; };',
    'struct QMixPart { const uint8_t * w = nullptr; int rows = 0, type = 0, tm = 0; };   // tm 1: tile-major (qm_repack_tm)')
rep('''        CK(cudaMemcpy(d, t.host, t.nbytes, cudaMemcpyHostToDevice));
        q.parts[i].w = d; q.parts[i].rows = rows[i]; q.parts[i].type = t.type;''',
'''        // 2026-11-18 (v13): staged formats are repacked tile-major at load (same bytes; each warp's 16 x S chunk is
        // contiguous). FAIE2_QM_TILE=0 keeps the raw GGUF layout. Values are identical either way (gate v11/v13).
        static const int qm_tile = [] { const char * v = getenv("FAIE2_QM_TILE"); return v ? atoi(v) : 1; }();
        int tm = 0;
        if (qm_tile) {
            if (t.nbytes > e.stage_bytes) {
                if (e.stage) cudaFree(e.stage);
                CK(cudaMalloc(&e.stage, t.nbytes));
                e.stage_bytes = t.nbytes;
            }
            CK(cudaMemcpy(e.stage, t.host, t.nbytes, cudaMemcpyHostToDevice));
            tm = qm_repack_tm(t.type, e.stage, d, rows[i], cols, 0);
            if (tm < 0) FAIL(names[i] + ": tile repack failed");
            if (tm == 0) CK(cudaMemcpy(d, e.stage, t.nbytes, cudaMemcpyDeviceToDevice));
            CK(cudaDeviceSynchronize());
        } else CK(cudaMemcpy(d, t.host, t.nbytes, cudaMemcpyHostToDevice));
        q.parts[i].w = d; q.parts[i].rows = rows[i]; q.parts[i].type = t.type; q.parts[i].tm = tm;''')
rep('qm_gemm(p.type, p.w, p.rows, q.cols, e.x16, it->second, nt, accumulate ? 1 : 0, s)', 'qm_gemm(p.type, p.w, p.rows, q.cols, e.x16, it->second, nt, accumulate ? 1 : 0, s, p.tm)')
open(p, 'w', encoding='utf-8', newline='\n').write(s); print('ok')
