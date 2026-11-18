"""cb patch (2026-11-18 Grok Bot): continuous batching. A 'forced' lane prefills its next <=8 prompt tokens inside a
lanes spec step (mixed step), so a finished lane takes a new request without stalling the others. Additive: the
existing spec/forward paths and their graphs are unchanged; the mixed step has its own graphs (graph_lmix)."""
import re, sys
F = r"E:\ABU\FAIE2\engine\faie2_q4mix_experiment.cu"
s = open(F, encoding="utf-8").read()
def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (old[:60], s.count(old)); s = s.replace(old, new)
rep("cudaGraphExec_t graph_lfwd[MAXL + 1] = {}, graph_lspec[MAXL + 1] = {};   // per active lane count\n",
    "cudaGraphExec_t graph_lfwd[MAXL + 1] = {}, graph_lspec[MAXL + 1] = {};   // per active lane count\n"
    "    cudaGraphExec_t graph_lmix[MAXL + 1] = {};   // cb: mixed spec step (forced prefill lanes), per active lane count\n"
    "    int * d_force = nullptr;       // cb: [MAXL] n forced | [MAXL] next anchor | [MAXL * 8] forced tokens\n"
    "    int * h_force = nullptr;       // cb: pinned staging of d_force\n")
rep("            if (graph_lspec[n]) { cudaGraphExecDestroy(graph_lspec[n]); graph_lspec[n] = nullptr; }\n",
    "            if (graph_lspec[n]) { cudaGraphExecDestroy(graph_lspec[n]); graph_lspec[n] = nullptr; }\n"
    "            if (graph_lmix[n]) { cudaGraphExecDestroy(graph_lmix[n]); graph_lmix[n] = nullptr; }\n")
rep("        if (h_lane) cudaFreeHost(h_lane);\n", "        if (h_lane) cudaFreeHost(h_lane);\n        if (h_force) cudaFreeHost(h_force);\n")
rep("dalloc(*e, &e->d_hold, MAXL) ||", "dalloc(*e, &e->d_hold, MAXL) || dalloc(*e, &e->d_force, 10 * MAXL) ||")
rep("    CK(cudaMallocHost(&e->h_lane, 4 * MAXL * sizeof(int)));\n",
    "    CK(cudaMallocHost(&e->h_lane, 4 * MAXL * sizeof(int)));\n"
    "    CK(cudaMallocHost(&e->h_force, 10 * MAXL * sizeof(int)));\n"
    "    CK(cudaMemset(e->d_force, 0, 10 * MAXL * sizeof(int)));\n")
kern = '''
// --- cb (continuous batching, 2026-11-18): forced lanes in a mixed spec step ---
// force = [MAXL] n | [MAXL] anchor | [MAXL * 8] tokens. A lane with n > 0 runs its next n prompt tokens through the
// verify forward (padded with id 0, as faie2_lanes_forward does), commits exactly n and takes 'anchor' as its next
// anchor; its draft and accept results are discarded. Lanes with n == 0 are untouched.   grid x = lane
__global__ void k_force_tokens(const int * __restrict__ force, int * __restrict__ tokens) {
    PDL_ENTRY();
    const int l = blockIdx.x, t = threadIdx.x, n = force[l];
    if (n > 0 && t < LANE_ROWS) tokens[l * LANE_ROWS + t] = t < n ? force[2 * MAXL + l * LANE_ROWS + t] : 0;
}
__global__ void k_force_accept(const int * __restrict__ force, int * __restrict__ d_ncommit, int * __restrict__ out) {
    PDL_ENTRY();
    const int l = blockIdx.x, n = force[l];
    if (threadIdx.x || n <= 0) return;
    d_ncommit[l] = n;
    out[l * (1 + 2 * MAXT)] = 1;
    out[l * (1 + 2 * MAXT) + 1] = 0;
}
__global__ void k_force_anchor(const int * __restrict__ force, int * __restrict__ d_anchor) {
    PDL_ENTRY();
    const int l = blockIdx.x;
    if (threadIdx.x == 0 && force[l] > 0) d_anchor[l] = force[MAXL + l];
}

__global__ void k_set_int('''
rep("\n__global__ void k_set_int(", kern)
enq = '''
// cb: one mixed step for L lanes = draft -> forced tokens -> verify forward -> accept (forced lanes overridden) ->
// commit -> inject -> next anchors (forced lanes overridden). Same kernels and order as enqueue_draft + enqueue_verify.
static void enqueue_spec_mix(Engine & e, int L) {
    const int nt = L * LANE_ROWS;
    enqueue_draft(e, L);
    launch(k_force_tokens, dim3(L), dim3(32), 0, e.stream, (const int *) e.d_force, e.d_tokens);
    enqueue_forward(e, nt, true, L);
    launch(k_argmax_part, dim3(AM_PARTS, nt), dim3(256), 0, e.stream, e.logits, e.am_pv, e.am_pi);
    launch(k_accept, dim3(L), dim3(64), 0, e.stream, e.am_pv, e.am_pi, e.d_tokens, LANE_ROWS, e.d_ncommit, e.d_out, (const int *) e.d_hold);
    launch(k_force_accept, dim3(L), dim3(32), 0, e.stream, (const int *) e.d_force, e.d_ncommit, e.d_out);
    enqueue_commit(e, L);
    enqueue_inject(e, nt, L);
    launch(k_next_anchor, dim3(L), dim3(32), 0, e.stream, e.d_out, e.d_anchor, (const int *) e.d_hold);
    launch(k_force_anchor, dim3(L), dim3(32), 0, e.stream, (const int *) e.d_force, e.d_anchor);
}

// ---------------------------------------------------------------------------------------------
// C API
'''
rep("\n// ---------------------------------------------------------------------------------------------\n// C API\n", enq)
api = '''
// cb: lanes spec step where some lanes prefill instead (continuous batching). force_n [lanes] 0..8 (0 = normal lane),
// force_tok [lanes][8], force_anchor [lanes] (the lane's next anchor once these tokens are in; only read when
// force_n > 0). Forced lanes report n_emit 0. hold as in faie2_lanes_spec_step (a lane cannot be held and forced).
FAIE2_API int faie2_lanes_spec_step_mix(int * emit, int * n_emit, const int * hold, const int * force_n, const int * force_tok,
                                        const int * force_anchor) {
    Engine * e = g_eng;
    if (!e || !e->df) FAIL("load the target and the drafter first");
    auto t0 = std::chrono::steady_clock::now();
    const int L = e->active, W = 1 + 2 * MAXT;
    for (int l = 0; l < L; ++l) {
        const int n = force_n ? force_n[l] : 0;
        if (n < 0 || n > LANE_ROWS) FAIL("force_n per lane must be 0..8");
        if (n && hold && hold[l]) FAIL("a lane cannot be held and forced");
        if (n && (force_anchor[l] < 0 || force_anchor[l] >= VOCAB)) FAIL("forced anchor out of range");
        e->h_force[l] = n;
        e->h_force[MAXL + l] = n ? force_anchor[l] : 0;
        for (int t = 0; t < LANE_ROWS; ++t) {
            const int id = n && t < n ? force_tok[l * LANE_ROWS + t] : 0;
            if (id < 0 || id >= VOCAB) FAIL("forced token id out of range");
            e->h_force[2 * MAXL + l * LANE_ROWS + t] = id;
        }
    }
    if (lanes_stage(*e, hold)) return -1;
    CK(cudaMemcpyAsync(e->d_force, e->h_force, 10 * MAXL * sizeof(int), cudaMemcpyHostToDevice, e->stream));
    if (run_maybe_graph(*e, e->graph_lmix[L], [&]() { enqueue_spec_mix(*e, L); })) return -1;
    CK(cudaEventRecord(e->ev1, e->stream));
    CK(cudaMemcpyAsync(e->h_out, e->d_out, L * W * sizeof(int), cudaMemcpyDeviceToHost, e->stream));
    CK(cudaStreamSynchronize(e->stream));
    CK(cudaEventElapsedTime(&e->last_ms, e->ev0, e->ev1));
    for (int l = 0; l < L; ++l) {
        const int f = e->h_force[l];
        if (f) { n_emit[l] = 0; e->np(l) += f; continue; }
        const int n = e->h_out[l * W];
        if (n < 1 || n > 8) FAIL("accept produced an invalid count");
        n_emit[l] = n;
        for (int i = 0; i < n; ++i) emit[l * LANE_ROWS + i] = e->h_out[l * W + 1 + i];
        if (!(hold && hold[l])) e->np(l) += n;
    }
    e->last_host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return 0;
}

// test hook: GPU ms of one part of a lanes step'''
rep("\n// test hook: GPU ms of one part of a lanes step", api)
open(F, "w", encoding="utf-8", newline="\n").write(s); print("patched")
