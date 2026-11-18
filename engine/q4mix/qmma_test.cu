// Test DLL for faie_qmma.cuh (the kernels the q4mix engine build includes). 2026-11-17, Grok Bot.
#include "faie_qmma.cuh"
#define API extern "C" __declspec(dllexport)
#ifndef QM_TILE_DEFAULT
#define QM_TILE_DEFAULT 0
#endif
// v11: QM_TILE=1 (env, or build default) repacks W tile-major on the device after upload and calls qm_gemm with tm 1
static int qt_tile() { static const int v = [] { const char * e = getenv("QM_TILE"); return e ? atoi(e) : QM_TILE_DEFAULT; }(); return v; }
static int qt_upload(int type, uint8_t * dW, const uint8_t * W, size_t wbytes, int rows, int cols) {   // returns tm
    if (!qt_tile()) { cudaMemcpy(dW, W, wbytes, cudaMemcpyHostToDevice); return 0; }
    uint8_t * tmp = nullptr; if (cudaMalloc(&tmp, wbytes)) return -1;
    cudaMemcpy(tmp, W, wbytes, cudaMemcpyHostToDevice);
    int tm = qm_repack_tm(type, tmp, dW, rows, cols, 0);
    if (tm == 0) cudaMemcpy(dW, tmp, wbytes, cudaMemcpyDeviceToDevice);
    cudaDeviceSynchronize(); cudaFree(tmp);
    return tm < 0 ? -1 : tm;
}

// y[nt][rows] = W x16[nt] (accumulate=0), x16 host fp16 [8*ceil(nt/8)][cols] (pad rows zero). iters > 0: also time
// launches rotating over > 256 MiB of W copies (DRAM, not L2); *ms = mean.
API int faie_qmma_test(int type, const uint8_t * W, int rows, int cols, const void * x16, int nt, float * y, int iters, float * ms) {
    int qk, bb; if (qm_block_info(type, qk, bb)) return -1;
    const size_t wbytes = (size_t) rows * (cols / qk) * bb, xrows = (size_t) (nt + 7) / 8 * 8;
    int copies = iters ? (int) ((256ull << 20) / wbytes) + 1 : 1; if (copies > 64) copies = 64;
    uint8_t * dW = nullptr; __half * dx = nullptr; float * dy = nullptr;
    if (cudaMalloc(&dW, wbytes * copies) || cudaMalloc(&dx, xrows * cols * 2) || cudaMalloc(&dy, (size_t) nt * rows * 4)) return -2;
    int tm = 0;
    for (int c = 0; c < copies; ++c) { tm = qt_upload(type, dW + c * wbytes, W, wbytes, rows, cols); if (tm < 0) return -6; }
    cudaMemcpy(dx, x16, xrows * cols * 2, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0, (size_t) nt * rows * 4);
    int rc = qm_gemm(type, dW, rows, cols, dx, dy, nt, 0, 0, tm);
    if (rc || cudaDeviceSynchronize()) { cudaFree(dW); cudaFree(dx); cudaFree(dy); return rc ? -5 : -3; }
    cudaMemcpy(y, dy, (size_t) nt * rows * 4, cudaMemcpyDeviceToHost);
    if (iters) {
        cudaEvent_t a, e; cudaEventCreate(&a); cudaEventCreate(&e);
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) qm_gemm(type, dW + (size_t) (i % copies) * wbytes, rows, cols, dx, dy, nt, 0, 0, tm);
        cudaEventRecord(e); cudaEventSynchronize(e);
        float t = 0; cudaEventElapsedTime(&t, a, e); *ms = t / iters;
        cudaEventDestroy(a); cudaEventDestroy(e);
    }
    cudaFree(dW); cudaFree(dx); cudaFree(dy);
    return cudaGetLastError() ? -4 : 0;
}


// v12 timing: iters launches, an event between each, rotating > 256 MiB of W copies; per[i] = ms of launch i. Under a
// time-sliced shared GPU (other processes), min over launches is the uncontended kernel time.
API int faie_qmma_time(int type, const uint8_t * W, int rows, int cols, const void * x16, int nt, int iters, float * per) {
    int qk, bb; if (qm_block_info(type, qk, bb)) return -1;
    const size_t wbytes = (size_t) rows * (cols / qk) * bb, xrows = (size_t) (nt + 7) / 8 * 8;
    int copies = (int) ((256ull << 20) / wbytes) + 1; if (copies > 64) copies = 64;
    uint8_t * dW = nullptr; __half * dx = nullptr; float * dy = nullptr;
    if (cudaMalloc(&dW, wbytes * copies) || cudaMalloc(&dx, xrows * cols * 2) || cudaMalloc(&dy, (size_t) nt * rows * 4)) return -2;
    int tm = 0;
    for (int c = 0; c < copies; ++c) { tm = qt_upload(type, dW + c * wbytes, W, wbytes, rows, cols); if (tm < 0) return -6; }
    cudaMemcpy(dx, x16, xrows * cols * 2, cudaMemcpyHostToDevice);
    cudaEvent_t * ev = (cudaEvent_t *) malloc(sizeof(cudaEvent_t) * (iters + 1));
    for (int i = 0; i <= iters; ++i) cudaEventCreate(&ev[i]);
    qm_gemm(type, dW, rows, cols, dx, dy, nt, 0, 0, tm);
    cudaEventRecord(ev[0]);
    for (int i = 0; i < iters; ++i) { qm_gemm(type, dW + (size_t) (i % copies) * wbytes, rows, cols, dx, dy, nt, 0, 0, tm); cudaEventRecord(ev[i + 1]); }
    cudaEventSynchronize(ev[iters]);
    for (int i = 0; i < iters; ++i) cudaEventElapsedTime(&per[i], ev[i], ev[i + 1]);
    for (int i = 0; i <= iters; ++i) cudaEventDestroy(ev[i]);
    free(ev); cudaFree(dW); cudaFree(dx); cudaFree(dy);
    return cudaGetLastError() ? -4 : 0;
}

// accumulate check: y_out = y_in + W x16
API int faie_qmma_acc_test(int type, const uint8_t * W, int rows, int cols, const void * x16, int nt, float * y) {
    int qk, bb; if (qm_block_info(type, qk, bb)) return -1;
    const size_t wbytes = (size_t) rows * (cols / qk) * bb, xrows = (size_t) (nt + 7) / 8 * 8;
    uint8_t * dW; __half * dx; float * dy;
    if (cudaMalloc(&dW, wbytes) || cudaMalloc(&dx, xrows * cols * 2) || cudaMalloc(&dy, (size_t) nt * rows * 4)) return -2;
    const int tm = qt_upload(type, dW, W, wbytes, rows, cols); if (tm < 0) return -6;
    cudaMemcpy(dx, x16, xrows * cols * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y, (size_t) nt * rows * 4, cudaMemcpyHostToDevice);
    int rc = qm_gemm(type, dW, rows, cols, dx, dy, nt, 1, 0, tm);
    cudaDeviceSynchronize(); cudaMemcpy(y, dy, (size_t) nt * rows * 4, cudaMemcpyDeviceToHost);
    cudaFree(dW); cudaFree(dx); cudaFree(dy);
    return rc ? -5 : (cudaGetLastError() ? -4 : 0);
}

API int faie_qembed_test(int type, const uint8_t * tok, size_t tok_bytes, int n, const int * ids, int nids, float * x) {
    uint8_t * dt; int * di; float * dx;
    if (cudaMalloc(&dt, tok_bytes) || cudaMalloc(&di, nids * 4) || cudaMalloc(&dx, (size_t) nids * n * 4)) return -2;
    cudaMemcpy(dt, tok, tok_bytes, cudaMemcpyHostToDevice); cudaMemcpy(di, ids, nids * 4, cudaMemcpyHostToDevice);
    int rc = qm_embed(type, di, dt, dx, n, nids, 0);
    cudaDeviceSynchronize(); cudaMemcpy(x, dx, (size_t) nids * n * 4, cudaMemcpyDeviceToHost);
    cudaFree(dt); cudaFree(di); cudaFree(dx);
    return rc ? -5 : (cudaGetLastError() ? -4 : 0);
}

// DRAM read ceiling for comparison: every byte of W read once with 16-byte loads (grid-stride), result XOR-folded.
__global__ void k_read(const uint4 * __restrict__ p, size_t n, uint32_t * out) {
    uint32_t a = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldcs(p + i); a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x9e3779b9u) out[0] = a;
}
API int faie_read_test(size_t bytes, int iters, int blocks, float * ms) {
    int copies = (int) ((256ull << 20) / bytes) + 1; if (copies > 64) copies = 64;
    uint8_t * d; uint32_t * o;
    if (cudaMalloc(&d, bytes * copies) || cudaMalloc(&o, 4)) return -2;
    cudaMemset(d, 1, bytes * copies);
    cudaEvent_t a, e; cudaEventCreate(&a); cudaEventCreate(&e);
    k_read<<<blocks, 256>>>((const uint4 *) d, bytes / 16, o);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) k_read<<<blocks, 256>>>((const uint4 *) (d + (size_t) (i % copies) * bytes), bytes / 16, o);
    cudaEventRecord(e); cudaEventSynchronize(e);
    float t = 0; cudaEventElapsedTime(&t, a, e); *ms = t / iters;
    cudaFree(d); cudaFree(o);
    return cudaGetLastError() ? -4 : 0;
}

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
