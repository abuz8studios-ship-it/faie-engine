// Test DLL for faie_qmma.cuh (the kernels the q4mix engine build includes). 2026-11-17, Grok Bot.
#include "faie_qmma.cuh"
#define API extern "C" __declspec(dllexport)

// y[nt][rows] = W x16[nt] (accumulate=0), x16 host fp16 [8*ceil(nt/8)][cols] (pad rows zero). iters > 0: also time
// launches rotating over > 256 MiB of W copies (DRAM, not L2); *ms = mean.
API int faie_qmma_test(int type, const uint8_t * W, int rows, int cols, const void * x16, int nt, float * y, int iters, float * ms) {
    int qk, bb; if (qm_block_info(type, qk, bb)) return -1;
    const size_t wbytes = (size_t) rows * (cols / qk) * bb, xrows = (size_t) (nt + 7) / 8 * 8;
    int copies = iters ? (int) ((256ull << 20) / wbytes) + 1 : 1; if (copies > 64) copies = 64;
    uint8_t * dW = nullptr; __half * dx = nullptr; float * dy = nullptr;
    if (cudaMalloc(&dW, wbytes * copies) || cudaMalloc(&dx, xrows * cols * 2) || cudaMalloc(&dy, (size_t) nt * rows * 4)) return -2;
    for (int c = 0; c < copies; ++c) cudaMemcpy(dW + c * wbytes, W, wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x16, xrows * cols * 2, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0, (size_t) nt * rows * 4);
    int rc = qm_gemm(type, dW, rows, cols, dx, dy, nt, 0, 0);
    if (rc || cudaDeviceSynchronize()) { cudaFree(dW); cudaFree(dx); cudaFree(dy); return rc ? -5 : -3; }
    cudaMemcpy(y, dy, (size_t) nt * rows * 4, cudaMemcpyDeviceToHost);
    if (iters) {
        cudaEvent_t a, e; cudaEventCreate(&a); cudaEventCreate(&e);
        cudaEventRecord(a);
        for (int i = 0; i < iters; ++i) qm_gemm(type, dW + (size_t) (i % copies) * wbytes, rows, cols, dx, dy, nt, 0, 0);
        cudaEventRecord(e); cudaEventSynchronize(e);
        float t = 0; cudaEventElapsedTime(&t, a, e); *ms = t / iters;
        cudaEventDestroy(a); cudaEventDestroy(e);
    }
    cudaFree(dW); cudaFree(dx); cudaFree(dy);
    return cudaGetLastError() ? -4 : 0;
}

// accumulate check: y_out = y_in + W x16
API int faie_qmma_acc_test(int type, const uint8_t * W, int rows, int cols, const void * x16, int nt, float * y) {
    int qk, bb; if (qm_block_info(type, qk, bb)) return -1;
    const size_t wbytes = (size_t) rows * (cols / qk) * bb, xrows = (size_t) (nt + 7) / 8 * 8;
    uint8_t * dW; __half * dx; float * dy;
    if (cudaMalloc(&dW, wbytes) || cudaMalloc(&dx, xrows * cols * 2) || cudaMalloc(&dy, (size_t) nt * rows * 4)) return -2;
    cudaMemcpy(dW, W, wbytes, cudaMemcpyHostToDevice); cudaMemcpy(dx, x16, xrows * cols * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y, (size_t) nt * rows * 4, cudaMemcpyHostToDevice);
    int rc = qm_gemm(type, dW, rows, cols, dx, dy, nt, 1, 0);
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

// added 2026-11-18 for A/B only: per-launch event timing (same as v13 faie_qmma_time, raw layout)
API int faie_qmma_time(int type, const uint8_t * W, int rows, int cols, const void * x16, int nt, int iters, float * per) {
    int qk, bb; if (qm_block_info(type, qk, bb)) return -1;
    const size_t wbytes = (size_t) rows * (cols / qk) * bb, xrows = (size_t) (nt + 7) / 8 * 8;
    int copies = (int) ((256ull << 20) / wbytes) + 1; if (copies > 64) copies = 64;
    uint8_t * dW = nullptr; __half * dx = nullptr; float * dy = nullptr;
    if (cudaMalloc(&dW, wbytes * copies) || cudaMalloc(&dx, xrows * cols * 2) || cudaMalloc(&dy, (size_t) nt * rows * 4)) return -2;
    for (int c = 0; c < copies; ++c) cudaMemcpy(dW + c * wbytes, W, wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x16, xrows * cols * 2, cudaMemcpyHostToDevice);
    cudaEvent_t * ev = (cudaEvent_t *) malloc(sizeof(cudaEvent_t) * (iters + 1));
    for (int i = 0; i <= iters; ++i) cudaEventCreate(&ev[i]);
    qm_gemm(type, dW, rows, cols, dx, dy, nt, 0, 0);
    cudaEventRecord(ev[0]);
    for (int i = 0; i < iters; ++i) { qm_gemm(type, dW + (size_t) (i % copies) * wbytes, rows, cols, dx, dy, nt, 0, 0); cudaEventRecord(ev[i + 1]); }
    cudaEventSynchronize(ev[iters]);
    for (int i = 0; i < iters; ++i) cudaEventElapsedTime(&per[i], ev[i], ev[i + 1]);
    for (int i = 0; i <= iters; ++i) cudaEventDestroy(ev[i]);
    free(ev); cudaFree(dW); cudaFree(dx); cudaFree(dy);
    return cudaGetLastError() ? -4 : 0;
}
