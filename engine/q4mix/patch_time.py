p = 'qmma_test.cu'; s = open(p, encoding='utf-8').read()
add = r'''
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
'''
s = s.replace('// accumulate check: y_out = y_in + W x16', add + '\n// accumulate check: y_out = y_in + W x16', 1)
open(p, 'w', encoding='utf-8', newline='\n').write(s); print('ok')
