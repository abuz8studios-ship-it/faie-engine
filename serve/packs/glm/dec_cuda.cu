// S1-CUDA-3d: GLM decoder on GPU (stream-mean + RMS + lm_head + top-1).
// RMS variance in fp64 (matches numpy f64 path exactly). One token block.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <vector>

#define NS 4
#define DD 4096
#define VV 154880

__global__ void k_dec_tok(const float* __restrict__ streams, const float* __restrict__ norm,
                          const float* __restrict__ head, float* __restrict__ logits,
                          int* __restrict__ top1, int T) {
    int t = blockIdx.x;
    int r = threadIdx.x;
    if (t >= T || r >= 256) return;
    __shared__ float hn[DD];
    __shared__ double var;
    const float* st = streams + (size_t)t * NS * DD;
    // mean over 4 streams, cooperative
    for (int i = r; i < DD; i += 256)
        hn[i] = (st[i] + st[DD + i] + st[2 * DD + i] + st[3 * DD + i]) * 0.25f;
    __syncthreads();
    // f64 variance (matches numpy), single thread (4096 MACs, trivial)
    if (r == 0) {
        double ss = 0;
        for (int i = 0; i < DD; i++) {
            double x = hn[i];
            ss += x * x;
        }
        var = ss / DD + 1e-5;
    }
    __syncthreads();
    float inv = (float)(1.0 / sqrt(var));
    for (int i = r; i < DD; i += 256) hn[i] = hn[i] * inv * norm[i];
    __syncthreads();
    // logits: 154880 outputs, 605 per thread (last covers remainder)
    for (int jj = 0; jj < 605; jj++) {
        int c = r * 605 + jj;
        if (c >= VV) break;
        float acc = 0;
        const float* hr = head + (size_t)c * DD;
        for (int i = 0; i < DD; i++) acc += hn[i] * hr[i];
        logits[(size_t)t * VV + c] = acc;
    }
    __syncthreads();
    if (r == 0) {
        const float* lg = logits + (size_t)t * VV;
        int bi = 0;
        float bv = lg[0];
        for (int c = 1; c < VV; c++) {
            if (lg[c] > bv) { bv = lg[c]; bi = c; }
        }
        top1[t] = bi;
    }
}

// Q6-native decoder: norm path (same as k_dec_tok) + Q6 GEMV, grid (T*606, 256),
// 1 vocab row/thread. Follow with k_top1.
__global__ void k_dec_qk(const float* __restrict__ streams, const float* __restrict__ norm,
                         const uint8_t* __restrict__ head, float* __restrict__ logits, int T) {
    int b = blockIdx.x;
    int r = threadIdx.x;
    int t = b / 606, g = b % 606;
    if (t >= T || r >= 256) return;
    __shared__ float hn[DD];
    __shared__ double var;
    const float* st = streams + (size_t)t * NS * DD;
    for (int i = r; i < DD; i += 256)
        hn[i] = (st[i] + st[DD + i] + st[2 * DD + i] + st[3 * DD + i]) * 0.25f;
    __syncthreads();
    if (r == 0) {
        double ss = 0;
        for (int i = 0; i < DD; i++) {
            double x = hn[i];
            ss += x * x;
        }
        var = ss / DD + 1e-5;
    }
    __syncthreads();
    float inv = (float)(1.0 / sqrt(var));
    for (int i = r; i < DD; i += 256) hn[i] = hn[i] * inv * norm[i];
    __syncthreads();
    int c = g * 256 + r;
    if (c >= VV) return;
    const uint8_t* wr = head + (size_t)c * 16 * 210;
    float acc = 0;
    for (int bb = 0; bb < 16; bb++) acc += b_dot_q6_k(wr + (size_t)bb * 210, hn + bb * 256);
    logits[(size_t)t * VV + c] = acc;
}

__global__ void k_top1(const float* __restrict__ logits, int* __restrict__ top1, int T) {
    int t = blockIdx.x;
    int r = threadIdx.x;
    if (t >= T || r >= 256) return;
    __shared__ float bv[256];
    __shared__ int bi[256];
    const float* lg = logits + (size_t)t * VV;
    float myv = -1e30f;
    int myi = 0;
    for (int c = r; c < VV; c += 256) {
        if (lg[c] > myv) { myv = lg[c]; myi = c; }
    }
    bv[r] = myv;
    bi[r] = myi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (r < s && bv[r + s] > bv[r]) { bv[r] = bv[r + s]; bi[r] = bi[r + s]; }
        __syncthreads();
    }
    if (r == 0) top1[t] = bi[0];
}

static std::vector<float> read_npy(const char* path) {
    std::ifstream f(path, std::ios::binary);
    char magic[6];
    f.read(magic, 6);
    char ver[2];
    f.read(ver, 2);
    uint16_t hlen;
    f.read((char*)&hlen, 2);
    std::string h(hlen, 0);
    f.read(h.data(), hlen);
    auto sp = h.find("'shape': (");
    auto p = h.find('(', sp);
    auto q = h.find(')', p);
    std::string dims = h.substr(p + 1, q - p - 1) + ",";
    size_t n = 1, i = 0;
    while (i < dims.size()) {
        while (i < dims.size() && !isdigit(dims[i])) i++;
        size_t v = 0;
        bool any = false;
        while (i < dims.size() && isdigit(dims[i])) {
            v = v * 10 + (dims[i++] - '0');
            any = true;
        }
        if (any) n *= v;
    }
    std::vector<float> d(n);
    f.read((char*)d.data(), n * 4);
    return d;
}

int main(int argc, char** argv) {
    // streams norm head T -> logits.npy (top1 printed + .top1.npy int32)
    if (argc != 6) {
        printf("usage: %s streams norm head T logits.npy\n", argv[0]);
        return 1;
    }
    auto streams = read_npy(argv[1]);
    auto norm = read_npy(argv[2]);
    auto head = read_npy(argv[3]);
    int T = atoi(argv[4]);
    float *d_st, *d_n, *d_h, *d_lg;
    int* d_t1;
    cudaMalloc(&d_st, streams.size() * 4);
    cudaMalloc(&d_n, norm.size() * 4);
    cudaMalloc(&d_h, head.size() * 4);
    cudaMalloc(&d_lg, (size_t)T * VV * 4);
    cudaMalloc(&d_t1, (size_t)T * 4);
    cudaMemcpy(d_st, streams.data(), streams.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_n, norm.data(), norm.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_h, head.data(), head.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    k_dec_tok<<<T, 256>>>(d_st, d_n, d_h, d_lg, d_t1, T);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("T=%d kernel_ms=%.4f\n", T, ms);
    std::vector<float> lg((size_t)T * VV);
    std::vector<int> t1(T);
    cudaMemcpy(lg.data(), d_lg, lg.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(t1.data(), d_t1, t1.size() * 4, cudaMemcpyDeviceToHost);
    printf("top1:");
    for (int t = 0; t < T; t++) printf(" %d", t1[t]);
    printf("\n");
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(T) + ", " +
                      std::to_string(VV) + "), }";
    hdr += std::string(64 - (10 + hdr.size() + 1) % 64, ' ');
    hdr += '\n';
    std::ofstream f(argv[5], std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)hdr.size();
    f.write((char*)&hl, 2);
    f.write(hdr.data(), hdr.size());
    f.write((char*)lg.data(), lg.size() * 4);
    return 0;
}
