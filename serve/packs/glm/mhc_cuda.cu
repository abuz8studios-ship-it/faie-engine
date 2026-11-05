// S1-CUDA-3c: GLM mHC hyper-connection on GPU (N=4 streams, D=4096).
// Coeff path (RMS/GEMV/sigmoid/softmax/Sinkhorn-20) in fp64: numpy uses
// f64 there and the bar is 1e-4 — free since the path is tiny (393K MACs).
// Collapsed output in fp32. One token per block, collapsed cooperative.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <fstream>
#include <string>
#include <vector>

#define NN 4
#define DD 4096
#define FD 16384
#define ITERS 20

__global__ void k_mhc_tok(const float* __restrict__ streams, const float* __restrict__ fn,
                          const float* __restrict__ base, const float* __restrict__ scale,
                          float* __restrict__ post, float* __restrict__ comb,
                          float* __restrict__ collapsed, int S) {
    int s = blockIdx.x;
    int r = threadIdx.x;
    if (s >= S || r >= 256) return;
    __shared__ double pre[NN], pst[NN], cb[NN][NN];
    __shared__ float col[DD];
    const float* st = streams + (size_t)s * NN * DD;
    if (r == 0) {
        // RMS over 16384 in fp64 (matches numpy f64 var path)
        double ss = 0;
        for (int i = 0; i < FD; i++) {
            double x = st[i];
            ss += x * x;
        }
        double inv = 1.0 / sqrt(ss / FD + 1e-5);
        double cw[24];
        for (int o = 0; o < 24; o++) {
            double acc = 0;
            const float* fr = fn + (size_t)o * FD;
            for (int i = 0; i < FD; i++) acc += st[i] * inv * fr[i];
            cw[o] = acc;
        }
        double sc0 = scale[0], sc1 = scale[1], sc2 = scale[2];
        for (int n = 0; n < NN; n++) {
            pre[n] = 1.0 / (1.0 + exp(-(cw[n] * sc0 + base[n]))) + 1e-6;
            pst[n] = 2.0 / (1.0 + exp(-(cw[NN + n] * sc1 + base[NN + n])));
        }
        double mx = -1e300;
        for (int a = 0; a < NN; a++)
            for (int b = 0; b < NN; b++) {
                cb[a][b] = cw[2 * NN + a * NN + b] * sc2 + base[2 * NN + a * NN + b];
                if (cb[a][b] > mx) mx = cb[a][b];
            }
        for (int a = 0; a < NN; a++) {
            double se = 0;
            for (int b = 0; b < NN; b++) { cb[a][b] = exp(cb[a][b] - mx); se += cb[a][b]; }
            for (int b = 0; b < NN; b++) cb[a][b] = cb[a][b] / se + 1e-6;
        }
        // Sinkhorn: col-norm, then (row,col) x (ITERS-1)
        for (int b = 0; b < NN; b++) {
            double cs = 0;
            for (int a = 0; a < NN; a++) cs += cb[a][b];
            for (int a = 0; a < NN; a++) cb[a][b] /= cs + 1e-6;
        }
        for (int it = 0; it < ITERS - 1; it++) {
            for (int a = 0; a < NN; a++) {
                double rs = 0;
                for (int b = 0; b < NN; b++) rs += cb[a][b];
                for (int b = 0; b < NN; b++) cb[a][b] /= rs + 1e-6;
            }
            for (int b = 0; b < NN; b++) {
                double cs = 0;
                for (int a = 0; a < NN; a++) cs += cb[a][b];
                for (int a = 0; a < NN; a++) cb[a][b] /= cs + 1e-6;
            }
        }
        for (int n = 0; n < NN; n++) post[(size_t)s * NN + n] = (float)pst[n];
        for (int a = 0; a < NN; a++)
            for (int b = 0; b < NN; b++) comb[((size_t)s * NN + a) * NN + b] = (float)cb[a][b];
    }
    __syncthreads();
    // collapsed[c] = sum_n pre[n]*streams[n,c], cooperative over c
    for (int jj = 0; jj < 16; jj++) {
        int c = r * 16 + jj;
        float acc = 0;
        for (int n = 0; n < NN; n++) acc += (float)pre[n] * st[(size_t)n * DD + c];
        col[c] = acc;
    }
    __syncthreads();
    for (int i = r; i < DD; i += 256) collapsed[(size_t)s * DD + i] = col[i];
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

static void write_npy(const char* path, const float* d, size_t n, int d0, int d1) {
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(d0) + ", " +
                      std::to_string(d1) + "), }";
    hdr += std::string(64 - (10 + hdr.size() + 1) % 64, ' ');
    hdr += '\n';
    std::ofstream f(path, std::ios::binary);
    f.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)hdr.size();
    f.write((char*)&hl, 2);
    f.write(hdr.data(), hdr.size());
    f.write((char*)d, n * 4);
}

int main(int argc, char** argv) {
    // streams fn base scale S -> post.npy comb.npy collapsed.npy (argv base + suffix)
    if (argc != 7) {
        printf("usage: %s streams fn base scale S outbase\n", argv[0]);
        return 1;
    }
    auto streams = read_npy(argv[1]);
    auto fn = read_npy(argv[2]);
    auto base = read_npy(argv[3]);
    auto scale = read_npy(argv[4]);
    int S = atoi(argv[5]);
    float *d_st, *d_fn, *d_base, *d_scale, *d_post, *d_comb, *d_col;
    cudaMalloc(&d_st, streams.size() * 4);
    cudaMalloc(&d_fn, fn.size() * 4);
    cudaMalloc(&d_base, base.size() * 4);
    cudaMalloc(&d_scale, scale.size() * 4);
    cudaMalloc(&d_post, (size_t)S * NN * 4);
    cudaMalloc(&d_comb, (size_t)S * NN * NN * 4);
    cudaMalloc(&d_col, (size_t)S * DD * 4);
    cudaMemcpy(d_st, streams.data(), streams.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_fn, fn.data(), fn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_base, base.data(), base.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_scale, scale.data(), scale.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    k_mhc_tok<<<S, 256>>>(d_st, d_fn, d_base, d_scale, d_post, d_comb, d_col, S);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("S=%d kernel_ms=%.4f\n", S, ms);
    std::vector<float> post((size_t)S * NN), comb((size_t)S * NN * NN), col((size_t)S * DD);
    cudaMemcpy(post.data(), d_post, post.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(comb.data(), d_comb, comb.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(col.data(), d_col, col.size() * 4, cudaMemcpyDeviceToHost);
    std::string b(argv[6]);
    write_npy((b + ".post.npy").c_str(), post.data(), post.size(), S, NN);
    write_npy((b + ".comb.npy").c_str(), comb.data(), comb.size(), S, NN * NN);
    write_npy((b + ".col.npy").c_str(), col.data(), col.size(), S, DD);
    return 0;
}
