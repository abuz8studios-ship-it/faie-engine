// Probe: can a GPU read the memory-mapped GGUF in place (cudaHostRegister on the file view, zero-copy over PCIe), and
// at what rate? Also the rate of the same read from a cudaHostAlloc'ed pinned buffer, for comparison.
//   probe_zerocopy.exe [MB = 1024] [device = 0]
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

__global__ void k_sum(const uint4 * __restrict__ p, size_t n, unsigned * out) {
    unsigned a = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) *out = a;
}

static double rate(const void * dptr, size_t bytes, unsigned * out) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    k_sum<<<680, 512>>>((const uint4 *) dptr, bytes / 16, out);   // warm
    cudaEventRecord(e0);
    for (int r = 0; r < 3; ++r) k_sum<<<680, 512>>>((const uint4 *) dptr, bytes / 16, out);
    cudaEventRecord(e1);
    if (cudaEventSynchronize(e1) != cudaSuccess) return -1;
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    return 3.0 * bytes / (ms * 1e-3) / 1e9;
}

int main(int argc, char ** argv) {
    const size_t mb = argc > 1 ? atoll(argv[1]) : 1024, bytes = mb << 20;
    const int dev = argc > 2 ? atoi(argv[2]) : 0;
    cudaSetDevice(dev);
    cudaSetDeviceFlags(cudaDeviceMapHost);
    unsigned * out;
    cudaMalloc(&out, 4);
    const char * path = "E:\\ABU\\MODELS\\llm\\glm-5.3-flash-uncensored\\Q3_K_M_fixed\\GLM-5.3-Flash-Uncensored-Q3_K_M-00002-of-00004.gguf";
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    uint8_t * base = (uint8_t *) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!base) { printf("map failed %lu\n", GetLastError()); return 1; }
    uint8_t * p = base + (1ull << 30);   // 1 GiB in (page aligned)
    volatile uint64_t sink = 0;
    for (size_t o = 0; o < bytes; o += 4096) sink += p[o];   // resident in RAM first
    cudaError_t e = cudaHostRegister(p, bytes, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
    printf("cudaHostRegister(file view, %zu MB, mapped|readonly): %s\n", mb, cudaGetErrorString(e));
    if (e != cudaSuccess) {
        cudaGetLastError();
        e = cudaHostRegister(p, bytes, cudaHostRegisterMapped);
        printf("cudaHostRegister(file view, mapped): %s\n", cudaGetErrorString(e));
    }
    if (e == cudaSuccess) {
        void * d = nullptr;
        cudaHostGetDevicePointer(&d, p, 0);
        printf("GPU%d zero-copy read of the file view: %.1f GB/s\n", dev, rate(d, bytes, out));
        cudaHostUnregister(p);
    }
    cudaGetLastError();
    void * h = nullptr;
    if (cudaHostAlloc(&h, bytes, cudaHostAllocMapped) == cudaSuccess) {
        memcpy(h, p, bytes);
        void * d = nullptr;
        cudaHostGetDevicePointer(&d, h, 0);
        printf("GPU%d zero-copy read of cudaHostAlloc memory: %.1f GB/s\n", dev, rate(d, bytes, out));
        auto t0 = std::chrono::steady_clock::now();
        void * dv = nullptr;
        cudaMalloc(&dv, bytes);
        cudaMemcpy(dv, h, bytes, cudaMemcpyHostToDevice);
        printf("GPU%d cudaMemcpy H2D pinned: %.1f GB/s\n", dev,
               bytes / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 1e9);
        cudaFreeHost(h);
    }
    return 0;
}
