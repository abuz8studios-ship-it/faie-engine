// FAIE Bridge probe: the fastest GPU0 -> GPU1 path on Windows/WDDM without hardware P2P (the driver reports GNS).
//   bridge_probe.exe [src = 0] [dst = 1]
// Methods, each as a bandwidth sweep (256 KB .. 64 MB) and a small-message latency (64 KB = one row's residual hand-off,
// 1 MB = 16 rows):
//   (a) cudaMemcpyPeerAsync as-is (the driver stages it through host memory)
//   (b) pinned-host bounce, chunked and multi-buffered: src D2H of chunk i overlaps dst H2D of chunk i-1 (chunk 256 KB..8 MB,
//       2 or 3 buffers), cross-device ordering by events
//   (c) zero-copy: a kernel on src writes mapped pinned memory, a kernel on dst reads it through UVA (the engine's hand-off
//       box today: k_hop_out / k_hop_in), host-synchronized between them
//   (d) zero-copy with a device-side flag (the engine's exact protocol: system-scope release on src, acquire spin on dst),
//       src and dst kernels launched together; measured end to end per message
// Also: plain H2D / D2H pinned bandwidth per card (the promotion path's ceiling). Every number is one direction.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
using clk = std::chrono::steady_clock;
static double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

__global__ void k_put(const float4 * __restrict__ s, float4 * h, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) h[i] = s[i];
}
__global__ void k_get(const float4 * h, float4 * __restrict__ d, size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        d[i] = __ldcv((float4 *) &h[i]);
}
__device__ __forceinline__ void st_rel(unsigned * p, unsigned v) { asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ unsigned ld_acq(const unsigned * p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
// one block: the engine's hand-off kernels (1024 threads)
__global__ void __launch_bounds__(1024) k_put_flag(const float4 * __restrict__ s, float4 * h, size_t n, unsigned * flag, unsigned seq) {
    for (size_t i = threadIdx.x; i < n; i += 1024) h[i] = s[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) st_rel(flag, seq);
}
__global__ void __launch_bounds__(1024) k_get_flag(const float4 * h, float4 * __restrict__ d, size_t n, const unsigned * flag, unsigned seq) {
    if (threadIdx.x == 0)
        while ((int) (ld_acq(flag) - seq) < 0) __nanosleep(32);
    __syncthreads();
    for (size_t i = threadIdx.x; i < n; i += 1024) d[i] = __ldcv((float4 *) &h[i]);
}

struct Ctx { int s, d; float *bs, *bd; cudaStream_t ss, sd; };

static double run_peer(Ctx & c, size_t b, int reps) {
    CK(cudaMemcpyPeerAsync(c.bd, c.d, c.bs, c.s, b, c.ss));
    CK(cudaStreamSynchronize(c.ss));
    auto t = clk::now();
    for (int r = 0; r < reps; ++r) CK(cudaMemcpyPeerAsync(c.bd, c.d, c.bs, c.s, b, c.ss));
    CK(cudaStreamSynchronize(c.ss));
    return secs(t) / reps;
}

// bounce through nb pinned buffers of `chunk` bytes; src D2H chunk i, then dst H2D chunk i, buffer reuse guarded by events
static double run_bounce(Ctx & c, size_t b, size_t chunk, int nb, std::vector<char *> & hb, int reps) {
    std::vector<cudaEvent_t> ev_d2h(nb), ev_h2d(nb);
    for (int k = 0; k < nb; ++k) {
        CK(cudaSetDevice(c.s)); CK(cudaEventCreateWithFlags(&ev_d2h[k], cudaEventDisableTiming));
        CK(cudaSetDevice(c.d)); CK(cudaEventCreateWithFlags(&ev_h2d[k], cudaEventDisableTiming));
    }
    std::vector<bool> used(nb, false);
    auto once = [&] {
        const size_t nch = (b + chunk - 1) / chunk;
        for (size_t i = 0; i < nch; ++i) {
            const int k = (int) (i % nb);
            const size_t off = i * chunk, len = std::min(chunk, b - off);
            CK(cudaSetDevice(c.s));
            if (used[k]) CK(cudaStreamWaitEvent(c.ss, ev_h2d[k], 0));
            CK(cudaMemcpyAsync(hb[k], (char *) c.bs + off, len, cudaMemcpyDeviceToHost, c.ss));
            CK(cudaEventRecord(ev_d2h[k], c.ss));
            CK(cudaSetDevice(c.d));
            CK(cudaStreamWaitEvent(c.sd, ev_d2h[k], 0));
            CK(cudaMemcpyAsync((char *) c.bd + off, hb[k], len, cudaMemcpyHostToDevice, c.sd));
            CK(cudaEventRecord(ev_h2d[k], c.sd));
            used[k] = true;
        }
    };
    once();
    CK(cudaSetDevice(c.d)); CK(cudaStreamSynchronize(c.sd));
    auto t = clk::now();
    for (int r = 0; r < reps; ++r) once();
    CK(cudaSetDevice(c.d)); CK(cudaStreamSynchronize(c.sd));
    const double s = secs(t) / reps;
    for (int k = 0; k < nb; ++k) { cudaEventDestroy(ev_d2h[k]); cudaEventDestroy(ev_h2d[k]); }
    return s;
}

static double run_zc(Ctx & c, size_t b, float4 * box, int reps) {
    const size_t n = b / 16;
    auto once = [&] {
        CK(cudaSetDevice(c.s)); k_put<<<170, 512, 0, c.ss>>>((const float4 *) c.bs, box, n); CK(cudaStreamSynchronize(c.ss));
        CK(cudaSetDevice(c.d)); k_get<<<170, 512, 0, c.sd>>>(box, (float4 *) c.bd, n); CK(cudaStreamSynchronize(c.sd));
    };
    once();
    auto t = clk::now();
    for (int r = 0; r < reps; ++r) once();
    return secs(t) / reps;
}

static double run_zc_flag(Ctx & c, size_t b, float4 * box, unsigned * flag, unsigned & seq, int reps) {
    const size_t n = b / 16;
    auto once = [&] {
        ++seq;
        CK(cudaSetDevice(c.d)); k_get_flag<<<1, 1024, 0, c.sd>>>(box, (float4 *) c.bd, n, flag, seq);
        CK(cudaSetDevice(c.s)); k_put_flag<<<1, 1024, 0, c.ss>>>((const float4 *) c.bs, box, n, flag, seq);
        CK(cudaSetDevice(c.d)); CK(cudaStreamSynchronize(c.sd));
    };
    once();
    auto t = clk::now();
    for (int r = 0; r < reps; ++r) once();
    return secs(t) / reps;
}

int main(int argc, char ** argv) {
    Ctx c;
    c.s = argc > 1 ? atoi(argv[1]) : 0;
    c.d = argc > 2 ? atoi(argv[2]) : 1;
    const size_t MAXB = 64u << 20;
    int can = 0;
    cudaDeviceCanAccessPeer(&can, c.d, c.s);
    printf("GPU%d -> GPU%d, cudaDeviceCanAccessPeer = %d\n", c.s, c.d, can);
    CK(cudaSetDevice(c.s)); cudaSetDeviceFlags(cudaDeviceMapHost); CK(cudaMalloc(&c.bs, MAXB)); CK(cudaMemset(c.bs, 1, MAXB));
    CK(cudaStreamCreateWithFlags(&c.ss, cudaStreamNonBlocking));
    CK(cudaSetDevice(c.d)); cudaSetDeviceFlags(cudaDeviceMapHost); CK(cudaMalloc(&c.bd, MAXB));
    CK(cudaStreamCreateWithFlags(&c.sd, cudaStreamNonBlocking));
    std::vector<char *> hb(3);
    for (auto & p : hb) CK(cudaHostAlloc((void **) &p, 8u << 20, cudaHostAllocPortable));
    float4 * box;
    CK(cudaHostAlloc((void **) &box, MAXB, cudaHostAllocPortable | cudaHostAllocMapped));
    unsigned * flag;
    CK(cudaHostAlloc((void **) &flag, 256, cudaHostAllocPortable | cudaHostAllocMapped));
    *flag = 0;
    unsigned seq = 0;

    // plain pinned H2D / D2H per card (promotion ceiling)
    char * hp;
    CK(cudaHostAlloc((void **) &hp, MAXB, cudaHostAllocPortable));
    for (int dv : {c.s, c.d}) {
        CK(cudaSetDevice(dv));
        float * db = dv == c.s ? c.bs : c.bd;
        cudaStream_t st = dv == c.s ? c.ss : c.sd;
        CK(cudaMemcpyAsync(db, hp, MAXB, cudaMemcpyHostToDevice, st)); CK(cudaStreamSynchronize(st));
        auto t = clk::now();
        for (int r = 0; r < 5; ++r) CK(cudaMemcpyAsync(db, hp, MAXB, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        const double h2d = 5.0 * MAXB / secs(t) / 1e9;
        t = clk::now();
        for (int r = 0; r < 5; ++r) CK(cudaMemcpyAsync(hp, db, MAXB, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        printf("GPU%d pinned 64 MB: H2D %.1f GB/s, D2H %.1f GB/s\n", dv, h2d, 5.0 * MAXB / secs(t) / 1e9);
    }

    printf("\nbandwidth GPU%d -> GPU%d (GB/s)\n%10s %8s %8s %8s %8s %8s %8s %8s\n", c.s, c.d, "bytes", "peer", "bnc256K", "bnc1M",
           "bnc4M", "bnc8Mx3", "zc", "zc+flag");
    for (size_t b : {256u << 10, 1u << 20, 4u << 20, 16u << 20, 64u << 20}) {
        const int reps = b <= (1u << 20) ? 50 : 10;
        auto gb = [&](double s) { return b / s / 1e9; };
        printf("%9zuK %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f %8.2f\n", b >> 10, gb(run_peer(c, b, reps)),
               gb(run_bounce(c, b, 256u << 10, 2, hb, reps)), gb(run_bounce(c, b, 1u << 20, 2, hb, reps)),
               gb(run_bounce(c, b, 4u << 20, 2, hb, reps)), gb(run_bounce(c, b, 8u << 20, 3, hb, reps)),
               gb(run_zc(c, b, box, reps)), b <= (4u << 20) ? gb(run_zc_flag(c, b, box, flag, seq, reps)) : 0.0);
    }
    printf("\nlatency per message (us), GPU%d -> GPU%d\n%10s %8s %8s %8s %8s\n", c.s, c.d, "bytes", "peer", "bounce", "zc", "zc+flag");
    for (size_t b : {64u << 10, 1u << 20}) {
        const int reps = 200;
        printf("%9zuK %8.1f %8.1f %8.1f %8.1f\n", b >> 10, 1e6 * run_peer(c, b, reps),
               1e6 * run_bounce(c, b, b, 2, hb, reps), 1e6 * run_zc(c, b, box, reps),
               1e6 * run_zc_flag(c, b, box, flag, seq, reps));
    }
    return 0;
}
