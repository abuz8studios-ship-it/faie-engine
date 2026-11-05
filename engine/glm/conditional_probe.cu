#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
static bool g_cond_wait = getenv("G2_COND_WAIT") && atoi(getenv("G2_COND_WAIT"));
static void cond_check(cudaError_t error) {
    if (error == cudaSuccess) return;
    printf("FAIL conditional wait graph: %s\n", cudaGetErrorString(error));
    fflush(stdout);
    std::_Exit(2);
}
template<class Launch> static bool conditional_wait(cudaStream_t stream, cudaStream_t body_stream, Launch launch) {
    if (!g_cond_wait) return false;
    cudaStreamCaptureStatus status; cudaGraph_t graph;
    const cudaGraphNode_t * deps = nullptr; const cudaGraphEdgeData * edges = nullptr; size_t count = 0;
    cond_check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, &edges, &count));
    if (status != cudaStreamCaptureStatusActive) return false;
    cudaGraphConditionalHandle handle;
    cond_check(cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault));
    cudaGraphNodeParams params = {};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle; params.conditional.type = cudaGraphCondTypeWhile; params.conditional.size = 1;
    cudaGraphNode_t node;
    cond_check(cudaGraphAddNode(&node, graph, deps, edges, count, &params));
    cond_check(cudaStreamBeginCaptureToGraph(body_stream, params.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                             cudaStreamCaptureModeThreadLocal));
    launch(handle, body_stream);
    cond_check(cudaStreamEndCapture(body_stream, nullptr));
    cond_check(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, 0));
    return true;
}


__global__ void step(unsigned* value,cudaGraphConditionalHandle handle){ if(atomicAdd(value,1)>=2)cudaGraphSetConditional(handle,0); }
int main(){cudaStream_t parent,body;cudaStreamCreateWithFlags(&parent,cudaStreamNonBlocking);cudaStreamCreateWithFlags(&body,cudaStreamNonBlocking);unsigned* device;cudaMalloc(&device,4);unsigned* host;cudaMallocHost(&host,4);cudaStreamBeginCapture(parent,cudaStreamCaptureModeThreadLocal);cudaMemsetAsync(device,0,4,parent);if(!conditional_wait(parent,body,[&](cudaGraphConditionalHandle h,cudaStream_t b){step<<<1,1,0,b>>>(device,h);}))return 3;cudaMemcpyAsync(host,device,4,cudaMemcpyDeviceToHost,parent);cudaGraph_t graph;cond_check(cudaStreamEndCapture(parent,&graph));cudaGraphExec_t exec;cond_check(cudaGraphInstantiate(&exec,graph,0));for(int i=0;i<3;++i){cond_check(cudaGraphLaunch(exec,parent));cond_check(cudaStreamSynchronize(parent));printf("conditional loop count=%u\n",*host);if(*host!=3)return 4;}return 0;}
