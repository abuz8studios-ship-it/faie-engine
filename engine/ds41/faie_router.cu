// Original FAIE BF16 router matmul; no activation quantization or output rounding.
#include "faie_quant_linear.cu"
__global__ void faie_router_kernel(const unsigned short* weights,const float* input,
    float* output,int rows,int columns) {
    __shared__ float sums[256];int r=blockIdx.x,v=blockIdx.y,lane=threadIdx.x;
    float sum=0.;
    for(int k=lane;k<columns;k+=256){
        float w=__uint_as_float(unsigned(weights[size_t(r)*columns+k])<<16);
        sum=__fadd_rn(sum,__fmul_rn(w,input[size_t(v)*columns+k]));
    }
    sums[lane]=sum;__syncthreads();
    for(int step=128;step;step/=2){if(lane<step)sums[lane]=__fadd_rn(sums[lane],sums[lane+step]);__syncthreads();}
    if(!lane)output[size_t(v)*rows+r]=sums[0];
}
FAIE_EXPORT int faie_router_upload(void* handle,const void* weights,size_t bytes,int rows,int columns) {
    if(!handle)return -1;auto* c=static_cast<FaieLinear*>(handle);std::lock_guard<std::mutex> guard(c->mutex);
    c->ready=false;
    if(!weights||rows<1||rows>c->max_rows/2||columns<1||columns>c->max_columns||bytes!=size_t(rows)*columns*2)return -3;
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);if(status!=cudaSuccess)return int(status);
    status=cudaSetDevice(c->device);if(status!=cudaSuccess)return int(status);
    status=cudaMemcpyAsync(c->weights,weights,bytes,cudaMemcpyHostToDevice,c->stream);
    cudaError_t completed=cudaStreamSynchronize(c->stream);if(status==cudaSuccess)status=completed;
    if(status==cudaSuccess){c->rows=rows;c->columns=columns;c->format=2;c->scale_rows=0;c->ready=true;}
    cudaError_t restored=cudaSetDevice(previous);if(restored!=cudaSuccess)c->ready=false;
    return int(status!=cudaSuccess?status:restored);
}
FAIE_EXPORT int faie_router_run(void* handle,const float* input,size_t count,float* output,size_t output_count,int vectors) {
    if(!handle||!input||!output)return -1;
    auto* c=static_cast<FaieLinear*>(handle);std::lock_guard<std::mutex> guard(c->mutex);
    if(!c->ready||c->format!=2)return -2;
    if(vectors<1||vectors>c->max_vectors||count!=size_t(vectors)*c->columns||output_count!=size_t(vectors)*c->rows)return -3;
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);if(status!=cudaSuccess)return int(status);
    status=cudaSetDevice(c->device);if(status!=cudaSuccess)return int(status);
    status=cudaMemcpyAsync(c->input,input,count*sizeof(float),cudaMemcpyHostToDevice,c->stream);
    if(status==cudaSuccess){
        faie_router_kernel<<<dim3(c->rows,vectors),256,0,c->stream>>>(reinterpret_cast<unsigned short*>(c->weights),c->input,c->output,c->rows,c->columns);
        status=cudaGetLastError();
    }
    if(status==cudaSuccess)status=cudaMemcpyAsync(output,c->output,output_count*sizeof(float),cudaMemcpyDeviceToHost,c->stream);
    cudaError_t completed=cudaStreamSynchronize(c->stream);if(status==cudaSuccess)status=completed;
    cudaError_t restored=cudaSetDevice(previous);return int(status!=cudaSuccess?status:restored);
}
