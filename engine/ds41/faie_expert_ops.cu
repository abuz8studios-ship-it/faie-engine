// Original FAIE expert operations. Includes only our own previous primitives.
#include "faie_projection.cu"

// Reuse the bounded linear context. Activation quantization is followed by an
// F32 dot product: expert down-projections must not receive the BF16 store used
// by attention and expert up-projections.
FAIE_EXPORT int faie_expert_down(void* handle,const float* input,size_t input_count,
    float* output,size_t output_count,int vectors) {
    if (!handle||!input||!output) return -1;
    FaieLinear* c=static_cast<FaieLinear*>(handle);
    std::lock_guard<std::mutex> guard(c->mutex);
    if (!c->ready) return -2;
    if (vectors<1||vectors>c->max_vectors||input_count!=size_t(vectors)*c->columns||
        output_count!=size_t(vectors)*c->rows||c->columns%32) return -3;
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);
    if (status!=cudaSuccess) return int(status);
    status=cudaSetDevice(c->device);if(status!=cudaSuccess)return int(status);
    status=cudaMemcpyAsync(c->input,input,input_count*sizeof(float),cudaMemcpyHostToDevice,c->stream);
    if(status==cudaSuccess){
        faie_quantize_activation_kernel<<<unsigned(input_count/32),32,0,c->stream>>>(c->input);
        status=cudaGetLastError();
    }
    if(status==cudaSuccess){
        faie_linear_kernel<<<dim3(c->rows,vectors),256,0,c->stream>>>(c->weights,
            c->scale_rows?c->scales:nullptr,c->input,c->output,c->rows,c->columns,c->format,c->scale_rows,c->scale_columns);
        status=cudaGetLastError();
    }
    if(status==cudaSuccess)status=cudaMemcpyAsync(output,c->output,output_count*sizeof(float),cudaMemcpyDeviceToHost,c->stream);
    cudaError_t completed=cudaStreamSynchronize(c->stream);
    if(status==cudaSuccess)status=completed;
    cudaError_t restored=cudaSetDevice(previous);
    return int(status!=cudaSuccess?status:restored);
}

__global__ void faie_expert_activation_kernel(float* gates,const float* up,const float* routing,
    int columns,int count,int weighted,float limit) {
    int i=int(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
    float g=gates[i],u=up[i];
    // Preserve NaNs rather than fmin/fmax's one-NaN suppression.
    if(!isnan(g))g=fminf(g,limit);
    if(!isnan(u))u=fmaxf(-limit,fminf(u,limit));
    float silu=__fdiv_rn(g,__fadd_rn(1.0f,expf(-g)));
    float h=__fmul_rn(silu,u);
    if(weighted)h=__fmul_rn(routing[i/columns],h);
    gates[i]=faie_bf16_value(h);
}

struct FaieExpertActivation {
    int device,columns,vectors;size_t bytes;
    float *buffer=nullptr,*up,*routing;cudaStream_t stream=nullptr;
    std::mutex mutex;
};
static cudaError_t faie_expert_activation_release(FaieExpertActivation* c) {
    cudaError_t status=cudaSuccess,next;
    if(c->stream)status=cudaStreamSynchronize(c->stream);
    if(c->buffer){next=cudaFree(c->buffer);if(status==cudaSuccess)status=next;}
    if(c->stream){next=cudaStreamDestroy(c->stream);if(status==cudaSuccess)status=next;}
    return status;
}
FAIE_EXPORT int faie_expert_activation_create(int device,int columns,int vectors,void** result) {
    if(!result)return -1;*result=nullptr;
    if(columns<1||columns>8192||vectors<1||vectors>8)return -3;
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);if(status!=cudaSuccess)return int(status);
    status=cudaSetDevice(device);if(status!=cudaSuccess)return int(status);
    auto* c=new(std::nothrow) FaieExpertActivation;
    if(!c){cudaSetDevice(previous);return -4;}
    c->device=device;c->columns=columns;c->vectors=vectors;c->bytes=(size_t(2)*columns+1)*vectors*sizeof(float);
    status=cudaStreamCreateWithFlags(&c->stream,cudaStreamNonBlocking);
    if(status==cudaSuccess)status=cudaMalloc(&c->buffer,c->bytes);
    if(status==cudaSuccess){c->up=c->buffer+size_t(columns)*vectors;c->routing=c->up+size_t(columns)*vectors;}
    if(status!=cudaSuccess){faie_expert_activation_release(c);delete c;c=nullptr;}
    cudaError_t restored=cudaSetDevice(previous);
    if(status==cudaSuccess&&restored!=cudaSuccess){
        cudaSetDevice(device);faie_expert_activation_release(c);delete c;c=nullptr;
        cudaSetDevice(previous);status=restored;
    }
    if(status==cudaSuccess)*result=c;return int(status);
}
FAIE_EXPORT int faie_expert_activation(void* handle,const float* gates,const float* up,
    const float* routing,float* output,size_t count,int columns,int vectors,float limit) {
    if(!handle||!gates||!up||!output)return -1;
    auto* c=static_cast<FaieExpertActivation*>(handle);std::lock_guard<std::mutex> guard(c->mutex);
    if(columns!=c->columns||vectors<1||vectors>c->vectors||
        count!=size_t(columns)*vectors||!isfinite(limit)||limit<=0)return -3;
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);
    if(status!=cudaSuccess)return int(status);
    status=cudaSetDevice(c->device);if(status!=cudaSuccess)return int(status);
    status=cudaMemcpyAsync(c->buffer,gates,count*sizeof(float),cudaMemcpyHostToDevice,c->stream);
    if(status==cudaSuccess)status=cudaMemcpyAsync(c->up,up,count*sizeof(float),cudaMemcpyHostToDevice,c->stream);
    if(status==cudaSuccess&&routing)status=cudaMemcpyAsync(c->routing,routing,size_t(vectors)*sizeof(float),cudaMemcpyHostToDevice,c->stream);
    if(status==cudaSuccess){
        faie_expert_activation_kernel<<<unsigned((count+255)/256),256,0,c->stream>>>(c->buffer,c->up,
            c->routing,columns,int(count),routing!=nullptr,limit);
        status=cudaGetLastError();
    }
    if(status==cudaSuccess)status=cudaMemcpyAsync(output,c->buffer,count*sizeof(float),cudaMemcpyDeviceToHost,c->stream);
    cudaError_t completed=cudaStreamSynchronize(c->stream);if(status==cudaSuccess)status=completed;
    cudaError_t restored=cudaSetDevice(previous);return int(status!=cudaSuccess?status:restored);
}
FAIE_EXPORT int faie_expert_activation_bytes(void* handle,size_t* bytes) {
    if(!handle||!bytes)return -1;*bytes=static_cast<FaieExpertActivation*>(handle)->bytes;return 0;
}
FAIE_EXPORT int faie_expert_activation_destroy(void** handle) {
    if(!handle||!*handle)return -1;auto* c=static_cast<FaieExpertActivation*>(*handle);
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);if(status!=cudaSuccess)return int(status);
    status=cudaSetDevice(c->device);if(status!=cudaSuccess)return int(status);
    status=faie_expert_activation_release(c);delete c;*handle=nullptr;
    cudaError_t restored=cudaSetDevice(previous);return int(status!=cudaSuccess?status:restored);
}
