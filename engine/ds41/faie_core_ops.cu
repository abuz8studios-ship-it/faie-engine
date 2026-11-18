// FAIE original normalization and four-stream hyper-connections, 2026-11-16.
// All implementation source is FAIE's own; CUDA/MSVC remain declared dependencies.
#include "faie_projection.cu"

struct FaieCoreOps {
    int device,dimension,capacity,last_tokens=0;
    bool hc_ready=false,norm_ready=false,read_ready=false;
    unsigned long long ticket=0;
    float *buffer=nullptr,*weights,*base,*scale,*h,*inverse,*mixes,*pre,*post,*comb,
          *x,*branch,*residual,*y,*norm_weight,*norm_input,*norm_output;
    size_t bytes=0;
    cudaStream_t stream=nullptr;
    std::mutex mutex;
};

__global__ void faie_core_inverse(const float* values,float* inverse,int columns,float epsilon) {
    __shared__ float sums[256];
    int lane=threadIdx.x,token=blockIdx.x;
    float sum=0;
    for (int i=lane;i<columns;i+=256) {
        float value=values[size_t(token)*columns+i];
        sum=__fadd_rn(sum,__fmul_rn(value,value));
    }
    sums[lane]=sum;__syncthreads();
    for (int step=128;step>0;step/=2) {
        if (lane<step) sums[lane]=__fadd_rn(sums[lane],sums[lane+step]);
        __syncthreads();
    }
    if (lane==0) inverse[token]=rsqrtf(__fadd_rn(__fdiv_rn(sums[0],float(columns)),epsilon));
}

__global__ void faie_hc_dot(const float* h,const float* weights,const float* inverse,float* mixes,int columns) {
    __shared__ float sums[256];
    int lane=threadIdx.x,mix=blockIdx.x,token=blockIdx.y;
    float sum=0;
    for (int i=lane;i<columns;i+=256)
        sum=__fadd_rn(sum,__fmul_rn(h[size_t(token)*columns+i],weights[size_t(mix)*columns+i]));
    sums[lane]=sum;__syncthreads();
    for (int step=128;step>0;step/=2) {
        if (lane<step) sums[lane]=__fadd_rn(sums[lane],sums[lane+step]);
        __syncthreads();
    }
    if (lane==0) mixes[size_t(token)*24+mix]=__fmul_rn(sums[0],inverse[token]);
}

__global__ void faie_hc_transform(const float* mixes,const float* base,const float* scale,
                                float* pre,float* post,float* comb,float epsilon,int iterations) {
    __shared__ float matrix[16];
    int lane=threadIdx.x,token=blockIdx.x;
    const float* m=mixes+size_t(token)*24;
    if (lane<4) {
        pre[token*4+lane]=1.0f/(1.0f+expf(-(m[lane]*scale[0]+base[lane])))+epsilon;
        post[token*4+lane]=2.0f/(1.0f+expf(-(m[4+lane]*scale[1]+base[4+lane])));
    }
    if (lane<16) matrix[lane]=m[8+lane]*scale[2]+base[8+lane];
    __syncthreads();
    float value=0;
    if (lane<16) {
        int row=(lane/4)*4;
        float peak=fmaxf(fmaxf(matrix[row],matrix[row+1]),fmaxf(matrix[row+2],matrix[row+3]));
        value=expf(matrix[lane]-peak);
    }
    __syncthreads();
    if (lane<16) matrix[lane]=value;
    __syncthreads();
    if (lane<16) {
        int row=(lane/4)*4;
        value=matrix[lane]/((matrix[row]+matrix[row+1])+(matrix[row+2]+matrix[row+3]))+epsilon;
    }
    __syncthreads();if (lane<16) matrix[lane]=value;__syncthreads();
    if (lane<16) {
        int col=lane%4;
        value=matrix[lane]/(((matrix[col]+matrix[4+col])+(matrix[8+col]+matrix[12+col]))+epsilon);
    }
    __syncthreads();if (lane<16) matrix[lane]=value;__syncthreads();
    for (int iteration=1;iteration<iterations;++iteration) {
        if (lane<16) {
            int row=(lane/4)*4;
            value=matrix[lane]/(((matrix[row]+matrix[row+1])+(matrix[row+2]+matrix[row+3]))+epsilon);
        }
        __syncthreads();if (lane<16) matrix[lane]=value;__syncthreads();
        if (lane<16) {
            int col=lane%4;
            value=matrix[lane]/(((matrix[col]+matrix[4+col])+(matrix[8+col]+matrix[12+col]))+epsilon);
        }
        __syncthreads();if (lane<16) matrix[lane]=value;__syncthreads();
    }
    if (lane<16) comb[token*16+lane]=matrix[lane];
}

__global__ void faie_hc_pool(const float* h,const float* pre,float* x,int dimension) {
    int column=blockIdx.x*256+threadIdx.x,token=blockIdx.y;
    if (column>=dimension) return;
    float a=__fmul_rn(pre[token*4],h[size_t(token)*4*dimension+column]);
    float b=__fmul_rn(pre[token*4+1],h[(size_t(token)*4+1)*dimension+column]);
    float c=__fmul_rn(pre[token*4+2],h[(size_t(token)*4+2)*dimension+column]);
    float d=__fmul_rn(pre[token*4+3],h[(size_t(token)*4+3)*dimension+column]);
    x[size_t(token)*dimension+column]=faie_bf16_value(__fadd_rn(__fadd_rn(a,b),__fadd_rn(c,d)));
}

__global__ void faie_hc_write(const float* branch,const float* residual,const float* post,
                            const float* comb,float* output,int dimension) {
    int column=blockIdx.x*256+threadIdx.x,token=blockIdx.y;
    if (column>=dimension) return;
    for (int target=0;target<4;++target) {
        float a=__fmul_rn(comb[token*16+target],residual[size_t(token)*4*dimension+column]);
        float b=__fmul_rn(comb[token*16+4+target],residual[(size_t(token)*4+1)*dimension+column]);
        float c=__fmul_rn(comb[token*16+8+target],residual[(size_t(token)*4+2)*dimension+column]);
        float d=__fmul_rn(comb[token*16+12+target],residual[(size_t(token)*4+3)*dimension+column]);
        float sum=__fadd_rn(__fadd_rn(a,b),__fadd_rn(c,d));
        sum=__fadd_rn(__fmul_rn(post[token*4+target],branch[size_t(token)*dimension+column]),sum);
        output[(size_t(token)*4+target)*dimension+column]=faie_bf16_value(sum);
    }
}

__global__ void faie_norm_apply(const float* input,const float* weights,const float* inverse,
                              float* output,int dimension,int rounded) {
    int column=blockIdx.x*256+threadIdx.x,token=blockIdx.y;
    if (column>=dimension) return;
    float value=__fmul_rn(weights[column],__fmul_rn(input[size_t(token)*dimension+column],inverse[token]));
    output[size_t(token)*dimension+column]=rounded?faie_bf16_value(value):value;
}

template<class Action> static int faie_core_execute(FaieCoreOps* context,Action action) {
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);
    if (status!=cudaSuccess) return int(status);
    status=cudaSetDevice(context->device);
    if (status!=cudaSuccess) return int(status);
    status=action();cudaError_t completed=cudaStreamSynchronize(context->stream);
    if (status==cudaSuccess) status=completed;
    cudaError_t restored=cudaSetDevice(previous);
    return int(status!=cudaSuccess?status:restored);
}

FAIE_EXPORT int faie_core_create(int device,int dimension,int capacity,void** result) {
    if (!result) return -1;*result=nullptr;
    if (dimension<1||dimension>8192||capacity<1||capacity>8) return -2;
    size_t count=size_t(97)*dimension+27+size_t(capacity)*(16*dimension+49);
    if (count*sizeof(float)>16u*1024u*1024u) return -3;
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);
    if (status!=cudaSuccess) return int(status);
    status=cudaSetDevice(device);if (status!=cudaSuccess) return int(status);
    FaieCoreOps* context=new(std::nothrow) FaieCoreOps;
    if (!context) { cudaSetDevice(previous);return -4; }
    context->device=device;context->dimension=dimension;context->capacity=capacity;context->bytes=count*sizeof(float);
    status=cudaStreamCreateWithFlags(&context->stream,cudaStreamNonBlocking);
    if (status==cudaSuccess) status=cudaMalloc(&context->buffer,context->bytes);
    if (status==cudaSuccess) {
        size_t offset=0;auto take=[&](size_t n) { float* p=context->buffer+offset;offset+=n;return p; };
        size_t d=dimension,t=capacity;
        context->weights=take(96*d);context->base=take(24);context->scale=take(3);
        context->h=take(t*4*d);context->inverse=take(t);context->mixes=take(t*24);
        context->pre=take(t*4);context->post=take(t*4);context->comb=take(t*16);
        context->x=take(t*d);context->branch=take(t*d);context->residual=take(t*4*d);context->y=take(t*4*d);
        context->norm_weight=take(d);context->norm_input=take(t*d);context->norm_output=take(t*d);
        if (offset!=count) status=cudaErrorInvalidValue;
    }
    if (status!=cudaSuccess) {
        if (context->buffer) cudaFree(context->buffer);
        if (context->stream) cudaStreamDestroy(context->stream);
        delete context;context=nullptr;
    }
    cudaError_t restored=cudaSetDevice(previous);
    if (status==cudaSuccess&&restored!=cudaSuccess) {
        cudaSetDevice(device);cudaFree(context->buffer);cudaStreamDestroy(context->stream);delete context;context=nullptr;
        cudaSetDevice(previous);status=restored;
    }
    if (status==cudaSuccess) *result=context;
    return int(status);
}

FAIE_EXPORT int faie_hc_upload(void* handle,const float* parameters,size_t count) {
    if (!handle) return -1;FaieCoreOps* c=static_cast<FaieCoreOps*>(handle);
    std::lock_guard<std::mutex> guard(c->mutex);c->hc_ready=false;c->read_ready=false;
    if (!parameters||count!=size_t(96)*c->dimension+27) return -3;
    int status=faie_core_execute(c,[&] { return cudaMemcpyAsync(c->weights,parameters,count*sizeof(float),cudaMemcpyHostToDevice,c->stream); });
    if (!status) c->hc_ready=true;return status;
}

FAIE_EXPORT int faie_hc_read(void* handle,const float* input,size_t count,int tokens,float norm_epsilon,float hc_epsilon,int iterations,
    float* pre,float* post,float* comb,float* output,size_t output_count,unsigned long long* ticket) {
    if (!handle||!ticket) return -1;*ticket=0;FaieCoreOps* c=static_cast<FaieCoreOps*>(handle);
    std::lock_guard<std::mutex> guard(c->mutex);c->read_ready=false;
    if (!c->hc_ready) return -2;
    bool pool_current=output!=nullptr;
    if (!input||!pre||!post||!comb||tokens<1||tokens>c->capacity||count!=size_t(tokens)*4*c->dimension||
        (pool_current?output_count!=size_t(tokens)*c->dimension:output_count!=0)) return -3;
    if (!isfinite(norm_epsilon)||norm_epsilon<=0||!isfinite(hc_epsilon)||hc_epsilon<=0||hc_epsilon>=1||iterations<1||iterations>100) return -5;
    int status=faie_core_execute(c,[&] {
        cudaError_t s=cudaMemcpyAsync(c->h,input,count*sizeof(float),cudaMemcpyHostToDevice,c->stream);
        if (s!=cudaSuccess) return s;
        faie_core_inverse<<<tokens,256,0,c->stream>>>(c->h,c->inverse,4*c->dimension,norm_epsilon);
        s=cudaGetLastError();if (s!=cudaSuccess) return s;
        faie_hc_dot<<<dim3(24,tokens),256,0,c->stream>>>(c->h,c->weights,c->inverse,c->mixes,4*c->dimension);
        s=cudaGetLastError();if (s!=cudaSuccess) return s;
        faie_hc_transform<<<tokens,32,0,c->stream>>>(c->mixes,c->base,c->scale,c->pre,c->post,c->comb,hc_epsilon,iterations);
        s=cudaGetLastError();if (s!=cudaSuccess) return s;
        if (pool_current) {
            faie_hc_pool<<<dim3((c->dimension+255)/256,tokens),256,0,c->stream>>>(c->h,c->pre,c->x,c->dimension);
            s=cudaGetLastError();if (s!=cudaSuccess) return s;
        }
        s=cudaMemcpyAsync(pre,c->pre,size_t(tokens)*4*sizeof(float),cudaMemcpyDeviceToHost,c->stream);if (s!=cudaSuccess) return s;
        s=cudaMemcpyAsync(post,c->post,size_t(tokens)*4*sizeof(float),cudaMemcpyDeviceToHost,c->stream);if (s!=cudaSuccess) return s;
        s=cudaMemcpyAsync(comb,c->comb,size_t(tokens)*16*sizeof(float),cudaMemcpyDeviceToHost,c->stream);if (s!=cudaSuccess) return s;
        return pool_current?cudaMemcpyAsync(output,c->x,output_count*sizeof(float),cudaMemcpyDeviceToHost,c->stream):cudaSuccess;
    });
    if (!status) { ++c->ticket;if (!c->ticket) ++c->ticket;c->last_tokens=tokens;c->read_ready=true;*ticket=c->ticket; }
    return status;
}

FAIE_EXPORT int faie_hc_pool_carried(void* handle,unsigned long long ticket,const float* weights,size_t weight_count,
                                   float* output,size_t output_count,int tokens) {
    if (!handle) return -1;FaieCoreOps* c=static_cast<FaieCoreOps*>(handle);std::lock_guard<std::mutex> guard(c->mutex);
    if (!c->read_ready||ticket!=c->ticket) return -6;
    if (!weights||!output||tokens!=c->last_tokens||weight_count!=size_t(tokens)*4||output_count!=size_t(tokens)*c->dimension) return -3;
    return faie_core_execute(c,[&] {
        // Dot-product scratch is dead after the HC read. Reuse its storage,
        // preserving current pre/post/comb coefficients for later sublayers.
        cudaError_t s=cudaMemcpyAsync(c->mixes,weights,weight_count*sizeof(float),cudaMemcpyHostToDevice,c->stream);if (s!=cudaSuccess) return s;
        faie_hc_pool<<<dim3((c->dimension+255)/256,tokens),256,0,c->stream>>>(c->h,c->mixes,c->x,c->dimension);
        s=cudaGetLastError();if (s!=cudaSuccess) return s;
        return cudaMemcpyAsync(output,c->x,output_count*sizeof(float),cudaMemcpyDeviceToHost,c->stream);
    });
}

FAIE_EXPORT int faie_hc_post(void* handle,unsigned long long ticket,const float* branch,size_t branch_count,
                           const float* residual,size_t residual_count,float* output,size_t output_count,int tokens) {
    if (!handle) return -1;FaieCoreOps* c=static_cast<FaieCoreOps*>(handle);std::lock_guard<std::mutex> guard(c->mutex);
    if (!c->read_ready||ticket!=c->ticket) return -6;
    if (!branch||!residual||!output||tokens!=c->last_tokens||branch_count!=size_t(tokens)*c->dimension||residual_count!=branch_count*4||output_count!=residual_count) return -3;
    return faie_core_execute(c,[&] {
        cudaError_t s=cudaMemcpyAsync(c->branch,branch,branch_count*sizeof(float),cudaMemcpyHostToDevice,c->stream);if (s!=cudaSuccess) return s;
        s=cudaMemcpyAsync(c->residual,residual,residual_count*sizeof(float),cudaMemcpyHostToDevice,c->stream);if (s!=cudaSuccess) return s;
        faie_hc_write<<<dim3((c->dimension+255)/256,tokens),256,0,c->stream>>>(c->branch,c->residual,c->post,c->comb,c->y,c->dimension);
        s=cudaGetLastError();if (s!=cudaSuccess) return s;
        return cudaMemcpyAsync(output,c->y,output_count*sizeof(float),cudaMemcpyDeviceToHost,c->stream);
    });
}

FAIE_EXPORT int faie_norm_upload(void* handle,const float* weights,size_t count) {
    if (!handle) return -1;FaieCoreOps* c=static_cast<FaieCoreOps*>(handle);std::lock_guard<std::mutex> guard(c->mutex);c->norm_ready=false;
    if (!weights||count!=size_t(c->dimension)) return -3;
    int status=faie_core_execute(c,[&] { return cudaMemcpyAsync(c->norm_weight,weights,count*sizeof(float),cudaMemcpyHostToDevice,c->stream); });
    if (!status) c->norm_ready=true;return status;
}

FAIE_EXPORT int faie_norm_run(void* handle,const float* input,size_t count,float* output,size_t output_count,int tokens,float epsilon,int rounded) {
    if (!handle) return -1;FaieCoreOps* c=static_cast<FaieCoreOps*>(handle);std::lock_guard<std::mutex> guard(c->mutex);
    if (!c->norm_ready) return -2;
    if (!input||!output||tokens<1||tokens>c->capacity||count!=size_t(tokens)*c->dimension||output_count!=count) return -3;
    if (!isfinite(epsilon)||epsilon<=0||(rounded!=0&&rounded!=1)) return -5;
    return faie_core_execute(c,[&] {
        cudaError_t s=cudaMemcpyAsync(c->norm_input,input,count*sizeof(float),cudaMemcpyHostToDevice,c->stream);if (s!=cudaSuccess) return s;
        faie_core_inverse<<<tokens,256,0,c->stream>>>(c->norm_input,c->inverse,c->dimension,epsilon);
        s=cudaGetLastError();if (s!=cudaSuccess) return s;
        faie_norm_apply<<<dim3((c->dimension+255)/256,tokens),256,0,c->stream>>>(c->norm_input,c->norm_weight,c->inverse,c->norm_output,c->dimension,rounded);
        s=cudaGetLastError();if (s!=cudaSuccess) return s;
        return cudaMemcpyAsync(output,c->norm_output,count*sizeof(float),cudaMemcpyDeviceToHost,c->stream);
    });
}

FAIE_EXPORT int faie_core_bytes(void* handle,size_t* bytes) {
    if (!handle||!bytes) return -1;*bytes=static_cast<FaieCoreOps*>(handle)->bytes;return 0;
}

FAIE_EXPORT int faie_core_destroy(void** handle) {
    if (!handle||!*handle) return -1;FaieCoreOps* c=static_cast<FaieCoreOps*>(*handle);
    int previous=-1;cudaError_t s=cudaGetDevice(&previous);if (s!=cudaSuccess) return int(s);
    s=cudaSetDevice(c->device);if (s!=cudaSuccess) return int(s);
    cudaError_t status=cudaStreamSynchronize(c->stream);
    s=cudaFree(c->buffer);if (status==cudaSuccess) status=s;
    s=cudaStreamDestroy(c->stream);if (status==cudaSuccess) status=s;
    delete c;*handle=nullptr;s=cudaSetDevice(previous);
    return int(status!=cudaSuccess?status:s);
}
