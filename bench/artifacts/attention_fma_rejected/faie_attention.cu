// Original FAIE RoPE and shared-latent causal/window attention, 2026-11-16.
// Reuses only FAIE's own numeric functions. CUDA/MSVC are platform dependencies.
#include "faie_projection.cu"

struct FaieAttention {
    int device,capacity,heads,dimension,rotary=0;
    bool sink_ready=false,rope_ready=false;
    float *buffer=nullptr,*q,*kv,*output,*sink;
    double* frequencies=nullptr;
    long long* positions=nullptr;
    cudaStream_t stream=nullptr;
    size_t bytes=0;
    std::mutex mutex;
};

__global__ void faie_rope_kernel(const float* input,float* output,const double* frequencies,
    const long long* positions,int tokens,int heads,int dimension,int rotary,int inverse,int rounded) {
    size_t pair=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    size_t count=size_t(tokens)*heads*(dimension/2);
    if (pair>=count) return;
    int local=pair%(dimension/2),token=pair/(size_t(heads)*(dimension/2));
    float a=input[pair*2],b=input[pair*2+1];
    int rotary_start=(dimension-rotary)/2;
    if (local>=rotary_start) {
        float angle=float(double(positions[token])*frequencies[local-rotary_start]);
        float sine,cosine;sincosf(angle,&sine,&cosine);if (inverse) sine=-sine;
        float x=__fsub_rn(__fmul_rn(a,cosine),__fmul_rn(b,sine));
        float y=__fadd_rn(__fmul_rn(a,sine),__fmul_rn(b,cosine));
        a=rounded?faie_bf16_value(x):x;b=rounded?faie_bf16_value(y):y;
    } else if (rounded==2) { a=faie_bf16_value(a);b=faie_bf16_value(b); }
    output[pair*2]=a;output[pair*2+1]=b;
}

__global__ void faie_kv_quantize_kernel(float* values) {
    __shared__ float maximum[32];
    int lane=threadIdx.x;size_t index=size_t(blockIdx.x)*32+lane;
    float value=values[index];maximum[lane]=fabsf(value);__syncthreads();
    for (int step=16;step>0;step/=2) {
        if (lane<step) {
            float a=maximum[lane],b=maximum[lane+step];
            maximum[lane]=(isnan(a)||isnan(b))?nanf(""):fmaxf(a,b);
        }
        __syncthreads();
    }
    float peak=maximum[0];
    if (!isfinite(peak)) { values[index]=nanf("");return; }
    float scale=exp2f(ceilf(log2f(__fdiv_rn(fmaxf(peak,1e-4f),448.0f))));
    float normalized=__fdiv_rn(value,scale);normalized=fmaxf(-448.0f,fminf(448.0f,normalized));
    values[index]=faie_bf16_value(__fmul_rn(faie_e4m3(faie_encode_e4m3(normalized)),scale));
}

__global__ void faie_window_attention_kernel(const float* queries,const float* kv,const float* sink,
    float* output,int tokens,int heads,int dimension,int window) {
    __shared__ float scores[256],weights[256],reduce[256],denominator,peak;
    int token=blockIdx.x,head=blockIdx.y,lane=threadIdx.x%32,warp=threadIdx.x/32,thread=threadIdx.x;
    const float* q=queries+(size_t(token)*heads+head)*dimension;
    for (int key=warp;key<tokens;key+=8) {
        float sum=0;
        if (key<=token&&key>token-window) {
            for (int column=lane;column<dimension;column+=32)
                sum=__fadd_rn(sum,__fmul_rn(q[column],kv[size_t(key)*dimension+column]));
            for (int shift=16;shift>0;shift/=2) sum=__fadd_rn(sum,__shfl_down_sync(0xffffffffu,sum,shift));
            if (lane==0) scores[key]=__fmul_rn(sum,rsqrtf(float(dimension)));
        } else if (lane==0) scores[key]=-INFINITY;
    }
    __syncthreads();
    reduce[thread]=thread<tokens?scores[thread]:-INFINITY;__syncthreads();
    for (int step=128;step>0;step/=2) {
        if (thread<step) {
            float a=reduce[thread],b=reduce[thread+step];
            reduce[thread]=(isnan(a)||isnan(b))?nanf(""):fmaxf(a,b);
        }
        __syncthreads();
    }
    if (thread==0) peak=isnan(reduce[0])?nanf(""):fmaxf(reduce[0],-1e30f);
    __syncthreads();
    weights[thread]=thread<tokens?expf(scores[thread]-peak):0;
    reduce[thread]=weights[thread];__syncthreads();
    for (int step=128;step>0;step/=2) {
        if (thread<step) reduce[thread]=__fadd_rn(reduce[thread],reduce[thread+step]);
        __syncthreads();
    }
    if (thread==0) denominator=__fadd_rn(reduce[0],expf(sink[head]-peak));
    __syncthreads();
    if (thread<tokens) weights[thread]=__fdiv_rn(weights[thread],denominator);
    __syncthreads();
    for (int column=thread;column<dimension;column+=256) {
        float sum=0;
        for (int key=0;key<tokens;++key)
            if (weights[key]!=0) sum=__fmaf_rn(weights[key],kv[size_t(key)*dimension+column],sum);
        output[(size_t(token)*heads+head)*dimension+column]=sum;
    }
}

template<class Action> static int faie_attention_execute(FaieAttention* c,Action action) {
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);if (status!=cudaSuccess) return int(status);
    status=cudaSetDevice(c->device);if (status!=cudaSuccess) return int(status);
    status=action();cudaError_t completed=cudaStreamSynchronize(c->stream);
    if (status==cudaSuccess) status=completed;
    cudaError_t restored=cudaSetDevice(previous);return int(status!=cudaSuccess?status:restored);
}

static cudaError_t faie_attention_release(FaieAttention* c) {
    cudaError_t first=cudaSuccess;auto keep=[&](cudaError_t s) { if (first==cudaSuccess) first=s; };
    if (c->stream) keep(cudaStreamSynchronize(c->stream));
    if (c->positions) keep(cudaFree(c->positions));if (c->frequencies) keep(cudaFree(c->frequencies));
    if (c->buffer) keep(cudaFree(c->buffer));if (c->stream) keep(cudaStreamDestroy(c->stream));return first;
}

FAIE_EXPORT int faie_attention_create(int device,int capacity,int heads,int dimension,void** handle) {
    if (!handle) return -1;*handle=nullptr;
    if (capacity<1||capacity>256||heads<1||heads>128||dimension<2||dimension>1024||dimension%2) return -2;
    size_t floats=size_t(capacity)*dimension*(2*heads+1)+heads;
    size_t bytes=floats*sizeof(float)+size_t(dimension/2)*sizeof(double)+size_t(capacity)*sizeof(long long);
    if (bytes>64u*1024u*1024u) return -3;
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);if (status!=cudaSuccess) return int(status);
    status=cudaSetDevice(device);if (status!=cudaSuccess) return int(status);
    FaieAttention* c=new(std::nothrow) FaieAttention;
    if (!c) { cudaSetDevice(previous);return -4; }
    c->device=device;c->capacity=capacity;c->heads=heads;c->dimension=dimension;c->bytes=bytes;
    do {
        status=cudaStreamCreateWithFlags(&c->stream,cudaStreamNonBlocking);if (status!=cudaSuccess) break;
        status=cudaMalloc(&c->buffer,floats*sizeof(float));if (status!=cudaSuccess) break;
        status=cudaMalloc(&c->frequencies,size_t(dimension/2)*sizeof(double));if (status!=cudaSuccess) break;
        status=cudaMalloc(&c->positions,size_t(capacity)*sizeof(long long));
    } while (false);
    if (status!=cudaSuccess) { faie_attention_release(c);delete c;c=nullptr; }
    else { c->q=c->buffer;c->kv=c->q+size_t(capacity)*heads*dimension;c->output=c->kv+size_t(capacity)*dimension;c->sink=c->output+size_t(capacity)*heads*dimension; }
    cudaError_t restored=cudaSetDevice(previous);
    if (status==cudaSuccess&&restored!=cudaSuccess) {
        cudaSetDevice(device);faie_attention_release(c);delete c;c=nullptr;cudaSetDevice(previous);status=restored;
    }
    if (status==cudaSuccess) *handle=c;return int(status);
}

FAIE_EXPORT int faie_rope_configure(void* handle,const double* frequencies,size_t count) {
    if (!handle) return -1;FaieAttention* c=static_cast<FaieAttention*>(handle);std::lock_guard<std::mutex> guard(c->mutex);c->rope_ready=false;
    if (!frequencies||!count||count>size_t(c->dimension/2)) return -3;
    for (size_t i=0;i<count;++i) if (!std::isfinite(frequencies[i])||frequencies[i]<=0) return -5;
    int status=faie_attention_execute(c,[&] { return cudaMemcpyAsync(c->frequencies,frequencies,count*sizeof(double),cudaMemcpyHostToDevice,c->stream); });
    if (!status) { c->rotary=int(count)*2;c->rope_ready=true; }return status;
}

FAIE_EXPORT int faie_rope_run(void* handle,const float* input,size_t count,const long long* positions,size_t position_count,
    float* output,size_t output_count,int tokens,int heads,int inverse,int rounded) {
    if (!handle) return -1;FaieAttention* c=static_cast<FaieAttention*>(handle);std::lock_guard<std::mutex> guard(c->mutex);
    if (!c->rope_ready) return -2;
    if (!input||!positions||!output||tokens<1||tokens>c->capacity||heads<1||heads>c->heads||position_count!=size_t(tokens)||
        count!=size_t(tokens)*heads*c->dimension||output_count!=count) return -3;
    if ((inverse!=0&&inverse!=1)||rounded<0||rounded>2) return -5;
    for (int i=0;i<tokens;++i) if (positions[i]<0||positions[i]>2147483647ll) return -5;
    return faie_attention_execute(c,[&] {
        cudaError_t s=cudaMemcpyAsync(c->q,input,count*sizeof(float),cudaMemcpyHostToDevice,c->stream);if (s!=cudaSuccess) return s;
        s=cudaMemcpyAsync(c->positions,positions,position_count*sizeof(long long),cudaMemcpyHostToDevice,c->stream);if (s!=cudaSuccess) return s;
        faie_rope_kernel<<<unsigned((count/2+255)/256),256,0,c->stream>>>(c->q,c->output,c->frequencies,c->positions,tokens,heads,c->dimension,c->rotary,inverse,rounded);
        s=cudaGetLastError();if (s!=cudaSuccess) return s;
        return cudaMemcpyAsync(output,c->output,count*sizeof(float),cudaMemcpyDeviceToHost,c->stream);
    });
}

FAIE_EXPORT int faie_attention_quantize_kv(void* handle,const float* input,size_t count,float* output,size_t output_count,int tokens) {
    if (!handle) return -1;FaieAttention* c=static_cast<FaieAttention*>(handle);std::lock_guard<std::mutex> guard(c->mutex);
    if (!input||!output||tokens<1||tokens>c->capacity||count!=size_t(tokens)*c->dimension||output_count!=count) return -3;
    if (c->dimension%32) return -8;
    return faie_attention_execute(c,[&] {
        cudaError_t s=cudaMemcpyAsync(c->kv,input,count*sizeof(float),cudaMemcpyHostToDevice,c->stream);if (s!=cudaSuccess) return s;
        faie_kv_quantize_kernel<<<unsigned(count/32),32,0,c->stream>>>(c->kv);
        s=cudaGetLastError();if (s!=cudaSuccess) return s;
        return cudaMemcpyAsync(output,c->kv,count*sizeof(float),cudaMemcpyDeviceToHost,c->stream);
    });
}

FAIE_EXPORT int faie_attention_sink(void* handle,const float* sink,size_t count) {
    if (!handle) return -1;FaieAttention* c=static_cast<FaieAttention*>(handle);std::lock_guard<std::mutex> guard(c->mutex);c->sink_ready=false;
    if (!sink||count!=size_t(c->heads)) return -3;
    int status=faie_attention_execute(c,[&] { return cudaMemcpyAsync(c->sink,sink,count*sizeof(float),cudaMemcpyHostToDevice,c->stream); });
    if (!status) c->sink_ready=true;return status;
}

FAIE_EXPORT int faie_attention_run(void* handle,const float* queries,size_t query_count,const float* kv,size_t kv_count,
    float* output,size_t output_count,int tokens,int window) {
    if (!handle) return -1;FaieAttention* c=static_cast<FaieAttention*>(handle);std::lock_guard<std::mutex> guard(c->mutex);
    if (!c->sink_ready) return -2;
    if (!queries||!kv||!output||tokens<1||tokens>c->capacity||query_count!=size_t(tokens)*c->heads*c->dimension||
        kv_count!=size_t(tokens)*c->dimension||output_count!=query_count) return -3;
    if (window<1||window>1048576) return -5;
    return faie_attention_execute(c,[&] {
        cudaError_t s=cudaMemcpyAsync(c->q,queries,query_count*sizeof(float),cudaMemcpyHostToDevice,c->stream);if (s!=cudaSuccess) return s;
        s=cudaMemcpyAsync(c->kv,kv,kv_count*sizeof(float),cudaMemcpyHostToDevice,c->stream);if (s!=cudaSuccess) return s;
        faie_window_attention_kernel<<<dim3(tokens,c->heads),256,0,c->stream>>>(c->q,c->kv,c->sink,c->output,tokens,c->heads,c->dimension,window);
        s=cudaGetLastError();if (s!=cudaSuccess) return s;
        return cudaMemcpyAsync(output,c->output,output_count*sizeof(float),cudaMemcpyDeviceToHost,c->stream);
    });
}

FAIE_EXPORT int faie_attention_bytes(void* handle,size_t* bytes) { if (!handle||!bytes) return -1;*bytes=static_cast<FaieAttention*>(handle)->bytes;return 0; }
FAIE_EXPORT int faie_attention_destroy(void** handle) {
    if (!handle||!*handle) return -1;FaieAttention* c=static_cast<FaieAttention*>(*handle);
    int previous=-1;cudaError_t s=cudaGetDevice(&previous);if (s!=cudaSuccess) return int(s);
    s=cudaSetDevice(c->device);if (s!=cudaSuccess) return int(s);
    cudaError_t status=faie_attention_release(c);delete c;*handle=nullptr;s=cudaSetDevice(previous);
    return int(status!=cudaSuccess?status:s);
}
