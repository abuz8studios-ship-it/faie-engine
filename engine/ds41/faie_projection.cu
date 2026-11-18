// FAIE checkpoint-compatible projection primitives, newly authored 2026-11-16.
// Includes only FAIE's own previous numeric/linear implementation plus CUDA SDK.
#include "faie_quant_linear.cu"

__device__ unsigned faie_encode_e4m3(float value) {
    unsigned bits=__float_as_uint(value),sign=(bits>>24)&128u;
    float magnitude=fabsf(value);
    if (isnan(magnitude)) return sign|127u;
    if (magnitude>=448.0f) return sign|126u;
    if (magnitude<0.015625f) return sign|__float2uint_rn(magnitude*512.0f);
    unsigned rounded=(bits&0x7fffffffu)+0x7ffffu+((bits>>20)&1u);
    unsigned exponent=((rounded>>23)&255u)-120u;
    return sign|((exponent<<3)|((rounded>>20)&7u));
}

__global__ void faie_quantize_activation_kernel(float* values) {
    __shared__ float maximum[32];
    unsigned lane=threadIdx.x;
    size_t offset=size_t(blockIdx.x)*32+lane;
    float value=values[offset];
    maximum[lane]=fabsf(value);
    __syncthreads();
    for (int stride=16;stride>0;stride/=2) {
        if (lane<unsigned(stride)) {
            float a=maximum[lane],b=maximum[lane+stride];
            maximum[lane]=(isnan(a)||isnan(b))?nanf(""):fmaxf(a,b);
        }
        __syncthreads();
    }
    float peak=maximum[0];
    // The checkpoint's simulated quantizer propagates a nonfinite block scale.
    if (!isfinite(peak)) { values[offset]=nanf("");return; }
    peak=fmaxf(peak,1.0e-4f);
    float scale=exp2f(ceilf(log2f(__fdiv_rn(peak,448.0f))));
    float normalized=__fdiv_rn(value,scale);
    normalized=fmaxf(-448.0f,fminf(448.0f,normalized));
    values[offset]=__fmul_rn(faie_e4m3(faie_encode_e4m3(normalized)),scale);
}

__device__ float faie_bf16_value(float value) {
    unsigned bits=__float_as_uint(value);
    if ((bits&0x7fffffffu)>0x7f800000u) bits=(bits&0xffff0000u)|0x00400000u;
    else bits=(bits+0x7fffu+((bits>>16)&1u))&0xffff0000u;
    return __uint_as_float(bits);
}

__global__ void faie_bf16_round_kernel(float* values,size_t count) {
    size_t index=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (index<count) values[index]=faie_bf16_value(values[index]);
}

__global__ void faie_projection_linear_kernel(const unsigned char* weights,const unsigned char* scales,
    const float* input,float* output,int rows,int columns,int format,int scale_rows,int scale_columns) {
    __shared__ float partial[256];
    int row=blockIdx.x,vector=blockIdx.y,lane=threadIdx.x;
    float sum=0.0f;
    for (int column=lane;column<columns;column+=256) {
        size_t index=size_t(row)*columns+column;
        unsigned byte=weights[format==1?index/2:index];
        float weight=format==1?faie_e2m1((byte>>((index&1u)*4u))&15u):faie_e4m3(byte);
        if (scales) {
            size_t stride=(size_t(columns)+scale_columns-1)/scale_columns;
            unsigned exponent=scales[(row/scale_rows)*stride+column/scale_columns];
            weight*=exponent==255u?nanf(""):ldexpf(1.0f,int(exponent)-127);
        }
        sum=__fadd_rn(sum,__fmul_rn(weight,input[size_t(vector)*columns+column]));
    }
    partial[lane]=sum;
    __syncthreads();
    for (int stride=128;stride>0;stride/=2) {
        if (lane<stride) partial[lane]=__fadd_rn(partial[lane],partial[lane+stride]);
        __syncthreads();
    }
    if (lane==0) output[size_t(vector)*rows+row]=faie_bf16_value(partial[0]);
}

// The host adapters below use only the base context's preallocated buffers.
FAIE_EXPORT int faie_activation_quantize(void* handle,const float* input,size_t count,
                                       float* output,size_t output_count,int vectors) {
    if (!handle||!input||!output) return -1;
    FaieLinear* context=static_cast<FaieLinear*>(handle);
    std::lock_guard<std::mutex> guard(context->mutex);
    if (!context->ready) return -2;
    if (vectors<1||vectors>context->max_vectors||count!=size_t(vectors)*context->columns||output_count!=count) return -3;
    if (context->columns%32) return -8;
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);
    if (status!=cudaSuccess) return int(status);
    status=cudaSetDevice(context->device);
    if (status!=cudaSuccess) return int(status);
    status=cudaMemcpyAsync(context->input,input,count*sizeof(float),cudaMemcpyHostToDevice,context->stream);
    if (status==cudaSuccess) {
        faie_quantize_activation_kernel<<<unsigned(count/32),32,0,context->stream>>>(context->input);
        status=cudaGetLastError();
    }
    if (status==cudaSuccess) status=cudaMemcpyAsync(output,context->input,count*sizeof(float),cudaMemcpyDeviceToHost,context->stream);
    cudaError_t completed=cudaStreamSynchronize(context->stream);
    if (status==cudaSuccess) status=completed;
    cudaError_t restored=cudaSetDevice(previous);
    return int(status!=cudaSuccess?status:restored);
}

FAIE_EXPORT int faie_bf16_round(void* handle,const float* input,size_t count,float* output,size_t output_count) {
    if (!handle||!input||!output) return -1;
    FaieLinear* context=static_cast<FaieLinear*>(handle);
    std::lock_guard<std::mutex> guard(context->mutex);
    if (!count||count!=output_count||count>size_t(context->max_rows)*context->max_vectors) return -3;
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);
    if (status!=cudaSuccess) return int(status);
    status=cudaSetDevice(context->device);
    if (status!=cudaSuccess) return int(status);
    status=cudaMemcpyAsync(context->output,input,count*sizeof(float),cudaMemcpyHostToDevice,context->stream);
    if (status==cudaSuccess) {
        faie_bf16_round_kernel<<<unsigned((count+255)/256),256,0,context->stream>>>(context->output,count);
        status=cudaGetLastError();
    }
    if (status==cudaSuccess) status=cudaMemcpyAsync(output,context->output,count*sizeof(float),cudaMemcpyDeviceToHost,context->stream);
    cudaError_t completed=cudaStreamSynchronize(context->stream);
    if (status==cudaSuccess) status=completed;
    cudaError_t restored=cudaSetDevice(previous);
    return int(status!=cudaSuccess?status:restored);
}

FAIE_EXPORT int faie_projection_run(void* handle,const float* input,size_t input_count,
                                   float* output,size_t output_count,int vectors) {
    if (!handle||!input||!output) return -1;
    FaieLinear* context=static_cast<FaieLinear*>(handle);
    std::lock_guard<std::mutex> guard(context->mutex);
    if (!context->ready) return -2;
    if (vectors<1||vectors>context->max_vectors||input_count!=size_t(vectors)*context->columns||
        output_count!=size_t(vectors)*context->rows) return -3;
    if (context->columns%32) return -8;
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);
    if (status!=cudaSuccess) return int(status);
    status=cudaSetDevice(context->device);
    if (status!=cudaSuccess) return int(status);
    status=cudaMemcpyAsync(context->input,input,input_count*sizeof(float),cudaMemcpyHostToDevice,context->stream);
    if (status==cudaSuccess) {
        faie_quantize_activation_kernel<<<unsigned(input_count/32),32,0,context->stream>>>(context->input);
        status=cudaGetLastError();
    }
    if (status==cudaSuccess) {
        faie_projection_linear_kernel<<<dim3(context->rows,vectors),256,0,context->stream>>>(
            context->weights,context->scale_rows?context->scales:nullptr,context->input,context->output,
            context->rows,context->columns,context->format,context->scale_rows,context->scale_columns);
        status=cudaGetLastError();
    }
    if (status==cudaSuccess) status=cudaMemcpyAsync(output,context->output,output_count*sizeof(float),cudaMemcpyDeviceToHost,context->stream);
    cudaError_t completed=cudaStreamSynchronize(context->stream);
    if (status==cudaSuccess) status=completed;
    cudaError_t restored=cudaSetDevice(previous);
    return int(status!=cudaSuccess?status:restored);
}
