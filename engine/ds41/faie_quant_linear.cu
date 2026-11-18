// FAIE quantized linear operations, newly authored 2026-11-16.
// Reuses FAIE's own arithmetic numeric decoder. No imported engine kernels,
// quantization tables, BLAS library, Torch or NumPy in this runtime.
#include "faie_format_decode.cu"
#include <mutex>
#include <new>

struct FaieLinear {
    int device, max_rows, max_columns, max_vectors;
    int rows=0, columns=0, format=0, scale_rows=0, scale_columns=0;
    bool ready=false;
    unsigned char *weights=nullptr, *scales=nullptr;
    float *input=nullptr, *output=nullptr;
    cudaStream_t stream=nullptr;
    size_t allocated_bytes=0;
    std::mutex mutex;
};

// One block owns one output row/vector. We decode weights directly into the
// dot-product and never materialize a float32 weight matrix.
__global__ void faie_linear_kernel(const unsigned char* weights,const unsigned char* scales,
    const float* input,float* output,int rows,int columns,int format,int scale_rows,int scale_columns) {
    __shared__ float partial[256];
    int row=blockIdx.x, vector=blockIdx.y, lane=threadIdx.x;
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
        // Explicit RN operations make the error model unambiguous: rounded
        // product, then rounded accumulation. Fast FMA is a separate future gate.
        sum=__fadd_rn(sum,__fmul_rn(weight,input[size_t(vector)*columns+column]));
    }
    partial[lane]=sum;
    __syncthreads();
    for (int stride=128;stride>0;stride/=2) {
        if (lane<stride) partial[lane]=__fadd_rn(partial[lane],partial[lane+stride]);
        __syncthreads();
    }
    if (lane==0) output[size_t(vector)*rows+row]=partial[0];
}

static cudaError_t faie_linear_release(FaieLinear* context) {
    cudaError_t first=cudaSuccess;
    auto keep=[&](cudaError_t status) { if (first==cudaSuccess) first=status; };
    if (context->stream) keep(cudaStreamSynchronize(context->stream));
    if (context->output) keep(cudaFree(context->output));
    if (context->input) keep(cudaFree(context->input));
    if (context->scales) keep(cudaFree(context->scales));
    if (context->weights) keep(cudaFree(context->weights));
    if (context->stream) keep(cudaStreamDestroy(context->stream));
    return first;
}

FAIE_EXPORT int faie_linear_create(int device,int rows,int columns,int vectors,void** result) {
    if (!result) return -1;
    *result=nullptr;
    if (rows<1||columns<1||vectors<1||rows>65536||columns>65536||vectors>8) return -2;
    size_t weight_bytes=size_t(rows)*columns;
    size_t scale_bytes=size_t(rows)*((size_t(columns)+31)/32);
    size_t input_bytes=size_t(vectors)*columns*sizeof(float);
    size_t output_bytes=size_t(vectors)*rows*sizeof(float);
    size_t total=weight_bytes+scale_bytes+input_bytes+output_bytes;
    if (weight_bytes>8u*1024u*1024u||total>16u*1024u*1024u) return -3;
    int previous=-1;
    cudaError_t status=cudaGetDevice(&previous);
    if (status!=cudaSuccess) return int(status);
    status=cudaSetDevice(device);
    if (status!=cudaSuccess) return int(status);
    FaieLinear* context=new(std::nothrow) FaieLinear;
    if (!context) { cudaSetDevice(previous); return -4; }
    context->device=device;context->max_rows=rows;context->max_columns=columns;context->max_vectors=vectors;
    context->allocated_bytes=total;
    do {
        status=cudaStreamCreateWithFlags(&context->stream,cudaStreamNonBlocking);
        if (status!=cudaSuccess) break;
        status=cudaMalloc(&context->weights,weight_bytes);
        if (status!=cudaSuccess) break;
        status=cudaMalloc(&context->scales,scale_bytes);
        if (status!=cudaSuccess) break;
        status=cudaMalloc(&context->input,input_bytes);
        if (status!=cudaSuccess) break;
        status=cudaMalloc(&context->output,output_bytes);
    } while (false);
    if (status!=cudaSuccess) { faie_linear_release(context);delete context;context=nullptr; }
    cudaError_t restored=cudaSetDevice(previous);
    if (status==cudaSuccess&&restored!=cudaSuccess) {
        cudaSetDevice(device);faie_linear_release(context);delete context;context=nullptr;
        cudaSetDevice(previous);status=restored;
    }
    if (status==cudaSuccess) *result=context;
    return int(status);
}

FAIE_EXPORT int faie_linear_upload(void* handle,const unsigned char* weights,size_t weight_bytes,
    const unsigned char* scales,size_t scale_bytes,int rows,int columns,int format,int scale_rows,int scale_columns) {
    if (!handle) return -1;
    FaieLinear* context=static_cast<FaieLinear*>(handle);
    std::lock_guard<std::mutex> guard(context->mutex);
    context->ready=false;
    if (!weights) return -1;
    if (rows<1||columns<1||rows>context->max_rows||columns>context->max_columns||format<0||format>1) return -2;
    if (format==1&&(columns&1)) return -3;
    size_t count=size_t(rows)*columns;
    if (weight_bytes!=(format==1?count/2:count)) return -4;
    if (scales) {
        // Fixed encoding contract: E8M0, 32 columns per scale, one row or 32-row tiles.
        if ((scale_rows!=1&&scale_rows!=32)||scale_columns!=32) return -5;
        size_t expected=((size_t(rows)+scale_rows-1)/scale_rows)*((size_t(columns)+31)/32);
        if (scale_bytes!=expected) return -6;
    } else if (scale_bytes||scale_rows||scale_columns) return -7;
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);
    if (status!=cudaSuccess) return int(status);
    status=cudaSetDevice(context->device);
    if (status!=cudaSuccess) return int(status);
    status=cudaMemcpyAsync(context->weights,weights,weight_bytes,cudaMemcpyHostToDevice,context->stream);
    if (status==cudaSuccess&&scales)
        status=cudaMemcpyAsync(context->scales,scales,scale_bytes,cudaMemcpyHostToDevice,context->stream);
    cudaError_t completed=cudaStreamSynchronize(context->stream);
    if (status==cudaSuccess) status=completed;
    cudaError_t restored=cudaSetDevice(previous);
    if (status==cudaSuccess) status=restored;
    if (status==cudaSuccess) {
        context->rows=rows;context->columns=columns;context->format=format;
        context->scale_rows=scales?scale_rows:0;context->scale_columns=scales?scale_columns:0;context->ready=true;
    }
    return int(status);
}

FAIE_EXPORT int faie_linear_run(void* handle,const float* input,size_t input_count,
                               float* output,size_t output_count,int vectors) {
    if (!handle||!input||!output) return -1;
    FaieLinear* context=static_cast<FaieLinear*>(handle);
    std::lock_guard<std::mutex> guard(context->mutex);
    if (!context->ready) return -2;
    if (vectors<1||vectors>context->max_vectors||input_count!=size_t(vectors)*context->columns||
        output_count!=size_t(vectors)*context->rows) return -3;
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);
    if (status!=cudaSuccess) return int(status);
    status=cudaSetDevice(context->device);
    if (status!=cudaSuccess) return int(status);
    status=cudaMemcpyAsync(context->input,input,input_count*sizeof(float),cudaMemcpyHostToDevice,context->stream);
    if (status==cudaSuccess) {
        faie_linear_kernel<<<dim3(context->rows,vectors),256,0,context->stream>>>(
            context->weights,context->scale_rows?context->scales:nullptr,context->input,context->output,
            context->rows,context->columns,context->format,context->scale_rows,context->scale_columns);
        status=cudaGetLastError();
    }
    if (status==cudaSuccess)
        status=cudaMemcpyAsync(output,context->output,output_count*sizeof(float),cudaMemcpyDeviceToHost,context->stream);
    cudaError_t completed=cudaStreamSynchronize(context->stream);
    if (status==cudaSuccess) status=completed;
    cudaError_t restored=cudaSetDevice(previous);
    return int(status!=cudaSuccess?status:restored);
}

FAIE_EXPORT int faie_linear_bytes(void* handle,size_t* result) {
    if (!handle||!result) return -1;
    *result=static_cast<FaieLinear*>(handle)->allocated_bytes;return 0;
}

FAIE_EXPORT int faie_linear_destroy(void** handle) {
    if (!handle||!*handle) return -1;
    FaieLinear* context=static_cast<FaieLinear*>(*handle);
    // Caller's lifetime contract: no concurrent destroy/use. Python adapter
    // serializes close/upload/run and disallows use after close.
    int previous=-1;cudaError_t status=cudaGetDevice(&previous);
    if (status!=cudaSuccess) return int(status);
    status=cudaSetDevice(context->device);
    if (status!=cudaSuccess) return int(status);
    cudaError_t released=faie_linear_release(context);delete context;*handle=nullptr;
    cudaError_t restored=cudaSetDevice(previous);
    return int(released!=cudaSuccess?released:restored);
}
