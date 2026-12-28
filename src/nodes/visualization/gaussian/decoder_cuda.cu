#include "decoder_cuda.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <mutex>

namespace lidar_core::nodes::view {
namespace {
void checked(cudaError_t err) {
    if (err!=cudaSuccess) throw std::runtime_error(std::string("Scene decoder CUDA: ")+cudaGetErrorString(err));
}

// One warp owns one anchor. The encoder, masked pooling and two affine
// layers never materialize an intermediate matrix in global memory.
__global__ void decode(const SceneWeights* w,const float* rows,float* outputs,int n) {
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i>=n) return;
    const int lane=threadIdx.x%32;
    const auto* x=rows+i*72+8;
    float sum=0,maximum=0;
    int valid=0;
    for (int v=0;v<4;++v) {
        const auto* a=x+16+12*v;
        if (a[11]==0) continue;
        ++valid;
        if (lane<12) {
            float feature=w->eb[lane];
            #pragma unroll
            for (int j=0;j<12;++j) feature+=a[j]*w->embed[j][lane];
            sum+=fmaxf(feature,0.f);
            maximum=fmaxf(maximum,feature);
        }
    }
    float h=w->fb[lane];
    #pragma unroll
    for (int j=0;j<16;++j) h+=x[j]*w->fuse[j][lane];
    const float avg=sum/max(1,valid);
    #pragma unroll
    for (int j=0;j<12;++j) h+=__shfl_sync(0xffffffff,avg,j)*w->fuse[16+j][lane];
    #pragma unroll
    for (int j=0;j<12;++j) h+=__shfl_sync(0xffffffff,maximum,j)*w->fuse[28+j][lane];
    h=fmaxf(0.f,h);
    const int k=lane%11;
    float y=w->ob[k];
    #pragma unroll
    for (int j=0;j<32;++j) y+=__shfl_sync(0xffffffff,h,j)*w->out[j][k];
    if (lane<11) outputs[11*i+lane]=y;
}

class CudaDecoder final:public DeviceDecoder {
    std::mutex mutex_;
    cudaStream_t stream=nullptr;
    cudaEvent_t start=nullptr,finish=nullptr;
    SceneWeights* weights=nullptr;
    float *inputs=nullptr,*result=nullptr;
    size_t capacity=0;
public:
    void init(const SceneWeights& w) {
        checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        checked(cudaEventCreate(&start));
        checked(cudaEventCreate(&finish));
        checked(cudaMalloc(&weights,sizeof(w)));
        checked(cudaMemcpyAsync(weights,&w,sizeof(w),cudaMemcpyHostToDevice,stream));
        checked(cudaStreamSynchronize(stream));
    }
    ~CudaDecoder() override {
        if (stream) cudaStreamSynchronize(stream);
        if (start) cudaEventDestroy(start);
        if (finish) cudaEventDestroy(finish);
        if (inputs) cudaFree(inputs);
        if (result) cudaFree(result);
        if (weights) cudaFree(weights);
        if (stream) cudaStreamDestroy(stream);
    }
    float infer(const DecoderBatch* batches,size_t count) override {
        static_assert(sizeof(DecoderBatch::Row)==72*sizeof(float));
        static_assert(sizeof(DecoderBatch::Result)==11*sizeof(float));
        size_t total=0;
        for (size_t k=0;k<count;++k) {
            const auto& b=batches[k];
            if (b.count>1000000-total || (b.count && (!b.inputs || !b.outputs)))
                throw std::invalid_argument("Invalid decoder batch");
            total+=b.count;
        }
        if (!total) return 0;
        std::lock_guard<std::mutex> lock(mutex_);
        if (capacity<total) {
            capacity=0;
            if (inputs) {checked(cudaFree(inputs));inputs=nullptr;}
            if (result) {checked(cudaFree(result));result=nullptr;}
            const size_t n=((total+65535)/65536)*65536;
            checked(cudaMalloc(&inputs,n*sizeof(DecoderBatch::Row)));
            checked(cudaMalloc(&result,n*sizeof(DecoderBatch::Result)));
            capacity=n;
        }
        try {
            size_t offset=0;
            for (size_t k=0;k<count;++k) {
                const auto& b=batches[k];
                if (b.count) checked(cudaMemcpyAsync(inputs+offset*72,b.inputs,b.count*sizeof(*b.inputs),
                                                      cudaMemcpyHostToDevice,stream));
                offset+=b.count;
            }
            checked(cudaEventRecord(start,stream));
            decode<<<(total+3)/4,128,0,stream>>>(weights,inputs,result,int(total));
            checked(cudaGetLastError());
            checked(cudaEventRecord(finish,stream));
            offset=0;
            for (size_t k=0;k<count;++k) {
                const auto& b=batches[k];
                if (b.count) checked(cudaMemcpyAsync(b.outputs,result+offset*11,b.count*sizeof(*b.outputs),
                                                      cudaMemcpyDeviceToHost,stream));
                offset+=b.count;
            }
            checked(cudaStreamSynchronize(stream));
        } catch (...) {cudaStreamSynchronize(stream);throw;}
        float elapsed=0;
        checked(cudaEventElapsedTime(&elapsed,start,finish));
        return elapsed;
    }
};
}
std::shared_ptr<DeviceDecoder> makeDeviceDecoder(const SceneWeights& w) {
    auto cuda=std::make_shared<CudaDecoder>();
    cuda->init(w);
    return cuda;
}
} // namespace lidar_core::nodes::view
