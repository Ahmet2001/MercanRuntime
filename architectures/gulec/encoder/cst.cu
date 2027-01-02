#include <cuda_runtime.h>
#include "../core/cst.hpp"
#include <cuda_bf16.h>
#include <stdint.h>
__device__ float sum512(float x, float* sm) {
    int i=threadIdx.x; sm[i]=x; __syncthreads();
    for(int n=256;n;n>>=1){if(i<n)sm[i]+=sm[i+n];__syncthreads();}
    float s=sm[0];__syncthreads();return s;
}
__global__ void cst(const float* w,const float* m,const float* rn,const float* on,const int8_t* signs,const int64_t* ri,const int64_t* ro,const int64_t* mi,const int64_t* mo,float* out) {
    int i=blockIdx.x,d=threadIdx.x;
    __shared__ float sm[512];
    int64_t a=ro[i],b=ro[i+1]; float r=0;
    for(int64_t j=a;j<b;j++)r+=w[ri[j]*512+d]*float(signs[(j-a)*512+d]);
    r*=rsqrtf(float(b-a));
    r=r*rsqrtf(sum512(r*r,sm)/512.f+1.1920928955078125e-7f)*rn[d];
    a=mo[i];b=mo[i+1];
    if(b>a) {
        float z=0;
        for(int64_t j=a;j<b;j++)z+=m[mi[j]*512+d]*gulec::position_weight(static_cast<std::size_t>(j-a));
        z*=rsqrtf(float(b-a));
        float u=r+__bfloat162float(__float2bfloat16_rn(z));
        r=u*rsqrtf(sum512(u*u,sm)/512.f+1.1920928955078125e-7f)*on[d];
    }
    out[i*512+d]=r;
}
extern "C" void gulec_cst(const float* w,const float* m,const float* rn,const float* on,const int8_t* signs,const int64_t* ri,const int64_t* ro,const int64_t* mi,const int64_t* mo,float* out,int n,cudaStream_t st) {
    cst<<<n,512,0,st>>>(w,m,rn,on,signs,ri,ro,mi,mo,out);
}
