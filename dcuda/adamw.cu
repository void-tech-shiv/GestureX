#include <cuda_runtime.h>
#include <math.h>
extern "C" __global__ void adamw(float* p,const float* g,float* m,float* v,int n,float lr,float wd,float bc1,float bc2){
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){float a=.9f*m[i]+.1f*g[i],b=.999f*v[i]+.001f*g[i]*g[i];m[i]=a;v[i]=b;p[i]=p[i]*(1-lr*wd)-lr*(a/bc1)/(sqrtf(b/bc2)+1e-8f);}
}
