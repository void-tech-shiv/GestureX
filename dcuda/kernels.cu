// W2 starter; validate on actual GPU before reporting speed.
#include <cuda_runtime.h>
#include <math.h>
extern "C" __global__ void vector_add(const float* a,const float* b,float* c,int n){
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)c[i]=a[i]+b[i];
}
extern "C" __global__ void matmul_naive(const float* a,const float* b,float* c,int m,int k,int n){
  int r=blockIdx.y*blockDim.y+threadIdx.y,col=blockIdx.x*blockDim.x+threadIdx.x;
  if(r<m&&col<n){float s=0;for(int i=0;i<k;i++)s+=a[r*k+i]*b[i*n+col];c[r*n+col]=s;}
}
extern "C" __global__ void matmul_tiled(const float* a,const float* b,float* c,int m,int k,int n){
  __shared__ float A[16][16],B[16][16]; int x=threadIdx.x,y=threadIdx.y,r=blockIdx.y*16+y,col=blockIdx.x*16+x;float s=0;
  for(int t=0;t<(k+15)/16;t++){
    int i=t*16+x,j=t*16+y;A[y][x]=(r<m&&i<k)?a[r*k+i]:0;B[y][x]=(j<k&&col<n)?b[j*n+col]:0;
    __syncthreads();for(int q=0;q<16;q++)s+=A[y][q]*B[q][x];__syncthreads();
  }if(r<m&&col<n)c[r*n+col]=s;
}
extern "C" __global__ void reduce_blocks(const float* x,float* out,int n){
  __shared__ float s[256];int t=threadIdx.x;float a=0;for(int i=blockIdx.x*blockDim.x+t;i<n;i+=gridDim.x*blockDim.x)a+=x[i];s[t]=a;__syncthreads();
  for(int d=128;d;d>>=1){if(t<d)s[t]+=s[t+d];__syncthreads();}if(!t)out[blockIdx.x]=s[0];
}
extern "C" __global__ void softmax_rows(const float* x,float* out,int rows,int cols){
  int r=blockIdx.x*blockDim.x+threadIdx.x;if(r>=rows)return;const float* a=x+r*cols;float* b=out+r*cols;float mx=-INFINITY,s=0;
  for(int i=0;i<cols;i++)mx=fmaxf(mx,a[i]);for(int i=0;i<cols;i++)s+=expf(a[i]-mx);for(int i=0;i<cols;i++)b[i]=expf(a[i]-mx)/s;
}
