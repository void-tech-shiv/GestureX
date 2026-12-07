"""Optional CuPy CUDA verification and synchronized timing."""
from pathlib import Path
import cupy as cp
import numpy as np

def main():
    mod=cp.RawModule(code=Path(__file__).with_name('kernels.cu').read_text()); rng=cp.random.RandomState(12)
    def timed(name,grid,block,args):
        k=mod.get_function(name); k(grid,block,args); cp.cuda.Stream.null.synchronize(); start=cp.cuda.Event(); end=cp.cuda.Event(); start.record()
        for _ in range(20): k(grid,block,args)
        end.record();end.synchronize();print(name,cp.cuda.get_elapsed_time(start,end)/20,'ms (kernel only)')
    a=rng.standard_normal(100003,dtype=cp.float32);b=a*2;c=cp.empty_like(a);timed('vector_add',(128,),(256,),(a,b,c,np.int32(a.size)));cp.testing.assert_allclose(c,a+b)
    A=rng.standard_normal((259,273),dtype=cp.float32); B=rng.standard_normal((273,251),dtype=cp.float32); C=cp.empty((259,251),cp.float32)
    args=(A,B,C,np.int32(259),np.int32(273),np.int32(251))
    for name in ('matmul_naive','matmul_tiled'):
        timed(name,(16,17),(16,16),args);cp.testing.assert_allclose(C,A@B,rtol=1e-3,atol=3e-4)
    s=cp.empty(128,cp.float32);timed('reduce_blocks',(128,),(256,),(a,s,np.int32(a.size)));cp.testing.assert_allclose(s.sum(),a.sum(),rtol=1e-4,atol=1e-3)
    x=rng.standard_normal((259,31),dtype=cp.float32);y=cp.empty_like(x);timed('softmax_rows',(3,),(128,),(x,y,np.int32(259),np.int32(31)));e=cp.exp(x-x.max(1,keepdims=True));cp.testing.assert_allclose(y,e/e.sum(1,keepdims=True),rtol=1e-5,atol=1e-7)
if __name__=='__main__':main()
