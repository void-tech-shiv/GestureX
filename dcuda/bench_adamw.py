from pathlib import Path
import cupy as cp
import numpy as np

def main():
    mod=cp.RawModule(code=Path(__file__).with_name('adamw.cu').read_text())
    a=cp.random.RandomState(12).standard_normal(100003,dtype=cp.float32);g=a*2;p=a.copy();m=cp.zeros_like(p);v=cp.zeros_like(p)
    args=(p,g,m,v,np.int32(p.size),np.float32(.001),np.float32(.01),np.float32(.1),np.float32(.001))
    mod.get_function('adamw')((128,),(256,),args)
    cp.testing.assert_allclose(p,a*(1-.001*.01)-.001*g/(cp.abs(g)+1e-8),rtol=1e-5,atol=1e-7)
    print('adamw first-step parity passed')
if __name__=='__main__':main()
