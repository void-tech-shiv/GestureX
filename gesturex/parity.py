import numpy as np, torch
from dgrad import Tensor,cross_entropy

def run():
    torch.set_num_threads(1)
    rng=np.random.default_rng(7); x=rng.normal(size=(40,12)); y=rng.integers(0,4,40); w=rng.normal(size=(12,4))*.1
    a=Tensor(w.copy(),True); b=torch.tensor(w.copy(),requires_grad=True); tx=torch.tensor(x); ty=torch.tensor(y)
    dl=dg=0.
    for _ in range(100):
        la=cross_entropy(Tensor(x)@a,y); la.backward(); b.grad=None
        lb=torch.nn.functional.cross_entropy(tx@b,ty); lb.backward()
        dl=max(dl,abs(float(la.data)-lb.item())/max(1.,abs(lb.item())))
        dg=max(dg,float(np.max(np.abs(a.grad-b.grad.numpy()))))
        a.data-=.1*a.grad
        with torch.no_grad(): b-=.1*b.grad
    assert max(dl,dg)<1e-5
    print(f'CPU float64, 100 steps: max scaled loss difference={dl:.3e}; max absolute gradient difference={dg:.3e}')
if __name__=='__main__': run()
