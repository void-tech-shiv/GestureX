import numpy as np, pytest
from dgrad import Tensor, cross_entropy, gradcheck
rng=np.random.default_rng(3)
T=lambda a:Tensor(a,True)
@pytest.mark.parametrize('case',range(11))
def test_grad(case):
    x=T(rng.normal(size=(3,4))); y=T(rng.normal(size=(3,4))); b=T(rng.normal(size=(1,4))); w=T(rng.normal(size=(4,3)))
    cases=[(lambda x,y:(x+y).sum(),(x,y)),(lambda x,y:(x*y).sum(),(x,y)),(lambda x,b:(x+b).sum(),(x,b)),(lambda x,b:(x*b).sum(),(x,b)),(lambda x,w:(x@w).sum(),(x,w)),(lambda x:x.relu().sum(),(x,)),(lambda x:x.sum(),(x,)),(lambda x:x.mean(),(x,)),(lambda x:(x*x+x).sum(),(x,)),(lambda x:cross_entropy(x,np.array([0,1,2])),(x,)),(lambda x,w:cross_entropy(x@w,np.array([0,1,2])),(x,w))]
    f,args=cases[case]; assert gradcheck(f,*args)<1e-5
