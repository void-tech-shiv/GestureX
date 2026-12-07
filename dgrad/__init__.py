"""Small original CPU reverse-mode engine for W3–4."""
import numpy as np

def unbroadcast(g, shape):
    while g.ndim > len(shape): g = g.sum(axis=0)
    for i, n in enumerate(shape):
        if n == 1 and g.shape[i] != 1: g = g.sum(axis=i, keepdims=True)
    return g.reshape(shape)

class Tensor:
    def __init__(self, data, requires_grad=False, parents=(), vjp=None):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad, self.parents, self.vjp = requires_grad, parents, vjp
        self.grad = None
    def acc(self, g):
        if self.requires_grad:
            g = unbroadcast(np.asarray(g), self.data.shape)
            self.grad = g.copy() if self.grad is None else self.grad + g
    def backward(self):
        if self.data.size != 1: raise ValueError('scalar loss required')
        order, seen = [], set()
        def visit(t):
            if id(t) not in seen:
                seen.add(id(t))
                for p in t.parents: visit(p)
                order.append(t)
        visit(self)
        for t in order: t.grad = None
        self.grad = np.ones_like(self.data)
        for t in reversed(order):
            if t.vjp is not None and t.grad is not None: t.vjp(t.grad)
    def __add__(self, b):
        b = as_tensor(b); return op(self.data+b.data, (self,b), lambda g: (self.acc(g),b.acc(g)))
    def __mul__(self,b):
        b=as_tensor(b); return op(self.data*b.data,(self,b),lambda g:(self.acc(g*b.data),b.acc(g*self.data)))
    def __matmul__(self,b):
        b=as_tensor(b)
        if self.data.ndim!=2 or b.data.ndim!=2: raise ValueError('2D matmul only')
        return op(self.data@b.data,(self,b),lambda g:(self.acc(g@b.data.T),b.acc(self.data.T@g)))
    def relu(self): return op(np.maximum(self.data,0),(self,),lambda g:self.acc(g*(self.data>0)))
    def sum(self): return op(self.data.sum(),(self,),lambda g:self.acc(np.ones_like(self.data)*g))
    def mean(self): return self.sum()*(1/self.data.size)

def as_tensor(x): return x if isinstance(x,Tensor) else Tensor(x)
def op(data, parents, vjp): return Tensor(data,any(p.requires_grad for p in parents),parents,vjp)
def cross_entropy(z,y):
    y=np.asarray(y); n,c=z.data.shape
    if y.shape!=(n,) or n==0 or not np.issubdtype(y.dtype,np.integer) or np.any((y<0)|(y>=c)): raise ValueError('invalid labels')
    shifted=z.data-z.data.max(axis=1,keepdims=True)
    e=np.exp(shifted); p=e/e.sum(axis=1,keepdims=True)
    loss=np.mean(np.log(e.sum(axis=1))-shifted[np.arange(n),y])
    def vjp(g):
        d=p.copy(); d[np.arange(n),y]-=1; z.acc(g*d/n)
    return op(loss,(z,),vjp)
def gradcheck(f,*args,h=6e-6):
    out=f(*args); out.backward(); errors=[]
    for a in args:
        analytic=a.grad.copy(); numeric=np.zeros_like(a.data)
        for i in np.ndindex(a.data.shape):
            old=a.data[i]
            try:
                a.data[i]=old+h; plus=float(f(*args).data)
                a.data[i]=old-h; minus=float(f(*args).data)
            finally: a.data[i]=old
            numeric[i]=(plus-minus)/(2*h)
        errors.append(float(np.max(np.abs(analytic-numeric))/max(1.,np.max(np.abs(numeric)))))
    return max(errors)
