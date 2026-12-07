import numpy as np
class Optimizer:
    def __init__(self,params,kind,lr,wd=0.01):
        if kind not in ('sgd','momentum','adam','adamw'): raise ValueError(kind)
        self.params=params; self.kind=kind; self.lr=lr; self.wd=wd; self.t=0
        self.m=[np.zeros_like(p.data) for p in params]; self.v=[np.zeros_like(p.data) for p in params]
    def step(self):
        self.t+=1
        for i,p in enumerate(self.params):
            g=p.grad
            if g is None: continue
            if self.kind=='sgd': u=g
            elif self.kind=='momentum':
                self.m[i]=.9*self.m[i]+g; u=self.m[i]
            else:
                self.m[i]=.9*self.m[i]+.1*g; self.v[i]=.999*self.v[i]+.001*g*g
                u=(self.m[i]/(1-.9**self.t))/(np.sqrt(self.v[i]/(1-.999**self.t))+1e-8)
            if self.kind=='adamw': p.data*=1-self.lr*self.wd
            p.data-=self.lr*u
