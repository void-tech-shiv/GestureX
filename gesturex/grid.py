"""W4: subject-disjoint linear clip classifier; no MLP. Input NPZ x,y,subject,split,background."""
import argparse,csv,json,math,time
from pathlib import Path
import numpy as np
from dgrad import Tensor,cross_entropy
from dgrad.optim import Optimizer

def run(x,y,subjects,splits,bg,out,epochs=25,smoke=False):
    if x.ndim!=2 or y.ndim!=1 or not (len(x)==len(y)==len(subjects)==len(splits)==len(bg)): raise ValueError('bad feature shapes')
    tr=splits=='train'; va=splits=='val'; te=splits=='test'
    if not (tr.any() and va.any() and te.any()) or not np.all(tr|va|te): raise ValueError('split missing')
    groups=[set(subjects[m]) for m in (tr,va,te)]
    if any(a&b for i,a in enumerate(groups) for b in groups[i+1:]): raise ValueError('subject leakage')
    if not np.isfinite(x).all() or not np.issubdtype(y.dtype,np.integer) or not np.array_equal(np.unique(y[tr]),np.arange(y.max()+1)): raise ValueError('invalid features/labels')
    mean=x[tr].mean(0); sd=x[tr].std(0); x=(x-mean)/np.maximum(sd,1e-6)
    out=Path(out); out.mkdir(parents=True,exist_ok=True); records=[]; summary=[]
    for kind in ('sgd','momentum','adam','adamw'):
        for schedule in ('constant','cosine'):
            for lr in (.001,.01,.1):
                for seed in (11,22,33):
                    rng=np.random.default_rng(seed); w=Tensor(rng.normal(0,.01,(x.shape[1],int(y.max()+1))),True); b=Tensor(np.zeros((1,w.data.shape[1])),True); opt=Optimizer([w,b],kind,lr)
                    t=time.perf_counter(); losses=[]
                    for ep in range(epochs):
                        opt.lr=lr if schedule=='constant' else lr*(1+math.cos(math.pi*ep/epochs))/2
                        ix=rng.permutation(np.flatnonzero(tr))
                        for j in range(0,len(ix),32):
                            k=ix[j:j+32]; L=cross_entropy(Tensor(x[k])@w+b,y[k]); L.backward(); opt.step()
                        z=x[va]@w.data+b.data; loss=float(cross_entropy(Tensor(z),y[va]).data); acc=float((z.argmax(1)==y[va]).mean()); losses.append(loss)
                        records.append(dict(optimizer=kind,schedule=schedule,lr=lr,seed=seed,epoch=ep+1,val_loss=loss,val_accuracy=acc))
                    summary.append(dict(optimizer=kind,schedule=schedule,lr=lr,seed=seed,val_loss=loss,val_accuracy=acc,seconds=time.perf_counter()-t,first_epoch_loss_below_035=next((i+1 for i,l in enumerate(losses) if l<=.35),None)))
    for name,data in [('curves.csv',records),('runs.csv',summary)]:
        with (out/name).open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    bands=[]
    for k in sorted({(r['optimizer'],r['schedule'],r['lr']) for r in summary}):
        rr=[r for r in summary if (r['optimizer'],r['schedule'],r['lr'])==k]; a=[r['val_accuracy'] for r in rr]; bands.append(dict(optimizer=k[0],schedule=k[1],lr=k[2],mean_accuracy=float(np.mean(a)),min_accuracy=min(a),max_accuracy=max(a),mean_loss=float(np.mean([r['val_loss'] for r in rr]))))
    best=min(bands,key=lambda b:(b['mean_loss'],-b['mean_accuracy']))
    (out/'summary.json').write_text(json.dumps({'synthetic_smoke':smoke,'runs':len(summary),'validation_only':True,'best_validation_config':best,'seed_bands':bands,'lr_knee':'not inferred from coarse grid; run dedicated increasing-LR range test before claiming divergence knee','test_evaluated':False},indent=2))
    print('Completed',len(summary),'runs; synthetic smoke:',smoke)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--features'); p.add_argument('--smoke',action='store_true'); p.add_argument('--out',required=True); p.add_argument('--epochs',type=int,default=25); a=p.parse_args()
    if a.epochs<1 or bool(a.features)==a.smoke: p.error('choose exactly one of --features or --smoke; epochs > 0')
    if a.smoke:
        rng=np.random.default_rng(9); s=np.repeat(np.arange(10),30).astype(str); y=np.tile(np.arange(3),100); x=np.eye(3)[y]+rng.normal(0,.5,(300,3)); splits=np.where(s.astype(int)<6,'train',np.where(s.astype(int)<8,'val','test')); bg=np.tile(['clean','clutter','moving'],100)
    else:
        with np.load(a.features,allow_pickle=False) as f: x,y,s,splits,bg=[f[k] for k in ('x','y','subject','split','background')]
    run(x,y,s,splits,bg,a.out,a.epochs,a.smoke)
if __name__=='__main__':main()
