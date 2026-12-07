"""CO1 benchmarks. Distinct workloads must never be compared as equivalent inference."""
import time
import numpy as np

def summarize(samples):
    a=np.asarray(samples,dtype=float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all() or np.any(a<=0):
        raise ValueError('positive finite timing samples required')
    return {'samples':len(a),'mean_ms':float(a.mean()),'p50_ms':float(np.percentile(a,50)),
            'p95_ms':float(np.percentile(a,95)),'throughput_per_s':float(1000/a.mean())}

def measure(fn,sync=lambda:None,warmup=10,runs=3,iterations=200):
    if warmup<0 or runs<1 or iterations<1: raise ValueError('invalid benchmark counts')
    for _ in range(warmup): fn(); sync()
    rows=[]
    for r in range(runs):
        for i in range(iterations):
            sync(); t=time.perf_counter_ns(); fn(); sync()
            rows.append({'run':r+1,'iteration':i+1,'ms':max(1,time.perf_counter_ns()-t)/1e6})
    return rows

def image_benchmark(encoded,model_path,hands=1,warmup=10,runs=3,iterations=200):
    import cv2,mediapipe as mp
    frame=cv2.imdecode(np.frombuffer(encoded,dtype=np.uint8),cv2.IMREAD_COLOR)
    if frame is None: raise ValueError('Unable to decode image')
    image=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    opts=mp.tasks.vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path),delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_hands=hands)
    with mp.tasks.vision.GestureRecognizer.create_from_options(opts) as model:
        result=model.recognize(image)
        rows=measure(lambda:model.recognize(image),warmup=warmup,runs=runs,iterations=iterations)
    labels=[{'label':g[0].category_name,'score':float(g[0].score)} for g in result.gestures if g]
    return rows,labels

def matmul_benchmark(size=512,warmup=10,runs=3,iterations=200):
    import torch
    gen=torch.Generator().manual_seed(30)
    a=torch.randn(size,size,generator=gen); b=torch.randn(size,size,generator=gen)
    reference=a@b; results={}; rows=[]
    for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
        x=a.to(device); y=b.to(device)
        sync=torch.cuda.synchronize if device=='cuda' else lambda:None
        out=torch.empty_like(x)
        with torch.inference_mode():
            samples=measure(lambda:torch.mm(x,y,out=out),sync,warmup,runs,iterations)
        actual=out.cpu()
        torch.testing.assert_close(actual,reference,rtol=1e-3,atol=3e-3)
        results[device]=summarize([r['ms'] for r in samples])
        rows.extend(dict(r,device=device) for r in samples)
    return results,rows
