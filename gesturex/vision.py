"""VisionPort-aligned v0.1–v0.5: one pretrained detector, comparable workloads."""
import argparse,csv,hashlib,json,shutil,sys,time
from pathlib import Path
from gesturex.benchmarks import measure,summarize

def digest(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def write_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')

def require_gpu():
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable in this interpreter; install a compatible CUDA PyTorch build.')
    return torch

def load_model(path):
    from ultralytics import YOLO
    p=Path(path)
    if not p.is_file(): raise FileNotFoundError(f'{p}: obtain the official HaGRID gesture checkpoint; see docs/VISIONPORT.md')
    if p.suffix not in ('.pt','.engine','.onnx'): raise ValueError('Expected .pt, .onnx or .engine')
    return YOLO(str(p),task='detect')

def predict(model,image,device,imgsz,conf=.25):
    return model.predict(source=image,device=device,imgsz=imgsz,conf=conf,rect=False,verbose=False)[0]

def benchmark(path,image_path,device,imgsz,runs,iterations,out):
    import cv2,torch
    gpu=device=='0'
    if gpu: require_gpu()
    if Path(path).suffix=='.engine' and not gpu: raise ValueError('TensorRT engine requires GPU')
    image=cv2.imread(str(image_path))
    if image is None: raise ValueError('Cannot read input image')
    model=load_model(path)
    fn=lambda:predict(model,image,device,imgsz)
    sync=torch.cuda.synchronize if gpu else lambda:None
    fn();sync()
    if gpu: torch.cuda.reset_peak_memory_stats()
    rows=measure(fn,sync,warmup=10,runs=runs,iterations=iterations)
    result=fn();sync()
    report=dict(summarize([r['ms'] for r in rows]),artifact=str(path),sha256=digest(path),
        artifact_bytes=Path(path).stat().st_size,image_sha256=digest(image_path),device=device,
        gpu_name=torch.cuda.get_device_name(0) if gpu else None,imgsz=imgsz,batch=1,
        torch_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()) if gpu else None,
        scope='model.predict wall time including preprocessing/postprocessing, excluding file decode and camera',
        detections=[{'class':result.names[int(b.cls.item())],'confidence':float(b.conf.item())} for b in result.boxes])
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    write_json(out/'summary.json',report)
    with (out/'timings.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['run','iteration','ms']);w.writeheader();w.writerows(rows)
    print(json.dumps(report,indent=2))

def build_dataset(manifest,root,out,names):
    """CSV: path,subject,split,background. Images under images/, matching YOLO labels under labels/."""
    root=Path(root).resolve();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    if not names: raise ValueError('Missing class names')
    groups={'train':set(),'val':set(),'test':set()}; images={k:[] for k in groups}; hashes=set()
    records=[]; total=0
    with open(manifest,newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            split=row['split'].strip();subject=row['subject'].strip();bg=row['background'].strip()
            if split not in groups or not subject or bg not in ('clean','clutter','moving'): raise ValueError('Invalid subject/split/background')
            p=(root/row['path']).resolve();rel=p.relative_to(root)
            if len(rel.parts)<2 or rel.parts[0]!='images' or p.suffix.lower() not in ('.jpg','.jpeg','.png'): raise ValueError('Image must be under images/')
            label=root/'labels'/Path(*rel.parts[1:]).with_suffix('.txt')
            if not p.is_file() or not label.is_file(): raise ValueError(f'Missing image or label: {p}')
            for line in label.read_text().splitlines():
                fields=line.split()
                if len(fields)!=5: raise ValueError(f'Invalid detection annotation: {label}')
                cid=int(fields[0]);xywh=list(map(float,fields[1:]))
                if cid not in names or not all(0<=v<=1 for v in xywh) or min(xywh[2:])<=0: raise ValueError(f'Invalid class/box: {label}')
            sha=digest(p)
            if sha in hashes: raise ValueError('Duplicate image content')
            hashes.add(sha);groups[split].add(subject);images[split].append(str(p))
            total+=p.stat().st_size+label.stat().st_size
            if total>25_000_000_000: raise ValueError('Selected image/label corpus exceeds 25 GB')
            records.append(dict(path=str(p),subject=subject,split=split,background=bg,sha256=sha,label_sha256=digest(label)))
    sets=list(groups.values())
    if not all(sets) or any(a&b for i,a in enumerate(sets) for b in sets[i+1:]): raise ValueError('Train/val/test subjects must be nonempty and disjoint')
    if {r['background'] for r in records if r['split']=='test'}!={'clean','clutter','moving'}: raise ValueError('Test needs all three backgrounds')
    for split,paths in images.items(): (out/f'{split}.txt').write_text('\n'.join(paths)+'\n',encoding='utf8')
    cfg={'path':str(out),'names':names,**{k:str(out/f'{k}.txt') for k in groups}}
    write_json(out/'dataset.yaml',cfg) # JSON is valid YAML.
    write_json(out/'seal.json',{'subjects':{k:sorted(v) for k,v in groups.items()},'records':records,'bytes':total,'manifest_sha256':digest(manifest)})
    print('Dataset:',out/'dataset.yaml','train calibration images:',len(images['train']))
    return cfg

def verified_dataset(data):
    data=Path(data).resolve()
    cfg=json.loads(data.read_text()); seal=json.loads((data.parent/'seal.json').read_text())
    groups={k:set(v) for k,v in seal['subjects'].items()}; sets=list(groups.values())
    if set(groups)!=set(['train','val','test']) or not all(sets) or any(a&b for i,a in enumerate(sets) for b in sets[i+1:]): raise ValueError('Subject leakage')
    seen=set()
    for split in groups:
        rows=[r for r in seal['records'] if r['split']==split]
        if set(r['subject'] for r in rows)!=groups[split]: raise ValueError('Seal subject mismatch')
        if Path(cfg[split]).read_text().splitlines()!=[r['path'] for r in rows]: raise ValueError('Dataset list changed')
        for r in rows:
            p=Path(r['path']);parts=list(p.parts);i=max(i for i,v in enumerate(parts) if v=='images');parts[i]='labels';label=Path(*parts).with_suffix('.txt')
            if digest(p)!=r['sha256'] or digest(label)!=r['label_sha256'] or r['sha256'] in seen: raise ValueError('Data changed or duplicate')
            seen.add(r['sha256'])
    return seal

def export(path,mode,imgsz,out,data=None):
    import ultralytics
    p=Path(path)
    if p.suffix!='.pt': raise ValueError('Export requires original trusted .pt checkpoint')
    if mode!='onnx': require_gpu()
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    kwargs={'format':'onnx' if mode=='onnx' else 'engine','imgsz':imgsz,'batch':1,'dynamic':False,'device':'cpu' if mode=='onnx' else 0}
    if mode=='int8':
        if not data: raise ValueError('INT8 requires representative training calibration data; never default COCO')
        seal=verified_dataset(data)
        count=sum(r['split']=='train' for r in seal['records'])
        if count<100: raise ValueError('Need at least 100 representative train images; target 500')
        kwargs.update(data=str(Path(data).resolve()),split='train',fraction=1.0)
    local=out/f'gesture-{mode}.pt'
    if local.resolve()!=p.resolve(): shutil.copy2(p,local)
    model=load_model(local)
    # New Ultralytics uses quantize; older versions use half/int8.
    from ultralytics.cfg import DEFAULT_CFG_DICT
    if 'quantize' in DEFAULT_CFG_DICT: kwargs['quantize']={'onnx':32,'fp16':16,'int8':8}[mode]
    else: kwargs.update(half=mode=='fp16',int8=mode=='int8')
    result=Path(model.export(**kwargs))
    if not result.is_file(): raise RuntimeError('Export did not produce requested artifact')
    write_json(out/f'{mode}-export.json',{'mode':mode,'source_sha256':digest(p),'artifact':str(result),'sha256':digest(result),'bytes':result.stat().st_size,'ultralytics':ultralytics.__version__,'options':kwargs,'calibration_seal_sha256':digest(Path(data).parent/'seal.json') if mode=='int8' else None})
    print('Exported:',result)

def evaluate(path,data,device,imgsz,out):
    if device=='0': require_gpu()
    if Path(path).suffix=='.engine' and device!='0': raise ValueError('TensorRT engine requires GPU')
    seal=verified_dataset(data);model=load_model(path)
    metrics=model.val(data=str(Path(data).resolve()),split='test',imgsz=imgsz,batch=1,device=device,verbose=False,plots=False,project=str(Path(out).parent),name=Path(out).stem)
    report={'artifact':str(path),'sha256':digest(path),'data_seal_sha256':digest(Path(data).parent/'seal.json'),'device':device,'imgsz':imgsz,
            'test_subjects':len(seal['subjects']['test']),'precision':float(metrics.box.mp),'recall':float(metrics.box.mr),'map50':float(metrics.box.map50),'map50_95':float(metrics.box.map)}
    write_json(out,report);print(json.dumps(report,indent=2))

def live(path,device,imgsz,index,backend):
    import cv2,torch
    from gesturex.capture import open_camera,read_frame
    if device=='0': require_gpu()
    if Path(path).suffix=='.engine' and device!='0': raise ValueError('TensorRT engine requires GPU')
    model=load_model(path);cap=open_camera(cv2,index,backend)
    name='GestureX | YOLO gesture detection'
    try:
        cv2.namedWindow(name,cv2.WINDOW_NORMAL)
        while True:
            frame=read_frame(cap,on_retry=lambda:cv2.waitKey(1)&255 in (27,ord('q')))
            if frame is None: break
            start=time.perf_counter();r=predict(model,frame,device,imgsz)
            if device=='0': torch.cuda.synchronize()
            ms=(time.perf_counter()-start)*1000
            view=r.plot();cv2.putText(view,f'{device} | prediction {ms:.1f} ms | Q to exit',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
            cv2.imshow(name,view)
            if cv2.waitKey(1)&255 in (27,ord('q')): break
            if cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)==0: break
    finally: cap.release();cv2.destroyAllWindows()

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    def common(q):
        q.add_argument('--weights',default='models/YOLOv10n_gestures.pt');q.add_argument('--imgsz',type=int,default=320)
    q=sub.add_parser('live');common(q);q.add_argument('--device',choices=['cpu','0'],default='cpu');q.add_argument('--camera',type=int,default=0);q.add_argument('--backend',choices=['auto','dshow','msmf'],default='dshow' if sys.platform=='win32' else 'auto')
    q=sub.add_parser('bench');common(q);q.add_argument('--device',choices=['cpu','0'],default='cpu');q.add_argument('--image',required=True);q.add_argument('--runs',type=int,default=3);q.add_argument('--iterations',type=int,default=200);q.add_argument('--out',required=True)
    q=sub.add_parser('dataset');q.add_argument('--weights',default='models/YOLOv10n_gestures.pt');q.add_argument('--manifest',required=True);q.add_argument('--root',required=True);q.add_argument('--out',required=True)
    q=sub.add_parser('export');common(q);q.add_argument('--mode',choices=['onnx','fp16','int8'],required=True);q.add_argument('--data');q.add_argument('--out',default='models/exports')
    q=sub.add_parser('eval');common(q);q.add_argument('--device',choices=['cpu','0'],default='cpu');q.add_argument('--data',required=True);q.add_argument('--out',required=True)
    a=p.parse_args()
    if hasattr(a,'imgsz') and (a.imgsz<32 or a.imgsz%32): p.error('imgsz must be a positive multiple of 32')
    if a.cmd=='live': live(a.weights,a.device,a.imgsz,a.camera,a.backend)
    elif a.cmd=='bench': benchmark(a.weights,a.image,a.device,a.imgsz,a.runs,a.iterations,a.out)
    elif a.cmd=='dataset': build_dataset(a.manifest,a.root,a.out,load_model(a.weights).names)
    elif a.cmd=='export': export(a.weights,a.mode,a.imgsz,a.out,a.data)
    elif a.cmd=='eval': evaluate(a.weights,a.data,a.device,a.imgsz,a.out)
if __name__=='__main__': main()
