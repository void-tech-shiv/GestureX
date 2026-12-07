"""W4 baseline: pooled frame pixels + absolute adjacent-frame changes; not a learned backbone."""
import argparse,hashlib,json
from pathlib import Path
import cv2,numpy as np

def extract(path):
    cap=cv2.VideoCapture(str(path)); frames=[]; prev=None; motions=[]
    try:
        while True:
            ok,f=cap.read()
            if not ok: break
            q=cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(16,16)).astype(np.float32).ravel()/255
            frames.append(q)
            if prev is not None: motions.append(np.abs(q-prev))
            prev=q
    finally: cap.release()
    if len(frames)<2: raise ValueError(f'cannot decode at least 2 frames: {path}')
    return np.concatenate([np.mean(frames,axis=0),np.mean(motions,axis=0)])
def main():
    p=argparse.ArgumentParser(); p.add_argument('seal'); p.add_argument('root'); p.add_argument('output'); a=p.parse_args(); root=Path(a.root).resolve(); manifest=json.loads(Path(a.seal).read_text()); rows=manifest['clips']; labels=sorted({r['label'] for r in rows if r['split']=='train'}); x=[]
    for r in rows:
        path=(root/r['path']).resolve(); path.relative_to(root)
        with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=r['sha256']: raise ValueError(f'clip changed: {path}')
        x.append(extract(path))
    np.savez_compressed(a.output,x=np.asarray(x),y=np.asarray([labels.index(r['label']) for r in rows]),subject=np.asarray([r['subject'] for r in rows]),split=np.asarray([r['split'] for r in rows]),background=np.asarray([r['background'] for r in rows]),labels=np.asarray(labels))
if __name__=='__main__': main()
