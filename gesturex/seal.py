"""Seal real clip manifests, not synthetic subject claims."""
import argparse,csv,hashlib,json,random
from pathlib import Path
CAP=25_000_000_000

def seal(rows,root,seed=30):
    if not rows: raise ValueError('empty corpus')
    root=Path(root).resolve(); seen=set(); total=0; clean=[]
    for r in rows:
        for key in ('path','subject','label','background','source'):
            if not r.get(key,'').strip(): raise ValueError('missing '+key)
        if r['background'] not in ('clean','clutter','moving'): raise ValueError('invalid background')
        p=(root/r['path']).resolve(); p.relative_to(root)
        if not p.is_file(): raise ValueError(f'missing file {p}')
        n=p.stat().st_size; total+=n
        if total>CAP: raise ValueError('25 GB cap exceeded')
        with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest in seen: raise ValueError('duplicate clip content')
        seen.add(digest); clean.append(dict(r,bytes=n,sha256=digest))
    subjects=sorted({r['subject'] for r in clean}); random.Random(seed).shuffle(subjects)
    if len(subjects)<5: raise ValueError('need at least five distinct subjects')
    n=max(1,len(subjects)//5); groups={'test':subjects[:n],'val':subjects[n:2*n],'train':subjects[2*n:]}
    for r in clean: r['split']=next(k for k,v in groups.items() if r['subject'] in v)
    train_labels={r['label'] for r in clean if r['split']=='train'}
    if any(r['label'] not in train_labels for r in clean): raise ValueError('held-out label absent in train')
    if not all(any(r['split']=='test' and r['background']==bg for r in clean) for bg in ('clean','clutter','moving')): raise ValueError('V2 test needs clean, clutter and moving conditions')
    return {'seed':seed,'cap_bytes':CAP,'total_bytes':total,'subjects':groups,'clips':clean}
def main():
    p=argparse.ArgumentParser(); p.add_argument('manifest'); p.add_argument('root'); p.add_argument('output'); a=p.parse_args()
    with open(a.manifest,newline='',encoding='utf8') as f: result=seal(list(csv.DictReader(f)),a.root)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8') as f: json.dump(result,f,indent=2)
    print('sealed:',result['subjects'],'bytes:',result['total_bytes'],'SHA256:',hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__': main()
