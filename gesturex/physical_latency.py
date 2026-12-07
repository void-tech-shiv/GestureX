"""Analyze manually annotated high-speed reference videos; never equate host timings with onset latency."""
import csv,sys,json,numpy as np
from collections import defaultdict

def main():
    groups=defaultdict(list)
    with open(sys.argv[1],newline='') as f:
        for r in csv.DictReader(f):
            fps=float(r['reference_fps']); start=int(r['onset_frame']); action=r['action_frame'].strip()
            if not np.isfinite(fps) or fps<=0: raise ValueError('invalid fps')
            latency=None if not action else 1000*(int(action)-start)/fps
            if latency is not None and latency<0: raise ValueError('invalid frames')
            groups[r['subject'],r['background']].append((r['expected']==r['observed'] and latency is not None,latency))
    for (s,b),rs in sorted(groups.items()):
        vals=[l for ok,l in rs if ok]; print(json.dumps({'subject':s,'background':b,'trials':len(rs),'accuracy':len(vals)/len(rs),'correct_action_p95_ms':float(np.percentile(vals,95)) if vals else None,'miss_or_wrong':len(rs)-len(vals)}))
if __name__=='__main__': main()
