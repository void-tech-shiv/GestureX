"""W1: official pretrained MediaPipe gesture recognizer, UI-only action."""
import argparse,csv,time
from pathlib import Path
import cv2,numpy as np

def main():
    import mediapipe as mp
    p=argparse.ArgumentParser(); p.add_argument('--model',default='gesture_recognizer.task'); p.add_argument('--subject',required=True); p.add_argument('--background',choices=['clean','clutter','moving'],required=True); p.add_argument('--camera',type=int,default=0); p.add_argument('--out',required=True); a=p.parse_args()
    opts=mp.tasks.vision.GestureRecognizerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=a.model),running_mode=mp.tasks.vision.RunningMode.VIDEO)
    cap=cv2.VideoCapture(a.camera); cap.set(cv2.CAP_PROP_FPS,30)
    if not cap.isOpened(): raise RuntimeError('camera unavailable')
    rows=[]; start=time.perf_counter_ns(); last=-1; previous=''; count=0
    try:
        with mp.tasks.vision.GestureRecognizer.create_from_options(opts) as model:
            while True:
                t0=time.perf_counter_ns(); ok,frame=cap.read(); t1=time.perf_counter_ns()
                if not ok: break
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); t2=time.perf_counter_ns(); stamp=max(last+1,(t2-start)//1_000_000); last=stamp
                result=model.recognize_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),int(stamp)); t3=time.perf_counter_ns()
                g=result.gestures[0][0] if result.gestures and result.gestures[0] else None
                label=g.category_name if g and g.score>=.65 else 'None'; score=g.score if g else 0.
                if label!=previous and label!='None': count+=1
                previous=label
                cv2.putText(frame,f'{label} | {count} actions',(12,38),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,0),2)
                cv2.imshow('GestureX W1 - Q to quit',frame); key=cv2.waitKey(1); t4=time.perf_counter_ns()
                rows.append([a.subject,a.background,stamp,label,score,*[(b-c)/1e6 for b,c in [(t1,t0),(t2,t1),(t3,t2),(t4,t3),(t4,t0)]]])
                if key&255==ord('q'): break
    finally:
        cap.release(); cv2.destroyAllWindows()
        out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True)
        with out.open('x',newline='') as f:
            w=csv.writer(f); w.writerow(['subject','background','frame_ms','label','score','read_ms','preprocess_ms','inference_ms','ui_submit_ms','loop_ms']); w.writerows(rows)
        if rows: print('Host loop p95 ms (NOT physical onset-to-display):',np.percentile([r[-1] for r in rows],95))
if __name__=='__main__': main()
