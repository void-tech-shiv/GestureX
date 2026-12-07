"""W1 visual demo using pretrained MediaPipe outputs, not a trained W8 model."""
import argparse
from collections import deque
from pathlib import Path
import time
import sys
from gesturex.capture import open_camera, read_frame

# MediaPipe's 21-point hand topology.
CONNECTIONS = (
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),
    (15,16),(13,17),(0,17),(17,18),(18,19),(19,20),
)

def main():
    import cv2
    import mediapipe as mp
    import numpy as np
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',default='gesture_recognizer.task')
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--confidence',type=float,default=.65)
    p.add_argument('--hands',type=int,choices=[1,2],default=2)
    p.add_argument('--backend',choices=['auto','dshow','msmf'],default='dshow' if sys.platform=='win32' else 'auto')
    p.add_argument('--fps',type=int,default=0,help='0 keeps native camera mode; positive values request FPS')
    a=p.parse_args()
    if a.fps<0: p.error('fps cannot be negative')
    if not 0<=a.confidence<=1: p.error('confidence must be in [0,1]')
    if not Path(a.model).is_file(): p.error('gesture_recognizer.task not found; see README or docs/W1.md')
    vision=mp.tasks.vision
    options=vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=a.model),
        running_mode=vision.RunningMode.VIDEO,num_hands=a.hands)
    cap=open_camera(cv2,a.camera,a.backend,a.fps)
    print(f'Camera index={a.camera}, backend={cap.getBackendName()}, native mode={cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}',flush=True)
    name='GestureX | Live gesture studio'
    cyan=(235,210,40); green=(115,235,90); white=(238,242,249); muted=(154,166,185)
    timings=deque(maxlen=120); frame_times=deque(maxlen=60)
    start=time.perf_counter_ns(); last=-1; landmarks_visible=True
    def text(img,s,x,y,color=white,scale=.5,thick=1):
        cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,thick,cv2.LINE_AA)
    try:
        cv2.namedWindow(name,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name,1080,650)
        with vision.GestureRecognizer.create_from_options(options) as model:
            while True:
                frame=read_frame(cap,attempts=20,on_retry=lambda: cv2.waitKey(1)&255 in (ord('q'),27))
                if frame is None:
                    print('Camera preview stopped by user.',flush=True)
                    break
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                stamp=max(last+1,(time.perf_counter_ns()-start)//1_000_000); last=stamp
                image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
                t=time.perf_counter_ns(); result=model.recognize_for_video(image,int(stamp))
                timings.append((time.perf_counter_ns()-t)/1e6)
                h,w=frame.shape[:2]
                # Mirror only the display. Inference coordinates stay on the original frame.
                view=cv2.flip(frame,1)
                detections=[]
                for i,hand in enumerate(result.hand_landmarks):
                    points=[(int((1-lm.x)*(w-1)),int(lm.y*(h-1))) for lm in hand]
                    gs=result.gestures[i] if i<len(result.gestures) else []
                    hs=result.handedness[i] if i<len(result.handedness) else []
                    score=float(gs[0].score) if gs else 0.
                    label=gs[0].category_name if gs and score>=a.confidence else 'None'
                    side=hs[0].category_name if hs else 'Unknown'
                    color=green if i==0 else cyan
                    detections.append((side,label,score,len(points)))
                    if landmarks_visible and len(points)==21:
                        for u,v in CONNECTIONS:
                            cv2.line(view,points[u],points[v],color,2,cv2.LINE_AA)
                        for pt in points:
                            cv2.circle(view,pt,4,(25,30,35),-1,cv2.LINE_AA)
                            cv2.circle(view,pt,3,(255,255,255),-1,cv2.LINE_AA)
                        x=max(6,min(w-125,min(pt[0] for pt in points)))
                        y=max(24,min(h-8,min(pt[1] for pt in points)-10))
                        text(view,label.replace('_',' '),x,y,color,.55,2)
                # Fixed-size presentation area makes the telemetry readable across camera resolutions.
                canvas=np.full((680,1120,3),(20,24,32),dtype=np.uint8)
                text(canvas,'GESTURE X  /  LIVE STUDIO',24,35,white,.85,2)
                text(canvas,'W1 BASELINE  |  PRETRAINED MEDIAPIPE  |  CPU',25,59,muted,.45)
                scale=min(728/w,550/h); vw,vh=max(1,int(w*scale)),max(1,int(h*scale))
                vx,vy=24+(728-vw)//2,82+(550-vh)//2
                canvas[vy:vy+vh,vx:vx+vw]=cv2.resize(view,(vw,vh))
                cv2.rectangle(canvas,(23,81),(753,633),(63,78,96),1)
                x=775
                cv2.rectangle(canvas,(x,82),(1095,633),(36,44,57),-1)
                frame_times.append(time.perf_counter())
                fps=(len(frame_times)-1)/(frame_times[-1]-frame_times[0]) if len(frame_times)>1 and frame_times[-1]>frame_times[0] else 0
                text(canvas,'LIVE TELEMETRY',x+16,112,cyan,.62,2)
                text(canvas,f'{fps:5.1f} FPS',x+16,148,white,.85,2)
                text(canvas,f'Inference: {timings[-1]:.1f} ms',x+16,177,white,.57)
                text(canvas,f'Inference p95: {np.percentile(timings,95):.1f} ms',x+16,202,muted,.52)
                text(canvas,f'Hands detected: {len(detections)}',x+16,236,white,.58)
                if not detections: text(canvas,'Show your hand to the camera',x+16,285,muted,.47)
                for i,(side,label,score,n) in enumerate(detections):
                    y=268+i*132
                    cv2.rectangle(canvas,(x+12,y),(1083,y+120),(49,61,76),-1)
                    text(canvas,f'Hand {i+1}  |  {side}',x+24,y+24,muted,.48)
                    text(canvas,label.replace('_',' '),x+24,y+52,green if i==0 else cyan,.69,2)
                    text(canvas,f'Score {score*100:.1f}%   |   {n} landmarks',x+24,y+77,white,.46)
                    cv2.rectangle(canvas,(x+24,y+90),(1070,y+98),(68,79,93),-1)
                    cv2.rectangle(canvas,(x+24,y+90),(x+24+int((1070-x-24)*min(1,max(0,score))),y+98),green,-1)
                text(canvas,'Timing excludes camera exposure / display.',x+12,600,muted,.41)
                text(canvas,'Not physical onset-to-action latency.',x+12,619,muted,.41)
                text(canvas,'Q / ESC: Quit    L: Toggle landmarks    Mirrored preview',24,659,muted,.51)
                cv2.imshow(name,canvas)
                key=cv2.waitKey(1)&255
                if key in (ord('q'),27): break
                if key==ord('l'): landmarks_visible=not landmarks_visible
                if cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)==0: break
    finally:
        cap.release(); cv2.destroyAllWindows()
if __name__=='__main__': main()
