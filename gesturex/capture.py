"""Camera compatibility helpers, not the W7 optimized pipeline."""
import time

def open_camera(cv2,index,backend='auto',fps=0):
    api={'auto':cv2.CAP_ANY,'dshow':cv2.CAP_DSHOW,'msmf':cv2.CAP_MSMF}[backend]
    cap=cv2.VideoCapture(index,api)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'Cannot open camera {index} with {backend}; try a different index/backend and close other camera apps.')
    if fps>0 and not cap.set(cv2.CAP_PROP_FPS,fps):
        print('Camera rejected requested FPS; using negotiated mode.',flush=True)
    return cap

def valid_frame(frame):
    return frame is not None and frame.size>0 and frame.ndim==3 and frame.shape[2]==3 and float(frame.mean())>2

def read_frame(cap,attempts=20,on_retry=None):
    for i in range(attempts):
        ok,frame=cap.read()
        if ok and valid_frame(frame): return frame
        if i==0: print('Camera returned an empty/near-black frame; retrying...',flush=True)
        if on_retry is not None and on_retry(): return None
        if i+1<attempts: time.sleep(.05)
    raise RuntimeError('No usable camera frame after retries. Check lens shutter and lighting; try --backend msmf or --backend dshow with another --camera index. A virtual camera may return a placeholder instead of live video.')
