"""Preview a camera without importing MediaPipe; verify physical device manually."""
import argparse,sys
from gesturex.capture import open_camera,read_frame

def main():
    import cv2
    p=argparse.ArgumentParser()
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--backend',choices=['auto','dshow','msmf'],default='dshow' if sys.platform=='win32' else 'auto')
    a=p.parse_args()
    cap=open_camera(cv2,a.camera,a.backend)
    name='GestureX camera check - Q to exit'
    try:
        cv2.namedWindow(name)
        print(f'Camera {a.camera}: {cap.getBackendName()}',flush=True)
        while True:
            frame=read_frame(cap,on_retry=lambda:cv2.waitKey(1)&255 in (27,ord('q')))
            if frame is None: break
            cv2.imshow(name,frame)
            if cv2.waitKey(1)&255 in (ord('q'),27): break
            if cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)==0: break
    finally:
        cap.release()
        cv2.destroyAllWindows()
if __name__=='__main__': main()
