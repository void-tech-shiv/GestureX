import numpy as np
import pytest
from gesturex.capture import valid_frame,read_frame,open_camera

def test_black_frame_rejected():
    assert not valid_frame(None)
    assert not valid_frame(np.zeros((4,4,3),dtype=np.uint8))
    assert valid_frame(np.full((4,4,3),100,dtype=np.uint8))

class FakeCamera:
    def __init__(self,frames): self.frames=iter(frames)
    def read(self): return next(self.frames)

def test_capture_retry(monkeypatch):
    monkeypatch.setattr('gesturex.capture.time.sleep',lambda _:None)
    frame=np.full((4,4,3),100,dtype=np.uint8)
    assert read_frame(FakeCamera([(False,None),(True,frame)]),2) is frame
    with pytest.raises(RuntimeError,match='No usable'): read_frame(FakeCamera([(False,None)]),1)

def test_retry_cancel():
    assert read_frame(FakeCamera([(False,None)]),1,on_retry=lambda:True) is None
