"""Lossless acquisition stream, indexed by exposure rather than playback time."""
from pathlib import Path
import hashlib
import subprocess
import numpy as np
from .contracts import check,digest,load,publish

FRAME=(1920,1280,3)
N=int(np.prod(FRAME))


class RawStream:
    def __init__(self,folder):
        self.folder=folder
        path=folder/"sensors.mkv"
        self.proc=subprocess.Popen(["/usr/bin/ffmpeg","-nostdin","-nostats","-loglevel","error","-n",
            "-f","rawvideo","-pixel_format","rgb24","-video_size","1280x1920","-framerate","10",
            "-i","pipe:0","-an","-c:v","libx264rgb","-threads","2","-preset","ultrafast","-qp","0",
            "-g","60","-pix_fmt","rgb24",str(path)],stdin=subprocess.PIPE)
        self.index=[]

    def add(self,tick,workspace,wrist):
        check(not self.index or tick>self.index[-1][0],"Camera order")
        checksum=hashlib.sha256()
        for view in (workspace,wrist):
            check(view.dtype==np.uint8 and view.shape==(960,1280,3),"Native RGB")
            buf=memoryview(np.ascontiguousarray(view)).cast("B")
            checksum.update(buf)
            check(self.proc.stdin.write(buf)==len(buf),"Incomplete RGB")
        self.index.append((tick,checksum.hexdigest()))

    def finish(self):
        self.proc.stdin.close()
        check(self.index and self.proc.wait(timeout=60)==0,"RGB encoder failed")
        publish(self.folder/"exposures.json",dict(format="workspace-over-wrist, RGB24",
              codec="x264rgb qp=0",index=self.index))


def read_native(folder,ticks):
    """Read and verify every original camera byte and the recorded exposure sequence."""
    index=load(folder/"exposures.json")["index"]
    check([i[0] for i in index]==list(ticks),"Frame index")
    with subprocess.Popen(["/usr/bin/ffmpeg","-nostdin","-nostats","-loglevel","error","-threads","2",
        "-i",str(folder/"sensors.mkv"),"-f","rawvideo","-pix_fmt","rgb24","-threads","1","pipe:1"],
        stdout=subprocess.PIPE) as p:
        try:
            for t,key in index:
                data=p.stdout.read(N)
                check(len(data)==N and digest(data)==key,"RGB checksum")
                pair=np.frombuffer(data,np.uint8).reshape(FRAME)
                yield t,pair[:960],pair[960:]
            check(not p.stdout.read(1) and p.wait(timeout=45)==0,"Trailing frame or decoder failure")
        finally:
            if p.poll() is None:
                p.kill()
