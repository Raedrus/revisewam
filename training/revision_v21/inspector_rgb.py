"""Pixel-only reviewer. Runnable as an isolated script with two frozen arrays bundles."""
from multiprocessing.connection import Connection
import hashlib
import io
from pathlib import Path
import struct
import sys
import cv2
import numpy as np

SHAPE=(4,960,1280,3)
SIZE=int(np.prod(SHAPE))
REPLY=struct.Struct("<c4fc4f")
ANGLES=np.arange(8)*np.pi/8
BASIS=np.stack((np.cos(ANGLES),np.sin(ANGLES)))
BOXES=((344,674,364,890),(190,520,660,1080))
WIDTH=2*8*5
FIELDS={"center":(WIDTH,),"weights":(1+2*WIDTH+10,4),"use_mm":(1,)}


def descriptor(rgb):
    """Near + overhead contour geometry in native pixel coordinates, never a metric pose."""
    if type(rgb) is not np.ndarray or rgb.shape!=SHAPE or rgb.dtype!=np.uint8:
        raise ValueError("Expected four native RGB views")
    vectors=[]
    for j,(y0,y1,x0,x1) in enumerate(BOXES):
        start,end=rgb[j,y0:y1,x0:x1],rgb[j+2,y0:y1,x0:x1]
        # Unusable frames never become automatic negative labels.
        border=np.ones(start.shape[:2],bool)
        border[22:-22,22:-22]=False
        delta=np.abs(start[border].astype(np.int16)-end[border]).mean(1)
        if (min(start.std(),end.std())<=5 or np.mean(delta<14)<.45 or
                np.mean(np.ptp(end,axis=-1)==0)>=.32):
            return None
        mask=cv2.inRange(cv2.cvtColor(end,cv2.COLOR_RGB2HSV),(8,58,45),(20,255,255))
        n,m,stats,_=cv2.connectedComponentsWithStats(mask,8)
        if n<=1 or stats[1:,4].max()<120:
            vectors.append(np.zeros(40))
            continue
        tab=(m==1+stats[1:,4].argmax()).astype(np.uint8)
        y,x=np.nonzero(tab-cv2.erode(tab,np.ones((3,3),np.uint8)))
        uv=np.column_stack([x,y])@BASIS
        vectors.append(np.percentile(uv,[1,10,50,90,99],axis=0).reshape(-1))
    return np.concatenate(vectors)


def features(vec,center):
    # Preserve single-pixel motions alongside broad escapes. Interactions are
    # referenced to the seat silhouette learned exclusively from fit positives.
    d=np.arcsinh((vec-center)/3)
    a=np.abs(d)
    return np.r_[1.,d*.12,a*.18,a.reshape(2,5,8).mean(-1).ravel()]


def decode(blob):
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        if set(z.files)!=set(FIELDS):
            raise ValueError("Unexpected payload")
        model={k:z[k] for k in FIELDS}
    for k,v in model.items():
        if v.shape!=FIELDS[k] or v.dtype!=np.float64 or not np.isfinite(v).all():
            raise ValueError("Invalid weights")
        v.setflags(write=False)
    if model["use_mm"][0] not in (0,1):
        raise ValueError("Bad head")
    return model


def evaluate(vec,model):
    if vec is None:
        return (b"u",.5,0.,0.,0.)
    out=features(vec,model["center"])@model["weights"]
    p=1/(1+np.exp(-np.clip(out[0],-30,30)))
    lo,hi,spread=np.clip(out[1:],-12,12)
    # Margins are reported only to the sequestered experiment logger.
    # An inconsistent flush prediction triggers abstention.
    seat=p>=.65
    if model["use_mm"][0] and max(-lo,hi,spread)>1.5:
        seat=False
    return (b"s" if seat else b"m" if p<=.35 else b"u",p,lo,hi,spread)


def reply(wire,models):
    if type(wire) is not bytes or len(wire)!=SIZE:
        raise ValueError("RGB bytes only")
    z=descriptor(np.frombuffer(wire,np.uint8).reshape(SHAPE))
    return REPLY.pack(*(x for m in models for x in evaluate(z,m)))


def serve(fd):
    channel=Connection(fd)
    cv2.setNumThreads(1)
    buf=[Path(name+".npz").read_bytes() for name in ("visual","inspector")]
    identity=hashlib.sha256(b"".join(buf)).hexdigest()
    models=[decode(b) for b in buf]
    if [m["use_mm"][0] for m in models]!=[0,1]:
        raise ValueError("Reversed reviewer identities")
    # Load lazy numerical dependencies before dropping file and import access.
    evaluate(np.zeros(WIDTH),models[0])
    np.percentile(np.ones((5,8)),[1,10,50,90,99],axis=0)
    def deny(event,args):
        if event in ("open","import","os.system","os.listdir","os.scandir","subprocess.Popen") or event.startswith("socket."):
            raise PermissionError(event)
    sys.addaudithook(deny)
    try:
        Path("inspector.npz").read_bytes()
    except PermissionError:
        pass
    else:
        raise AssertionError("Unrestricted worker")
    channel.send_bytes(identity.encode())
    while True:
        blob=channel.recv_bytes(SIZE)
        if not blob:
            break
        channel.send_bytes(reply(blob,models))
    channel.close()


if __name__=="__main__":
    serve(int(sys.argv[1]))
