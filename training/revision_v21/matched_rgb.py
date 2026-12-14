"""Frozen RGB-only scorer. No project imports except the pure image descriptor."""
from multiprocessing.connection import Connection
from pathlib import Path
import hashlib
import io
import struct
import sys
import numpy as np
import cv2
if __package__:
    from .inspector_rgb import descriptor,SHAPE,SIZE,features,decode
else:
    # In the isolated copy this is the only available project dependency.
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from inspector_rgb import descriptor,SHAPE,SIZE,features,decode

NAMES=("binary","dense","near","top")
WIRE=struct.Struct("<"+"c4f"*len(NAMES))
MASKS=(slice(None),slice(0,40),slice(40,80))


def unpack(blob):
    with np.load(io.BytesIO(blob),allow_pickle=False) as z:
        shapes={"center":(80,),"scale":(80,),"weights":(3,81,4),"support":(3,)}
        if set(z.files)!=set(shapes):
            raise ValueError("Unknown payload")
        model={k:z[k] for k in z.files}
    for k,v in model.items():
        if v.dtype!=np.float64 or not np.isfinite(v).all() or shapes[k]!=v.shape:
            raise ValueError("Invalid model")
        v.setflags(write=False)
    if np.min(model["scale"])<1 or np.min(model["support"])<=0:
        raise ValueError("Invalid scaling")
    return model


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30,30)))


def decide(p):
    return b"s" if p>=.65 else b"m" if p<=.35 else b"u"


def measures(z,model,fallback):
    if z is None:
        return [(b"u",.5,0.,0.,0.)]*4
    scaled=(z-model["center"])/model["scale"]
    pred=[]
    for j,mask in enumerate(MASKS):
        x=scaled[mask]
        if np.mean(x*x)>model["support"][j]:
            # Outside controlled support only the broad two-view classifier
            # can reject gross errors. Never accept a seat via this fallback.
            p=sigmoid(features(z,fallback["center"])@fallback["weights"][:,0]) if j==0 else .5
            call=(b"m" if p<=.35 else b"u",min(p,.5),0.,0.,0.)
            pred.extend([call]*(2 if j==0 else 1))
            continue
        w=model["weights"][j,:len(x)+1]
        logit,lo,hi,spread=np.r_[1.,x]@w
        low,high,rng=np.clip([lo,hi,spread],-12,12)
        binary=sigmoid(logit)
        if j==0:
            pred.append((decide(binary),binary,0.,0.,1.))
        # A 0.20 mm temperature is fixed before challenge. A severe
        # disagreement can only demote the proposed seat to unknown or miss.
        margin=1.5-max(-low,high,rng)
        p=.25*binary+.75*sigmoid(margin/.20)
        pred.append((decide(p),p,low,high,1.))
    return pred


def assess(wire,model,fallback):
    if type(wire) is not bytes or len(wire)!=SIZE:
        raise ValueError("Four RGB frames only")
    z=descriptor(np.frombuffer(wire,np.uint8).reshape(SHAPE))
    return WIRE.pack(*(x for row in measures(z,model,fallback) for x in row))


def serve(fd):
    channel=Connection(fd)
    cv2.setNumThreads(1)
    blobs=[Path(k+".npz").read_bytes() for k in ("matched","inspector")]
    identity=hashlib.sha256(b"".join(blobs)).hexdigest()
    model,fallback=unpack(blobs[0]),decode(blobs[1])
    measures(model["center"],model,fallback)
    np.percentile(np.ones((5,8)),[1,10,50,90,99],axis=0)
    def deny(event,args):
        if event in ("open","import","os.system","os.listdir","os.scandir","subprocess.Popen") or event.startswith("socket."):
            raise PermissionError(event)
    sys.addaudithook(deny)
    try:
        Path("matched.npz").read_bytes()
    except PermissionError:
        pass
    else:
        raise AssertionError("Worker can read files")
    channel.send_bytes(identity.encode())
    while True:
        wire=channel.recv_bytes(SIZE)
        if not wire:
            break
        channel.send_bytes(assess(wire,model,fallback))
    channel.close()


if __name__=="__main__":
    serve(int(sys.argv[1]))
