"""One isolated RGB reviewer. The caller cannot send trial identity, action or grade."""
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from multiprocessing.connection import Connection
from multiprocessing import Pipe
from pathlib import Path
import struct
import os
import sys
import hashlib
import subprocess
import numpy as np
import cv2
from .face import assess
from .inspector_rgb import SHAPE,SIZE,decode

REPLY=struct.Struct("<cc?10d")


def evaluator(fd):
    pipe=Connection(fd)
    cv2.setNumThreads(1)
    frames=Path("visual.npz").read_bytes()
    weights=decode(frames)
    with np.load("optical.npz",allow_pickle=False) as f:
        if set(f.files)!={"projection","reference"}:
            raise ValueError("Unexpected payload")
        P,ref=f["projection"],f["reference"]
    if P.shape!=(2,3,4) or ref.shape!=(3,) or not all(np.isfinite(v).all() for v in (P,ref)):
        raise ValueError("Projection parameters")
    P.setflags(write=False)
    ref.setflags(write=False)
    from .face import project,solve
    a=project(np.array([0.,0.,20.,0.,0.,0.,2.,5.]),P)[0]
    solve(list(a),P)
    np.percentile(np.ones((10,8)),[1,10,50,90,99],axis=0)
    identity=hashlib.sha256(frames+Path("optical.npz").read_bytes()).hexdigest()
    def deny(event,args):
        if event in ("open","os.listdir","os.scandir","os.system","subprocess.Popen","import") or event.startswith("socket."):
            raise PermissionError(event)
    sys.addaudithook(deny)
    try:
        Path("privacy-test").open()
    except PermissionError:
        pass
    else:
        raise AssertionError("Open permitted")
    pipe.send_bytes(identity.encode())
    while True:
        blob=pipe.recv_bytes(SIZE)
        if not blob:
            break
        if len(blob)!=SIZE:
            raise ValueError("Expected four RGB frames")
        a,b,p=assess(np.frombuffer(blob,np.uint8).reshape(SHAPE),weights,P,ref)
        pipe.send_bytes(REPLY.pack(a.encode(),b.encode(),p is not None,*(p if p is not None else [0.]*10)))
    pipe.close()


@contextmanager
def isolated():
    from .contracts import HERE,REPORT
    from .face_fit import WEIGHTS,CALIB
    from .journal import verify_authority
    from training.revision_v2.contracts import digest,check
    verify_authority("face-freeze",digest(REPORT/"face-freeze-authority.json"))
    with TemporaryDirectory(prefix="v21-visual-") as tmp:
        root=Path(tmp)
        package=root/"visual"
        package.mkdir()
        (package/"__init__.py").touch()
        for name in ("face.py","face_isolation.py","inspector_rgb.py"):
            (package/name).write_bytes((HERE/name).read_bytes())
        for f in (WEIGHTS,CALIB):
            (root/f.name).write_bytes(f.read_bytes())
        a,b=Pipe()
        code="import sys;sys.path.insert(0,'.');from visual.face_isolation import evaluator;evaluator(int(sys.argv[1]))"
        p=subprocess.Popen([sys.executable,"-B","-I","-c",code,str(b.fileno())],pass_fds=(b.fileno(),),
              cwd=root,env={"PATH":os.environ["PATH"],"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
        b.close()
        def predict(rgb):
            check(type(rgb) is np.ndarray and rgb.shape==SHAPE and rgb.dtype==np.uint8,"RGB only")
            a.send_bytes(rgb.tobytes())
            check(a.poll(20),"No optical response")
            v=REPLY.unpack(a.recv_bytes(REPLY.size))
            check(set(v[:2])<={b"s",b"m",b"u"} and np.isfinite(v[3:]).all(),"Bad call")
            return dict(broad=v[0].decode(),face=v[1].decode(),optics=list(v[3:]) if v[2] else None)
        try:
            check(a.poll(30) and a.recv_bytes().decode()==digest(WEIGHTS.read_bytes()+CALIB.read_bytes()),"Model identity")
            yield predict
            a.send_bytes(b"")
            check(p.wait(timeout=20)==0,"Unclean exit")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            a.close()
