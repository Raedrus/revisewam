"""Minimal import tree. CAL and FIT services select allowable frozen weights outside the worker."""
from contextlib import contextmanager
import json
from multiprocessing import Pipe
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from training.revision_v21.gate_adapter import payload
from .contracts import check,digest,serial,ROOT


def sources():
    paths={
        'training/revision_v22':'handoff identified instrument_worker carry_adapter',
        'training/revision_v21_repair':'optics_worker contour',
        'training/revision_v21':'geometry stereo foreground handoff',
        'training/revision_v2':'contracts sensors actors features',
        'sim':'workspace_mount wrist_mount'}
    return [ROOT/pkg/(name+'.py') for pkg,names in paths.items() for name in names.split()]


@contextmanager
def isolated(*,motor=None,calibration=None):
    with TemporaryDirectory(prefix='sensor22-') as tmp:
        root=Path(tmp)
        for file in sources():
            dst=root/file.relative_to(ROOT)
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(file,dst)
            (dst.parent/'__init__.py').touch()
        (root/'training/__init__.py').touch()
        cal=None if calibration is None else {
            k:dict(eligible=v['eligible'],radius=v['radius']) for k,v in calibration.items()}
        raw=serial(dict(motor=motor,radii=cal))
        (root/'frozen.json').write_bytes(raw)
        left,right=Pipe()
        script="import sys;sys.path.insert(0,'.');from training.revision_v22.instrument_worker import main;main(int(sys.argv[1]))"
        p=subprocess.Popen([sys.executable,'-I','-B','-u','-c',script,str(right.fileno())],
          pass_fds=(right.fileno(),),cwd=root,env={k:os.environ[k] for k in
            ('PATH','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS') if k in os.environ})
        right.close()
        try:
            check(left.poll(60) and left.recv_bytes()==digest(raw).encode(),'Unverified sensor worker')
            def invoke(kind,wrist,workspace,history):
                check(kind in ('lift','arrival'),'Unknown role')
                wire=payload(wrist,workspace,history)
                left.send_bytes((b'L' if kind=='lift' else b'A')+wire)
                check(left.poll(60),'Instrument timeout')
                return json.loads(left.recv_bytes(65536))
            yield invoke
            left.send_bytes(b'')
            check(p.wait(timeout=30)==0,'Instrument failure')
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            left.close()


if __name__=='__main__':
    from .practice import enrollment,sample
    from .handoff import candidate
    packet=sample(enrollment()[0][0],'arrival')
    with isolated() as query:
        print(query('arrival',*packet)['measurement']==candidate(*packet))
