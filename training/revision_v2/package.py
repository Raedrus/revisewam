"""Export only the feed-forward skill package and a sealed pre-contact example."""
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile
from .contracts import ROOT,HERE,OUT,REPORT,check,load,digest,publish,serial
from .isolation import assemble
from .cohorts import receipt

README="""# ReviseWAM 2.0.1 · Three trained motor policies

This artifact contains the exact bc05 policy implementation, weights, calibration,
a measured pre-command packet and its logged output. There is no simulator, task
routine, terminal checker or placement database in the package. The numerical
workspace and wrist camera mounts are fixed robot calibration.

Use the lab's Python environment or reproduce the versions in environment.json.
The frozen DINOv2 ViT-S/14 repository and weights remain external. Place them
under ~/.cache/torch/hub/facebookresearch_dinov2_main and ~/.cache/torch/hub/checkpoints
as recorded in environment.json. Verify before import. A CUDA GPU is required.
Run python -B replay.py in the extracted directory. Bitwise replay is evaluated
on the recording machine. Other library and GPU combinations may round differently.

The recorded goal was assigned by the qualification schedule. This example checks
one learned GRASP decision, without conferring any new task or planning result.
"""

REPLAY='''"""One pre-command actor replay. No simulator required."""
import json
import hashlib
from pathlib import Path
import sys
import os
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
root=Path(__file__).resolve().parent
info=json.loads((root/"manifest.json").read_bytes())
for file,key in info.items():
    if sha(root/file)!=key:
        raise ValueError("Changed release component "+file)
dep=json.loads((root/"environment.json").read_bytes())
hub=Path.home()/".cache/torch/hub"
for file,key in dep["dino_source"].items():
    if sha(hub/file)!=key:
        raise ValueError("DINO source mismatch "+file)
if sha(hub/dep["checkpoint"])!=dep["sha256"]:
    raise ValueError("DINO weights mismatch")
import numpy as np
import torch
import cv2
torch.set_num_threads(1)
cv2.setNumThreads(1)
from training.revision_v2.policy import ClosedLoop,unpack
p=ClosedLoop(root/"bundle")
packet,features=unpack((root/"example.bin").read_bytes())
out=p.step(packet,features)
expected=np.frombuffer((root/"expected.bin").read_bytes(),np.float32)
if not np.array_equal(out,expected):
    raise ValueError("Actor replay differs, max absolute error "+str(abs(out-expected).max()))
print("PASS. All 152 pre-command values reproduced exactly.")
'''


def package():
    import cv2
    import numpy as np
    import torch
    from .registry import scheduled
    from .contracts import ControlV2,PickupV2
    from .features import HUB,DINO_SHA,wrist_points
    from .policy import pack
    from .replay import audit,camera
    from .control_data import grasp_goal
    from .sensors import images
    from .dataset import RECORD
    selected=load(OUT/"actor_selection.json")
    check(load(REPORT/"actor-qualified.json")["actor"]==selected["bundle"],"Different version")
    folder=OUT/"actors"/selected["name"]
    slot=load(REPORT/"actor_qualify-0-6.json")["rows"][0]["slot"]
    row=next(r for r in scheduled() if r["slot"]==slot)
    f=OUT/"slots"/slot
    state,cmd,meta=audit(row,False)
    raw=camera(f/"start-workspace.png"),camera(f/"start-wrist.png")
    rgb=images(*raw)
    goal=grasp_goal(cmd["local"],PickupV2(*cmd["goal"]))
    packet=ControlV2(state["initial"],state["rest"],rgb[1],rgb[0],0,0,0,goal)
    observed=pack(packet,wrist_points(raw[1]))
    recorded=np.fromfile(f/"policy.bin",dtype=RECORD,count=1)[0]
    check(recorded["signature"].tobytes().hex()==digest(observed),"Bad example")
    src=HUB/"facebookresearch_dinov2_main"
    environment=dict(python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda,
        numpy=np.__version__,opencv=cv2.__version__,device=torch.cuda.get_device_name(),
        checkpoint="checkpoints/dinov2_vits14_pretrain.pth",sha256=DINO_SHA,
        dino_source={str(p.relative_to(HUB)):digest(p) for p in sorted(src.rglob("*.py"))})
    with TemporaryDirectory(prefix="sensor-only-") as tmp:
        root=Path(tmp)
        assemble(root,folder)
        for name,content in [("replay.py",REPLAY.encode()),("README.md",README.encode()),("example.bin",observed),
             ("expected.bin",recorded["values"].tobytes()),("environment.json",environment)]:
            publish(root/name,content)
        files={str(p.relative_to(root)):digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
        publish(root/"manifest.json",files)
        env=os.environ|dict(PYTHONPATH=str(root),PYTHONNOUSERSITE="1")
        subprocess.run([sys.executable,"-B","replay.py"],env=env,cwd=root,check=True)
        z=io.BytesIO()
        with zipfile.ZipFile(z,"w",compression=zipfile.ZIP_DEFLATED) as pkg:
            for name in sorted([*files,"manifest.json"]):
                pkg.writestr(zipfile.ZipInfo(name), (root/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        p=REPORT/"sensor-policies.zip"
        if not p.exists():
            publish(p,z.getvalue())
        check(digest(p)==digest(z.getvalue()),"Package mismatch")
    receipt(REPORT/"sensor-policies.json",dict(actor=selected["bundle"],sha256=digest(p),slot=slot,
        frame=digest(observed),expected=digest(recorded["values"].tobytes()),files=len(files)+1))
    print(p,flush=True)


if __name__=="__main__":
    package()
