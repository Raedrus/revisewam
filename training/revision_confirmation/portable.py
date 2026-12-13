"""Create a local-only, explicitly selected inference capsule and test the extracted copy."""
from pathlib import Path
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
import numpy as np
from training.revision_encoders import features as enc
from training.revision_adaptation.guard import camera
from .policy import Policy
from .protocol import ROOT, DEMO, BUNDLE, REPORT, RUN, read, digest, verify, hashes, require, publish
from .sensors import store

ARCHIVE = RUN/"sensor-policy.zip"
INSTRUCTIONS = """# ReviseWAM sensor policy

Use this local research copy in the lab CUDA environment. Keep the directory structure intact. From the extracted directory run

```bash
~/miniconda3/envs/lab/bin/python -I -B predict.py sample --mode candidate --seed 0
~/miniconda3/envs/lab/bin/python -I -B predict.py sample --mode v3 --seed 0
```

Replace sample with an incoming packet directory. Files are start-workspace.png and start-wrist.png at the calibrated resolution, and encoders.npz containing q_start with shape (9,) and dtype float32. Sample is the unscored engineering run. Only the calibrated right station is supported. Modes are explicit. Consult the signed study decision for the recommended default. This copy has no authority to select a winner. It outputs a command in mm and the score record. No motor or scoring process is launched.

The local bundle includes the original Python imports, three frozen v3 exports, the sensor memory, and a pinned local DINOv2 repository subset and checkpoint. The two legacy Python modules under full-pool-collection-v2 are import dependencies. No historical datasets, outcome records or test draws are included. The archive excludes the Python environment, drivers and Isaac Sim. DINOv2 license files are alongside the included source. Check the outer archive digest against the separate portable.json before use.
"""
ENTRY = '''"""Select a mode explicitly. Output a prediction only."""
import argparse, hashlib, json, os, sys
from pathlib import Path
base = Path(__file__).resolve().parent
for name,sha in json.loads((base/"files.json").read_text()).items():
    if hashlib.sha256((base/name).read_bytes()).hexdigest()!=sha:
        raise RuntimeError("Changed file "+name)
os.environ.update(HOME=str(base), OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                  CUBLAS_WORKSPACE_CONFIG=":4096:8", XFORMERS_DISABLED="1")
sys.path.insert(0,str(base))
import numpy as np
from training.revision_confirmation.policy import Policy
from training.revision_adaptation.guard import camera
parser = argparse.ArgumentParser()
parser.add_argument("packet",type=Path)
parser.add_argument("--seed",type=int,choices=range(3),default=0)
parser.add_argument("--mode",choices=("candidate","v3"),required=True)
args = parser.parse_args()
views = [camera(args.packet/f"start-{name}.png") for name in ("workspace","wrist")]
with np.load(args.packet/"encoders.npz",allow_pickle=False) as enc:
    q = enc["q_start"]
record = Policy(args.seed).predict(*views,q,rollback=args.mode=="v3")
print(json.dumps(record,indent=2,allow_nan=False))
'''


def sources():
    paths = {}
    for module in tuple(sys.modules.values()):
        name = getattr(module,"__file__",None)
        if not name or not name.endswith(".py"):
            continue
        path = Path(name).absolute()
        if path.is_file() and path.is_relative_to(ROOT) and path.name!="portable.py":
            paths[str(path.relative_to(ROOT))] = path
            for parent in path.parents:
                if parent == ROOT:
                    break
                init = parent/"__init__.py"
                if init.is_file():
                    paths[str(init.relative_to(ROOT))] = init
    require(all(n.split("/")[0] in ("sim","training") or n in
                ("outputs/full-pool-collection-v2/plan.py","outputs/full-pool-collection-v2/review.py")
                for n in paths), "Unapproved legacy dependency")
    verify(BUNDLE, read(BUNDLE/"runtime.json"))
    for p in [BUNDLE/"runtime.json", *[BUNDLE/k for k in read(BUNDLE/"runtime.json")]]:
        paths[str(p.relative_to(ROOT))] = p
    for name in ("start-workspace.png","start-wrist.png","encoders.npz"):
        paths["sample/"+name] = DEMO/"start"/name
    require(digest(enc.CKPT)==enc.SHA, "Wrong checkpoint")
    repo = read(BUNDLE/"encoder.json")["repo"]
    verify(enc.REPO,repo)
    for p in [enc.CKPT,*[enc.REPO/k for k in repo],*enc.REPO.glob("LICENSE*")]:
        paths[str(p.relative_to(Path.home()))] = p
    return paths


def make():
    import hashlib
    files = {n:p.read_bytes() for n,p in sources().items()}
    files.update({"README.md":INSTRUCTIONS.encode(),"predict.py":ENTRY.encode()})
    files["files.json"] = json.dumps({n:hashlib.sha256(v).hexdigest() for n,v in files.items()},
                                    sort_keys=True,indent=2).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        for name in sorted(files):
            z.writestr(zipfile.ZipInfo(name),files[name],compress_type=zipfile.ZIP_DEFLATED,compresslevel=3)
    return buf.getvalue()


def main():
    data = make()
    if ARCHIVE.exists():
        require(ARCHIVE.read_bytes()==data, "Capsule drift")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            require(z.testzip() is None, "Archive integrity")
            z.extractall(root)
        with np.load(root/"sample/encoders.npz",allow_pickle=False) as encoders:
            joints = encoders["q_start"]
        views = [camera(root/"sample"/f"start-{name}.png") for name in ("workspace","wrist")]
        checks = []
        for s in range(3):
            model = Policy(s)
            for mode in ("candidate","v3"):
                proc = subprocess.run([sys.executable,"-I","-B","predict.py","sample","--mode",mode,"--seed",str(s)],
                    cwd=root,env={**os.environ,"HOME":directory,"PYTHONPATH":""},text=True,stdout=subprocess.PIPE)
                proc.check_returncode()
                got = json.loads(proc.stdout)
                require(got==model.predict(*views,joints,rollback=mode=="v3"), "Extracted prediction drift")
                if s==0 and mode=="candidate":
                    require(got==read(DEMO/"decision.json")["record"], "Original demo mismatch")
                checks.append(dict(seed=s,mode=mode,command=got["command"],route=got["route"]))
                print("Isolated replay",s,mode,flush=True)
    if not ARCHIVE.exists():
        publish(ARCHIVE,data)
    store(REPORT/"portable.json",dict(sha256=digest(ARCHIVE),bytes=len(data),exact=True,checks=checks,
                                     runtime=digest(BUNDLE/"runtime.json"),source="ungraded demo"))
    print("Capsule verified")


if __name__=="__main__":
    main()
