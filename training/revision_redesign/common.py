"""Development-only roots and exclusive receipts."""
from pathlib import Path
import json
from training.revision_study.receipts import verify, digest, write, publish
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/"outputs/revision-redesign-20261213-v1"
REPORT=ROOT/"reports/revision-redesign-20261213"
PRIOR=ROOT/"outputs/revision-blueprint-20261213-v1"
REF=ROOT/"outputs/revision-io-step90-20261213-v1"
PLAN=ROOT/"plans/revision-learning-redesign.md"
CONTRACT=ROOT/"plans/revision-redesign-run.md"
COMMANDS=(-12,12,32)


def read(path):
    return json.loads(path.read_bytes())


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def hashes(files,base=ROOT):
    return {str(p.relative_to(base)):digest(p) for p in sorted(set(files))}


def save(path,obj):
    import io, torch
    buf=io.BytesIO()
    torch.save(obj,buf)
    publish(path,buf.getvalue())


def load(path):
    import torch
    return torch.load(path,weights_only=True,map_location="cpu")
