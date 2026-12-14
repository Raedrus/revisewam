"""Append-only consumption. A started directory is a charge even without a seal."""
from contextlib import contextmanager
from datetime import datetime
import fcntl
import os
import shutil
import subprocess
import time
from training.revision_v2.contracts import ROOT, check, digest, load, publish, verify
from .contracts import OUT, REPORT, once


def capacity(cfg):
    check(time.time()+cfg["lease_margin_s"] < datetime.fromisoformat(cfg["deadline"]).timestamp(), "Time reserve")
    check(shutil.disk_usage(OUT).free > cfg["reserve_bytes"], "Storage reserve")
    free = int(subprocess.check_output(["nvidia-smi","--id=0","--query-gpu=memory.free",
                "--format=csv,noheader,nounits"],text=True).strip())
    check(free >= cfg["reserve_vram_mib"], "VRAM reserve")


@contextmanager
def lease(cfg):
    capacity(cfg)
    for i in range(min(2,cfg["workers"])):
        f = (OUT/f"sim-{i}.lock").open("a")
        try:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            break
        except BlockingIOError:
            f.close()
    else:
        raise RuntimeError("Simulator capacity exhausted")
    try:
        yield
    finally:
        f.close()


def bind(name, files, extra):
    hashes = {str(p.relative_to(ROOT)):digest(p) for p in files}
    manifest = REPORT/(name+"-authority.json")
    once(manifest,dict(sources=hashes,context=extra))
    for relative, key in hashes.items():
        path = OUT/"sources"/key
        if not path.exists():
            once(path,(ROOT/relative).read_bytes())
        check(digest(path) == key, "Corrupt source archive")
    return digest(manifest)


def verify_authority(name, key):
    path = REPORT/(name+"-authority.json")
    check(digest(path) == key, "Authority changed")
    info = load(path)
    verify(ROOT,info["sources"])
    return info["context"]


def claim(folder,row,authority):
    folder.mkdir(parents=True,exist_ok=False)
    publish(folder/"started.json",dict(slot=row["slot"],role=row["role"],authority=authority,
                                       started_ns=time.time_ns()))


def consumed(folder,row,authority):
    if not folder.exists():
        return False
    check((folder/"seal.json").is_file(), "Charged incomplete slot "+row["slot"])
    seal = load(folder/"seal.json")
    check("started.json" in seal and seal["started.json"] == digest(folder/"started.json"), "Unsealed start")
    start = load(folder/"started.json")
    check((start["slot"],start["role"],start["authority"]) == (row["slot"],row["role"],authority),
          "Wrong lease identity")
    verify(folder,seal)
    return True
