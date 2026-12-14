"""Synchronized motor screen. The simulator and the policy have separate processes."""
import os
import sys
import time
import traceback
from tempfile import TemporaryDirectory
from pathlib import Path
import cv2
import numpy as np
from training.revision_v2.contracts import ROOT, PickupV2, check, digest, publish, load, verify
from training.revision_v2.collect import Trace, png, npz
from training.revision_v2.matching import compatible
from training.revision_v2.replay import camera, unpack
from training.revision_v2.isolation import isolated_broker, assemble
from training.revision_v2.executor import run_policy
from .contracts import PARENT, OUT, Observation21
from .journal import lease, claim, consumed, capacity, verify_authority
from .roles import ROLES, config, schedule


class SensorTrace(Trace):
    def boundary(self,name):
        super().boundary(name)
        if name == "start":
            png(self.folder/"start-comparison.png",self.comparison)
            Observation21(*self.views,self.initial,self.rest,0,0)

    def finish(self,status):
        if self.info.get("arrived") is True:
            self.info["place_entry"] = self.info["boundaries"]["arrival"]
        super().finish(status)


class ResetPair:
    def __init__(self,env,folder,key,cfg):
        self.env, self.folder, self.reference, self.cfg = env,folder,OUT/"matched"/key,cfg
        self.fresh = True

    def __getattr__(self,k):
        return getattr(self.env,k)

    def capture(self):
        rgb,q = self.env.capture()
        if not self.fresh:
            return rgb,q
        self.fresh = False
        d = self.reference
        keys = ("workspace","wrist")
        if not d.exists():
            d.mkdir(parents=True,exist_ok=False)
            for k in keys:
                png(d/(k+".png"),rgb[k])
            npz(d/"joints.npz",q=q)
            publish(d/"seal.json",{p.name:digest(p) for p in d.iterdir()})
        verify(d,load(d/"seal.json"))
        common = [camera(d/(k+".png")) for k in keys]
        match = compatible([rgb[k] for k in keys],common,q,unpack(d/"joints.npz")["q"],self.cfg)
        chosen = dict(rgb)
        for k,view in zip(keys,common):
            png(self.folder/("fresh-"+k+".png"),rgb[k])
            if match["eligible"]:
                chosen[k] = view
        publish(self.folder/"match.json",dict(reference=digest(d/"seal.json"),**match))
        return chosen,q


def trial(env,row,key,runner,cfg):
    folder = OUT/"slots"/row["slot"]
    capacity(cfg)
    claim(folder,row,key)
    tic = time.monotonic()
    initial = env.reset(row["jitter"])
    sensor = env if row["role"] == ROLES[0] else ResetPair(env,folder,row["match"],cfg["matching"])
    tr = SensorTrace(sensor,folder,initial,"actor",native=row["native"])
    status = runner(tr,PickupV2(*row["goal"]),row["arm"])
    tr.finish(status)
    if status == "withdrawn":
        publish(OUT/"audit_only"/(row["slot"]+".json"),env.audit_only()|dict(seal=digest(folder/"seal.json")))
    print("CLOSED",row["slot"],status,len(tr.targets),round(time.monotonic()-tic,2),flush=True)


def worker(role,layout,authority):
    cfg = config()
    context = verify_authority(role,authority)
    rows = [r for r in schedule(role) if r["layout"] == layout]
    check(context["role"] == role and rows, "Scope error")
    todo = [r for r in rows if not consumed(OUT/"slots"/r["slot"],r,authority)]
    if not todo:
        return
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    with lease(cfg), TemporaryDirectory(prefix="rw21-") as tmp:
        if role == ROLES[0]:
            d = Path(tmp)
            broker = isolated_broker(d)(assemble(d,PARENT))
            def runner(tr,goal,arm):
                check(arm == "P0", "Only the frozen parent generates training states")
                return run_policy(tr,goal,broker)
        else:
            from .executor import isolated, execute
            broker = isolated(Path(tmp),context["bundle"])
            def runner(tr,goal,arm):
                return execute(tr,goal,broker,arm)
        try:
            from isaaclab.app import AppLauncher
            launcher = AppLauncher(headless=True,enable_cameras=True,
                kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
            from sim.revisewam_v21.scene import make
            env = make(layout)
            for row in todo:
                trial(env,row,authority,runner,cfg)
        finally:
            broker.close()


if __name__ == "__main__":
    try:
        worker(*sys.argv[1:])
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
