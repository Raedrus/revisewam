"""Read or issue sealed pre-pickup scores without importing any simulator code."""
from copy import deepcopy

import numpy as np
import torch

from training.guide_reversal.model_eval import SeatingHead, original_bundle
from training.known_geometry_vq.fit import load_head
from training.world_model.dataset import (GRASP_SCALE_MM, PICKUP_WS_CROP_FRAC, WRIST_START_CROP_FRAC, _load_rgb)
from training.world_model.models import GripTransitionAdapter

from .common import COMMANDS, GOAL, KNOWN, OUT, QUALIFICATION, ROOT, SEEDS, digest, read, seal, verify, write
from .fit_adapter import reader_bundle
from .fit_downstream import CONTROL, MAIN, load_prior_rvq, verify_prior_models
from .protocol import CODE, pickup_design, verify_v2

DEST = OUT/"prepickup"
METHODS = (MAIN, CONTROL, "rvq-v2", "prev-vq", "original")


def verify_gates():
    verify_v2()
    verify_prior_models()
    for stage, file in (("downstream","dev-downstream"),("adapter","adapter-val")):
        if not read(OUT/"results"/f"{file}.json")["passed"]:
            raise ValueError(f"Failed {stage} gate")
    verify(OUT,read(OUT/"models/downstream-seal.json"))
    verify(ROOT,read(OUT/"models/fit-sources.json"))
    adapter=read(OUT/"models/adapter-seal.json")
    verify(OUT,adapter["outputs"])
    verify(ROOT,adapter["sources"])
    verify(OUT,read(OUT/"precommit.json")["outputs"])
    verify(KNOWN,read(KNOWN/"models/selection.json")["files_sha256"])


def initialize():
    verify_gates()
    grid=read(OUT/"prepickup_eval.json")
    if grid!=pickup_design():
        raise ValueError("Changed precommitted pre-pickup grid")
    source=read(QUALIFICATION)
    for part in ("logs","starts","audit","scoring"):
        (DEST/part).mkdir(parents=True)
    write(DEST/"manifest.json",dict(grid,capture=source["capture"],breakaway=source["breakaway"]))
    write(DEST/"freeze.json",dict(outputs=seal(OUT,["prepickup/manifest.json","prepickup_eval.json",
        "models/downstream-seal.json","models/adapter-seal.json","precommit.json"]),
        sources=seal(ROOT,[str((CODE/f"{part}.py").relative_to(ROOT)) for part in
                            ("pickup","pickup_policy","pickup_review")]+[
                   "training/guide_reversal/prepickup_scene.py"])))
    return read_frozen()


def read_frozen():
    freeze=read(DEST/"freeze.json")
    verify(OUT,freeze["outputs"])
    verify(ROOT,freeze["sources"])
    verify(OUT,read(OUT/"models/downstream-seal.json"))
    verify(OUT,read(OUT/"models/adapter-seal.json")["outputs"])
    return read(DEST/"manifest.json")


def reserve(path):
    write(path,{"issued":True})


def load_models(seed,device):
    original, checksum = original_bundle(seed, device)
    fresh, _, updated = reader_bundle(seed, device)
    v2, v2_head, _ = load_prior_rvq(seed, device)
    prior, pre_head = load_head(seed, "vq", device)
    control = torch.load(OUT / "models" / CONTROL / f"seed-{seed}.pt", map_location="cpu", weights_only=True)
    adapter = torch.load(OUT / "models" / MAIN / f"adapter-seed-{seed}.pt", map_location="cpu", weights_only=True)
    if (control["seed"], control["base_bundle_sha256"], control["arm"]) != (seed, checksum, CONTROL):
        raise ValueError("Expanded frozen-R control differs from original base")
    if any(not torch.equal(w.detach().cpu(), control["reader"][k]) for k, w in v2["reader"].state_dict().items()):
        raise ValueError("Expanded control does not use the v2 reader")
    reader_path = OUT / "models" / MAIN / f"seed-{seed}.pt"
    if (adapter["seed"], adapter["base_bundle_sha256"], adapter["reader_checkpoint_sha256"]) != (
        seed, checksum, digest(reader_path)
    ):
        raise ValueError("Fresh R and G coordinates differ")
    repair = SeatingHead(fresh).eval()
    repair.load_state_dict(updated["head"])
    expanded = deepcopy(v2_head).eval()
    expanded.load_state_dict(control["head"])
    new_g = GripTransitionAdapter(c_dim=4, z_dim=original["config"]["z_dim"]).to(device)
    new_g.load_state_dict(adapter["adapter"])
    new_g.eval().requires_grad_(False)
    return original["base_model"], {
        MAIN: (repair, fresh["reader"], new_g),
        CONTROL: (expanded, v2["reader"], v2["adapter"]),
        "rvq-v2": (v2_head, v2["reader"], v2["adapter"]),
        "prev-vq": (pre_head, prior["reader"], original["adapter"]),
        "original": (SeatingHead(original).eval(), original["reader"], original["adapter"]),
    }


def batch(x,device):
    return torch.as_tensor(x,dtype=torch.float32,device=device).unsqueeze(0)


def image(path,device,crop=None):
    return batch(_load_rgb(path,crop),device)


def winner(scores):
    return max((str(c) for c in COMMANDS),key=scores.__getitem__)


@torch.no_grad()
def decide(device):
    manifest=read_frozen()
    if (DEST/"audit/attempts").exists():
        raise ValueError("Execution started before the choice seal")
    reserve(DEST/"decisions-issued.json")
    models={seed:load_models(seed,device) for seed in SEEDS}
    results={}
    for scene in manifest["scenes"]:
        ident=scene["scene_id"]
        folder=DEST/"starts"/ident
        verify(folder,read(folder/"receipt.json"))
        ws=image(folder/"start-workspace.png",device,PICKUP_WS_CROP_FRAC)
        wrist=image(folder/"start-wrist.png",device,WRIST_START_CROP_FRAC)
        nest=image(folder/"prepickup-nest-crop.png",device)
        with np.load(folder/"encoders.npz",allow_pickle=False) as enc:
            q,t=(batch(enc[key],device) for key in ("q_start","tip_start"))
        goal=batch(GOAL,device)
        by_seed={}
        for seed,(base,methods) in models.items():
            z=base.encode_start(ws,wrist,q,t)
            rows={}
            for offset in COMMANDS:
                cmd=batch([offset/GRASP_SCALE_MM],device)
                prediction=base.rollout(z,cmd,goal)
                lift,arrive=(float(prediction[key].sigmoid()) for key in ("logit_lift","logit_arr"))
                sensor_inputs = (ws, wrist, q, z, prediction["z_lift"], cmd, goal)
                codes = {arm: methods[arm][2].rollout(*sensor_inputs)["c_arr_hat"]
                         for arm in (MAIN, "rvq-v2", "original")}
                coordinates = {MAIN: MAIN, CONTROL: "rvq-v2", "rvq-v2": "rvq-v2",
                               "prev-vq": "original", "original": "original"}
                seat = {arm: float(head(codes[coordinates[arm]], nest).sigmoid())
                        for arm, (head, _, _) in methods.items()}
                rows[str(offset)]=dict(lift=lift,arrival=arrive,seat=seat,
                                       weighted={arm:p*lift*arrive for arm,p in seat.items()})
            choices={mode:{arm:winner({c:row[mode][arm] for c,row in rows.items()}) for arm in METHODS}
                     for mode in ("seat","weighted")}
            by_seed[str(seed)]=dict(branches=rows,choices=choices)
        results[ident]=dict(start_receipt_sha256=digest(folder/"receipt.json"),seeds=by_seed)
    write(DEST/"decisions.json",results)
    names=["decisions.json","decisions-issued.json","freeze.json",
           *[f"starts/{ident}/receipt.json" for ident in results]]
    write(DEST/"decisions.sha256.json",seal(DEST,names))


def checked_receipts():
    manifest=read_frozen()
    verify(DEST,read(DEST/"decisions.sha256.json"))
    for scene in manifest["scenes"]:
        for tid in scene["branches"].values():
            verify(DEST,read(DEST/"audit/attempts"/tid/"receipt.json")["files_sha256"])
    return manifest
