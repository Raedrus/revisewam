"""Membership, review lineage, session folds and sensor-only data for discovery."""
from collections import defaultdict
from pathlib import Path
import csv
import io
import json
import numpy as np
import torch

from training.revision_study import pairs
from training.revision_study.contracts import image, Hand
from training.revision_study.receipts import verify, digest, publish
from training.revision_stage2.protocol import PILOT, PILOT_HASH
from training.world_model.dataset import WRIST_HAND_CROP_FRAC, _finger_features_seq
from training.guide_reversal.observations import seat_label

ROOT=pairs.ROOT
CODE=Path(__file__).resolve().parent
OUT=ROOT/"outputs/revision-discovery-20261212-v1"
REPORT=ROOT/"reports/revision-discovery-20261212"
PLAN=ROOT/"plans/revision-discovery.md"
ZOOM=(.375,.32,.625,.56)
EXTENDED=(.34,.30,.66,.83)


def read(p):
    return json.loads(p.read_bytes())


def require(ok,why):
    if not ok:
        raise ValueError(why)


def checked_save(p,b):
    if p.exists():
        require(p.read_bytes()==b,f"Report changed: {p}")
    else:
        publish(p,b)


def table(name,rows):
    f=io.StringIO()
    writer=csv.DictWriter(f,list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    checked_save(REPORT/name,f.getvalue().encode())


def inventory():
    verify(PILOT,{"complete.json":PILOT_HASH})
    verify(PILOT,read(PILOT/"complete.json")["files"])
    data=pairs.inventory()
    require(data.summary()["digest"]==read(PILOT/"inventory.json")["digest"],"Different pilot inventory")
    return data


def read_hand(folder):
    with np.load(folder/"encoders.npz",allow_pickle=False) as f:
        hist=f["q_arrival_hist"]
    require(hist.shape==(4,9) and hist.dtype==np.float32,"Invalid finger history")
    return Hand(image(folder/"arrival-wrist.png",WRIST_HAND_CROP_FRAC),
                torch.from_numpy(_finger_features_seq(hist)))


def folds(rows,count=4):
    sessions=defaultdict(set)
    groups={}
    require(len({r.trial_id for r in rows})==len(rows),"Repeated trial")
    for r in rows:
        require(r.split=="train","Fold contains nontraining trial")
        sessions[r.source].add(r.session)
        require(groups.setdefault(r.group,r.session)==r.session,"Group split across sessions")
    assignments={}
    for source,names in sessions.items():
        require(len(names)>=count,"Too few sessions for grouping")
        for i,name in enumerate(sorted(names)):
            require(name not in assignments,"Ambiguous session")
            assignments[name]=i%count
    return np.array([assignments[r.session] for r in rows])


def reviewed(rows):
    """Cross-check public labels with blind reviews only for authorized trial IDs."""
    meta,hashes={},{}
    for src in sorted({r.source for r in rows}):
        root=ROOT/"outputs"/src
        scoring=root/"scoring"
        receipt=read(scoring/"review-receipt.json")
        verify(scoring,{"blind-review/labels.txt":receipt["review_sha256"],
                        "blind-review-key.json":receipt["key_sha256"]})
        ids=read(scoring/"blind-review-key.json")
        labels=[s.split()[1] for s in (scoring/"blind-review/labels.txt").read_text().splitlines() if s.strip()]
        require(len(set(ids))==len(ids)==len(labels)==receipt["review_count"],"Review count")
        decisions=dict(zip(ids,labels,strict=True))
        jobs={j["trial_id"]:j for s in read(root/"audit/jobs.json") for j in s["jobs"]}
        for r in rows:
            if r.source!=src:
                continue
            p=r.folder/"labels.json"
            require(read(p)=={"visual_seat":decisions[r.trial_id]},"Review mismatch")
            hashes[str(p.relative_to(ROOT))]=digest(p)
            j=jobs[r.trial_id]
            # These fields identify eligible pairs and repeated options only. Never passed to a model.
            fixture=(r.side,j["lip_x_mm"],j.get("guide_abs_x_mm"),j.get("setting"),
                     j.get("negative_guide_abs_mm"),j.get("positive_guide_abs_mm"))
            meta[r.trial_id]=(r.session,fixture,j["grasp_offset_mm"])
    y=[seat_label(r.folder) for r in rows]
    require(all(v in (0,1) for v in y),"Unknown outcome, account for missingness before fitting")
    return torch.tensor(y,dtype=torch.float32),[meta[r.trial_id] for r in rows],hashes


def grouped_pairs(meta,y):
    buckets=defaultdict(list)
    for i,(session,fixture,_) in enumerate(meta):
        buckets[session,fixture].append(i)
    return [(i,j) for items in buckets.values() for i in items for j in items
            if y[i]==1 and y[j]==0 and meta[i][2]!=meta[j][2]]
