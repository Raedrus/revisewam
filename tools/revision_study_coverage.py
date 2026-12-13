"""Post-pilot development diagnostic. No training, selection or physical verdicts.

For each supported pickup, vary only the same-side development nest over every
compatible record. Inspect choice diversity and the response to the image.
"""
from collections import Counter
import json

import torch

from training.revision_study.contracts import COMMANDS, command, image, load_start
from training.revision_study.fit import (ARMS, SEEDS, configure, directory, load_teacher,
                                         make_student, named_hashes, pairs, read)
from training.revision_study.receipts import digest, verify

PILOT = "pilot-20261212-v1"
EXPECTED = "80c6ab9a722a4737f0be612c96c1d95c0671484bc5bfe2b10e8547d02fafac75"


@torch.no_grad()
def diagnose():
    configure("cuda")
    folder = directory(PILOT)
    if digest(folder / "complete.json") != EXPECTED:
        raise ValueError("Unexpected pilot")
    verify(folder, read(folder / "complete.json")["files"])
    data = pairs.inventory()
    report = read(folder / "support.json")
    if data.summary()["digest"] != report["inventory_digest"]:
        raise ValueError("Inventory mismatch")
    pickups = [p for p in data.pickups.values()
               if p.split == "development" and report["pickups"][p.trial_id]["eligible"]]
    nests = {tid:image(n.folder / "prepickup-nest-crop.png") for tid,n in data.nests.items()
             if n.split == "development"}
    results = dict(pilot=EXPECTED, scope="post hoc development crop substitution",
                   commands=list(COMMANDS), executed_crosses=0, seeds={})
    for seed in SEEDS:
        root = folder / f"seed-{seed}"
        teacher = load_teacher(seed, "cuda")
        models = {}
        for arm in ARMS:
            model = make_student(arm).cuda().eval()
            state = torch.load(root / f"models/{arm}.pt", map_location="cuda", weights_only=True)
            model.load_state_dict(state["weights"])
            if named_hashes(model) != read(root / "result.json")["arms"][arm]["final"]:
                raise ValueError("Wrong student")
            models[arm] = model
        predictions = {arm: [] for arm in ARMS}
        for p in pickups:
            ids = [j for j in nests if data.nests[j].stratum == p.stratum]
            start = load_start(p.folder, p.goal, data.nests[ids[0]].folder)
            ws, wr, q, tip, goal = (t.cuda().expand(3, *t.shape) for t in
                (start.ws_pickup, start.wr_start, start.q_start, start.tip_start, start.carry_goal))
            cmd = torch.stack([command(mm) for mm in COMMANDS]).cuda()
            z = teacher.base.encode_start(ws, wr, q, tip)
            base = teacher.base.rollout(z, cmd, goal)
            transport = (base["logit_lift"].sigmoid() * base["logit_arr"].sigmoid()).flatten()
            inputs = (ws, wr, q, z, base["z_lift"], cmd, goal)
            for first in range(0,len(ids),16):
                group = ids[first:first+16]
                n = len(group)
                images = torch.stack([nests[j] for j in group]).cuda().repeat_interleave(3,dim=0)
                features = tuple(t.repeat((n,) + (1,)*(t.ndim-1)) for t in inputs)
                for arm, model in models.items():
                    if arm == "structured":
                        logits = teacher.head(model(*features)["c_arr_hat"], images)
                    else:
                        logits = model(*features, images)["logit"]
                    seat = logits.reshape(n,3).sigmoid()
                    weighted = seat * transport
                    for j, s, w in zip(group, seat.tolist(), weighted.tolist(), strict=True):
                        predictions[arm].append(dict(pickup=p.trial_id, side=p.side, nest=j,
                            seat=s, weighted=w, choices={k: COMMANDS[a.index(max(a))]
                            for k,a in (("seat",s),("weighted",w))}))
        teacher.assert_frozen()
        seed_record = {}
        for arm, rows in predictions.items():
            original = read(root / f"{arm}-development.json")
            panel = {(row["pickup"],row["nest"]):row for row in rows}
            if len(panel) != len(rows):
                raise ValueError("Duplicate development pair")
            for r in original:
                row = panel[r["pickup_id"],r["nest_id"]]
                if abs(row["seat"][COMMANDS.index(r["command_mm"])]-r["seat"]) > 1e-5:
                    raise ValueError("Pilot row differs from recomputed candidate")
            summary = {}
            for mode in ("seat","weighted"):
                summary[mode] = dict(commands=Counter(r["choices"][mode] for r in rows),
                    pickups_with_switch=sum(len({r["choices"][mode] for r in rows
                        if r["pickup"] == p.trial_id}) > 1 for p in pickups))
            seed_record[arm] = dict(n=len(rows), summary=summary, rows=rows)
        results["seeds"][seed] = seed_record
    return results


if __name__ == "__main__":
    print(json.dumps(diagnose(), allow_nan=False))
