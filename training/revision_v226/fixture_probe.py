"""Post-lock dissection of the inherited release scorer, with no endpoints read.

The observed hold forecast never changes. Replay the two frozen fixture streams
in both substitution orders. Hybrid features diagnose dependence, and carry
no inference, physical or training credit.
"""

from itertools import permutations
import numpy as np
import torch
from training.revision_v22.contracts import digest, load, check
from training.revision_v225.sensors import fixture
from .control_replay import observations
from .reset import Predictor, load_frozen
from .journal import check_complete
from .stability import cross, value


def response(models, local, context):
    vals = []
    for net, head in models:
        features = head.fixture(local[None], context[None])
        ext = tuple(x.expand(len(net.centres), *x.shape[1:]) for x in features)
        logits, _ = head.query(net.centres, ext)
        vals.append(logits.sigmoid().tolist())
    return vals


def _stats(rows):
    report = dict(directed=len(rows))
    for key in ("pickup_changed", "response_changed", "both_changed"):
        alias = dict(pickup_changed="local_rgb", response_changed="dino", both_changed="both")[key]
        # First substitution at the observed source with the same pickup throughout.
        report[alias + "_only_changes" if alias != "both" else "both_changes"] = sum(
            x[alias] for x in rows
        )
    for k in ("local_rms", "context_rms", "pickup_max_abs", "response_max_abs", "max_score_delta"):
        name = dict(pickup_max_abs="local_contribution", response_max_abs="dino_contribution").get(
            k, k
        )
        v = [x[k] for x in rows]
        report[name] = dict(minimum=min(v), median=float(np.median(v)), maximum=max(v))
    return report


@torch.inference_mode()
def audit(root):
    torch.set_num_threads(1)
    res = load(root / "reset.json")
    s = load(root / "stability.json")
    check(s["reset"] == digest(root / "reset.json"), "Unsealed source")
    heads = load(root / "journals/reset.json")
    models = load_frozen()
    engine = Predictor()
    views = []
    hold = []
    diagonal = []
    for i, (o, r, h) in enumerate(zip(observations(), res["records"], heads, strict=True)):
        d = check_complete(root / "journals/reset" / f"{i:02d}.jsonl", res["identity"], h["head"])[
            0
        ]["data"]
        check(d["observation"] == o.key() == r["observation"], "Inexact source")
        a = [m["forecast"]["members"] for m in d["estimates"][:7]]
        local, context = fixture(engine.net, o.workspace)
        q = response(models, local, context)
        check(
            q == [x["conditional_ow"] for x in a[0]] and value(a, q).tolist() == r["values"],
            "Frozen conditional payoff replay changed",
        )
        views.append((local, context))
        hold.append(a)
        diagonal.append(q)
    check(len(views) == 32, "Missing factor")
    ids = {i: (g["draw"], g["layout"]) for g in s["setups"] for i in g["indices"]}
    pairs = {"same_setup": [], "opposite_layout": []}
    hybrids = {}
    for i, j in permutations(range(32), 2):
        if ids[i][0] != ids[j][0]:
            continue
        hybrids[i, j] = response(models, views[i][0], views[j][1])
    for (i, j), context_only in hybrids.items():
        a = hold[i]
        aa, ab, ba, bb = [
            value(a, q) for q in (diagonal[i], context_only, hybrids[j, i], diagonal[j])
        ]
        z = cross(aa, ab, ba, bb)
        z.update(
            local_rgb=int(aa.argmax() != ba.argmax()),
            dino=int(aa.argmax() != ab.argmax()),
            both=int(aa.argmax() != bb.argmax()),
            source=i,
            other=j,
            local_rms=float((views[i][0] - views[j][0]).square().mean().sqrt()),
            context_rms=float((views[i][1] - views[j][1]).square().mean().sqrt()),
        )
        pairs["same_setup" if ids[i] == ids[j] else "opposite_layout"].append(z)
    stats = {group: _stats(rows) for group, rows in pairs.items()}
    for group, x in stats.items():
        check(
            x["both_changes"] == s[group]["response_changed"]
            and x["directed"] == s[group]["directed_crossings"],
            "Factor replacement changed the endpoint",
        )
    # Units of the two input branches differ. Only within-branch RMS is comparable.
    return dict(
        scope="Post-lock release sensitivity, fixed pickup and no outcome information. Hybrid features may be off support.",
        parents=4,
        nominal_payoff_parity=len(diagonal),
        calibration=False,
        local_units="0..1 rectified RGB",
        context_units="frozen normalized DINOv2 patch tokens",
        reset=s["reset"],
        analysis=digest(root / "stability.json"),
        physical_starts=0,
        **stats,
    )
