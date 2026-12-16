"""Read-only replay of the 2.2.5B initial comparisons. No learner or grade input.

Starts from the sealed conditional forecasts, router preferences and dictionary
responses. Rebuilds the station-dependent values from the native start images.
No counterfactual decision receives an execution outcome.
"""

from itertools import product
from pathlib import Path

import numpy as np
import torch

from training.revision_v2.contracts import digest, load
from training.revision_v2.replay import camera
from training.revision_v21.views import Views21
from training.revision_v22.contracts import PANEL
from training.revision_v225b import kernel

from .bounds import certificate, weight_control

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / "reports/revision-v225-20261215"
REPORT = PRIOR / "matched"
STORE = ROOT / "outputs/revision-v225-20261215"
BANK = STORE / "matched/memory.pt"
GOALS = [[p.x, p.z] for p in PANEL]
# Anchors from the archived 2.2.5B development package. No independent report needed.
PINNED = {
    REPORT / "evidence.json": "90095c61b17815103ec1e215216fa05e161ba45df62786dceed6747d049a7e52",
    REPORT / "jobs.json": "34740226c0b3c305497468f5aea53049fd892d5cf11c91104aa07de5d8d196d2",
    REPORT / "design.json": "2fb5f79b03cec1ed2c63f25cac0b9c4605ab67573254de3c983248f71200e7d7",
    REPORT / "bundle.json": "fa716e2b47739f4a7a81f539f75282162f9d1698c34b891a9d2c4fd3e84746d0",
}


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _inputs():
    manifest = {}

    def verify(path, expected):
        _require(digest(path) == expected, f"Changed historical input {path.name}")
        manifest[str(path.relative_to(ROOT))] = expected

    for path, expected in PINNED.items():
        verify(path, expected)
    verify(BANK, load(REPORT / "bundle.json")["memory"])
    sources = load(REPORT / "design.json")["sources"]
    for path in [PRIOR / name for name in ("practice.json", "index-A_fit.json",
                                           "index-B_old_fit.json")] + [
        ROOT / "training" / name for name in ("revision_v2/contracts.py", "revision_v2/replay.py",
        "revision_v2/sensors.py", "revision_v21/views.py", "revision_v225b/kernel.py",
        "revision_v225/inference.py", "revision_v225/models.py")
    ]:
        verify(path, sources[str(path.relative_to(ROOT))])
    rows = load(REPORT / "evidence.json")["records"]
    jobs = load(REPORT / "jobs.json")["rows"]
    expected = set(product(range(4), ("IO", "OI"), kernel.METHODS))
    _require(len(rows) == len({r["slot"] for r in rows}) == 32 and
             {(r["draw"], r["layout"], r["arm"]) for r in rows} == expected, "Panel coverage")
    for r, job in zip(rows, jobs, strict=True):
        _require(all(r[k] == job[k] for k in ("draw", "layout", "arm", "slot"))
                 and r["first"]["model"] == PINNED[REPORT / "bundle.json"], "Reassigned capture")
        folder = STORE / "v225-continuous" / r["slot"]
        verify(folder / "seal.json", r["seal"])
        verify(folder / "start-workspace.png", load(folder / "seal.json")["start-workspace.png"])
    return rows, manifest


def _bank_audit(bank):
    # Assignment labels are used for this descriptive audit only, never by the scorer.
    historical = {r["slot"]: r for r in load(PRIOR / "practice.json")["rows"]}

    def labels(role):
        index = load(PRIOR / f"index-{role}.json")["rows"]
        return torch.tensor([GOALS.index(historical[r["slot"]]["goal"]) for r in index])

    a, b = labels("A_fit"), labels("B_old_fit")
    _require(torch.equal(a, bank["A"]["actions"]) and a.bincount().tolist() == [4]*7
             and len(b) == 56 == len(bank["B"]["outcome"]), "Archive support")
    distances = [bank["appearance_dist"], *bank["code_dist"]]
    _require(len(distances) == 4 and all(d.shape == (28, 56) and torch.isfinite(d).all()
                                          for d in distances), "Incomplete distance bank")
    return [int((a == b[d.argmin(1)]).sum()) for d in distances]


def _compare(x, y, label):
    _require(x.shape == y.shape and torch.allclose(x, y, rtol=0, atol=1e-6),
             f"Score drift in {label}")
    return float((x-y).abs().max())


def _ties(score):
    return torch.where(score == score.max())[0].tolist()


def _witness(bounds, recorded, mask, survival, preference):
    """Independently attain each endpoint with a unit mass on a recorded hold."""
    errors = []
    for name, opt in (("low", min), ("high", max)):
        member = []
        for m, (q, group) in enumerate(zip(recorded, mask, strict=True)):
            ids = [opt(np.flatnonzero(indices), key=q.__getitem__) for indices in group]
            points = np.eye(len(q))[ids]
            scores = preference[m] * survival[m] * (points @ q)
            member.append(scores)
            errors.extend(abs(scores - bounds["members"][m][name]))
        errors.extend(abs(np.mean(member, axis=0) - bounds[name]))
    _require(max(errors) <= 1e-6, "Independent pure-hold endpoint mismatch")
    return float(max(errors))


def _capture(r, bank):
    image = camera(STORE / "v225-continuous" / r["slot"] / "start-workspace.png")
    nest = Views21.observe(image, np.zeros_like(image)).nest
    # CUDA fixture_batch uses float32 reciprocal multiplication. CPU division
    # by 255 moves an exact direct-policy tie by one ULP on this panel.
    fixture = torch.nn.functional.interpolate(
        torch.from_numpy(nest).permute(2, 0, 1)[None].float() * (1.0/255), (128, 192), mode="area")
    decision = r["first"]
    detail = decision["details"]
    choices = detail["grasp"]
    comparisons = [x["comparison"] for x in choices]
    _require(len(comparisons) == len(detail["route"]) == 3
             and all(c["arm"] == r["arm"] for c in comparisons)
             and decision["veto"] == [None]*7 + ["sensor_entry"]*2
             and decision["tick"] == 0 and decision["fresh"], "Unsupported initial decision")
    preference = torch.tensor([x["preference"][0] for x in detail["route"]])[:, None]
    p = torch.tensor([c["distribution"] for c in comparisons])
    survival = torch.tensor([x["survival"] for x in choices])
    mask = (torch.arange(7)[:, None] == bank["A"]["actions"]).expand(3, -1, -1)
    _require(torch.equal(p > 0, mask) and (p >= 0).all()
             and torch.allclose(p.sum(-1), torch.ones(3, 7), rtol=0, atol=1e-6)
             and survival.shape == (3, 7) and (survival == .9).all()
             and ((preference > 0) & (preference <= 1)).all(), "Invalid conditional support")
    shifted = p.roll(1, 1)
    _require(not (shifted[mask] != 0).any(), "Shift did not break support")
    raw = bank["appearance_dist"]
    learned = bank["code_dist"]
    common = bank["B"]
    payoff = torch.stack([kernel.evaluate(fixture, common, d, raw) for d in learned])
    zero = torch.zeros_like(raw)
    rgb = kernel.evaluate(fixture, common, zero, raw).expand(3, -1)
    reader = torch.stack([kernel.evaluate(fixture, common, d, zero) for d in learned])
    uniform = mask.float()/4

    def marginal(weights, values):
        return survival * torch.stack([w @ v for w, v in zip(weights, values, strict=True)])

    per_seed = dict(
        matched=marginal(p, payoff), swapped=marginal(shifted, payoff),
        direct=kernel.direct(fixture, bank["direct"]).expand(3, -1),
        parent=marginal(torch.tensor([x["distribution"] for x in choices]),
                        torch.tensor([x["dictionary_payoff"] for x in choices])),
        uniform=marginal(uniform, payoff), rgb_only=marginal(uniform, rgb),
        reader_only=marginal(uniform, reader))
    recorded = torch.tensor([c["payoffs"] for c in comparisons])
    errors = {"payoff": _compare(payoff, recorded, "payoff")}
    for arm in kernel.METHODS:
        original = torch.tensor([c["values"][arm] for c in comparisons])
        errors[arm] = _compare(per_seed[arm], original, arm)
        _require([_ties(x) for x in per_seed[arm]] == [_ties(x) for x in original],
                 f"Per-member winning set changed in {arm}")
    combined = {k: (preference * x).mean(0) for k, x in per_seed.items()}
    selected = combined[r["arm"]]
    locked = torch.tensor(decision["scores"][:7])
    errors["deployed"] = _compare(selected, locked, "deployed")
    _require(_ties(selected) == _ties(locked) and selected.max() > 0
             and int(selected.argmax()) == decision["selected"]
             and GOALS[decision["selected"]] == decision["intent"] == r["choice"],
             "Historical winner or exact tie changed")
    bounds = certificate(payoff[:, None].expand_as(p).numpy(), mask.numpy(), survival.numpy(),
                         p.numpy(), multiplier=preference.expand_as(survival).numpy())
    errors["endpoints"] = _witness(bounds, recorded.numpy().astype(float), (p > 0).numpy(),
                                   survival.numpy().astype(float), preference[:, 0].numpy().astype(float))
    _require(all(b["winner"] == int(x.argmax()) and b["gap"] > 0
                 for b, x in zip([bounds, *bounds["members"]],
                                 [combined["matched"], *per_seed["matched"]], strict=True)),
             "No longer certified on the historical panel")
    for arm in ("matched", "uniform"):
        x = combined[arm].numpy()
        _require((x >= np.array(bounds["low"])-1e-6).all()
                 and (x <= np.array(bounds["high"])+1e-6).all(), "Outside attained range")
    return dict(slot=r["slot"], draw=r["draw"], layout=r["layout"], arm=r["arm"],
                selected=decision["selected"], exact_maximizers=_ties(selected), errors=errors,
                preference=preference.flatten().tolist(), support=mask[0].tolist(),
                per_seed={k: x.tolist() for k, x in per_seed.items()},
                scores={k: x.tolist() for k, x in combined.items()},
                winners={k: int(x.argmax()) for k, x in combined.items()}, bounds=bounds)


def _summary(rows):
    margins = []
    for row in rows:
        if row["layout"] == "OI":
            first, second = sorted(row["scores"]["reader_only"], reverse=True)[:2]
            margins.append(first-second)
    return dict(n=len(rows), exact_deployed_ties=sum(len(r["exact_maximizers"]) > 1 for r in rows),
                matches={k: sum(r["winners"][k] == r["winners"]["matched"] for r in rows)
                         for k in ("uniform", "rgb_only", "reader_only", "swapped", "direct", "parent")},
                margin_by_layout={k: min(r["bounds"]["gap"] for r in rows if r["layout"] == k)
                                  for k in ("IO", "OI")},
                single_seed_min=min(b["gap"] for r in rows for b in r["bounds"]["members"]),
                possible_flips=sum(r["bounds"]["possible_flip"] for r in rows),
                uniform_flips=sum(r["winners"]["uniform"] != r["winners"]["matched"] for r in rows),
                multiple_supported=sum(sum(r["bounds"]["supported"]) > 1 for r in rows),
                oi_reader_margin=[min(margins), max(margins)],
                max_uniform_difference=max(abs(a-b) for r in rows for a,b in
                    zip(r["scores"]["matched"], r["scores"]["uniform"], strict=True)),
                max_error={k: max(r["errors"][k] for r in rows) for k in rows[0]["errors"]})


@torch.inference_mode()
def audit():
    """Reconstruct every assigned initial decision and its supported alternatives."""
    records, sources = _inputs()
    bank = torch.load(BANK, map_location="cpu", weights_only=True)
    nearest = _bank_audit(bank)
    rows = [_capture(r, bank) for r in records]
    return dict(scope="2.2.5B initial decisions only, offline audit", sources=sources,
                goals_mm=GOALS, nearest_preparation_rgb_then_readers=nearest,
                tie_rule="first positive maximum in historical panel order",
                swapped="support-breaking sensitivity only", ablations="uniform within action",
                within_action_forecast_identifiable=False, physical_intervention_evidence="NOT RUN",
                all=_summary(rows), matched=_summary([r for r in rows if r["arm"] == "matched"]),
                weight_control=weight_control(), captures=rows)
