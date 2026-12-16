"""Counterfactual headroom bound and paired margins on the frozen old-coordinate support."""

from itertools import combinations
import numpy as np

from training.revision_v22.contracts import ROOT, check, digest, load, publish
from training.revision_v226.bounds import certificate
from training.revision_v226_transfer import pairs
from . import menus, study, scoring
from .conditional import ARMS

PLAN = ROOT / "plans/revision-v226-refinement-envelope.json"
RESULT = study.REPORT / "envelope.json"


def bounds(folds, h, c, i):
    # q is invariant in the action dimension. Conditional weights depend on action.
    masks = []
    values = []
    laws = []
    coarse = []
    rates = []
    for p, r, q, original, support, s in folds:
        masks.append(np.broadcast_to(support, (3, 7, 4, 2)))
        values.append(np.broadcast_to(q[h, :, i, None], (3, 7, 4, 2)))
        laws.append(r[:, ARMS.index("restricted"), i])
        coarse.append(p[c, :, i])
        rates.append(np.full((3, 7), s))
    return certificate(
        np.concatenate(values),
        np.concatenate(masks),
        np.concatenate(rates),
        np.concatenate(laws),
        coarse=np.concatenate(coarse),
    )


def audit_head(folds, h, c, menu, rows):
    scores = np.array(menu["scores"])[h, c]
    baseline = np.array(menu["baseline"])[h, c]
    hold = scores[ARMS.index("restricted")]
    scene = scores[ARMS.index("scene")]
    checks = []
    for i in range(42):
        record = bounds(folds, h, c, i)
        check(
            all(record["supported"])
            and np.allclose(hold[i], record["score"], rtol=0, atol=1e-14)
            and int(hold[i].argmax()) == record["winner"],
            "Unexplained model decision",
        )
        lo = np.asarray(record["low"])
        hi = np.asarray(record["high"])
        check(
            (scores[:, i] >= lo - 1e-14).all() and (scores[:, i] <= hi + 1e-14).all(),
            "Escaped legal within-group range",
        )
        k = int(scene[i].argmax())
        check(k == record["winner"] or record["possible_flip"], "Switch despite proof")
        # For all 21 rival pairs, A=B by exact centered replay on the duplicated parent payoff.
        # This is a support decomposition, never an attribution to extra reader coordinates.
        margins = []
        for a, b in combinations(range(7), 2):
            old = float(baseline[i, a] - baseline[i, b])
            ref = float(hold[i, a] - hold[i, b])
            revised = float(scene[i, a] - scene[i, b])
            change = ref - old
            tilt = revised - ref
            check(abs(old + change + tilt - revised) < 1e-14, "Lost margin change")
            margins.append([a, b, old, old, ref, revised, change, tilt])
        checks.append(
            dict(
                winner=record["winner"],
                revised=k,
                old=int(baseline[i].argmax()),
                lower=lo.tolist(),
                upper=hi.tolist(),
                gap=record["gap"],
                possible=record["possible_flip"],
                extreme=record["adverse_choice"],
                margins=margins,
            )
        )
    # Optimism can only lower proper loss. Outcome-specific endpoints never go to inference.
    ix = scoring.actions(rows)
    targets = np.asarray([r["joint"] for r in rows])
    scale = menu["survival"]
    left = np.array([r["lower"][i] for r, i in zip(checks, ix)]) / scale
    right = np.array([r["upper"][i] for r, i in zip(checks, ix)]) / scale
    hindsight = pairs.quality(np.where(targets, right, left), rows)
    control = np.array(menu["point"])[h, 1, np.arange(42), ix] / scale
    comparator = pairs.quality(control, rows)
    return dict(
        rows=checks,
        possible=sum(r["possible"] for r in checks),
        change_support=sum(r["winner"] != r["old"] for r in checks),
        change_weights=sum(r["revised"] != r["winner"] for r in checks),
        original_to_scene=sum(r["revised"] != r["old"] for r in checks),
        conditional_floor=hindsight,
        command_only=comparator,
        optimistic_brier_headroom=comparator["brier"] - hindsight["brier"],
        optimistic_logloss_headroom=comparator["logloss"] - hindsight["logloss"],
    )


def audit():
    check(load(PLAN)["parent"] == digest(menus.RESULT), "Unpinned choices")
    rows, data, prev = scoring.read()
    folds = [menus.fold(k, d, prev) for k, d in enumerate(data["responses"])]
    return dict(
        plan=digest(PLAN),
        choices=digest(menus.RESULT),
        columns=[
            "i",
            "j",
            "parent_restricted",
            "parent_scene",
            "split_restricted",
            "split_scene",
            "representative_change",
            "conditional_change",
        ],
        description="Signed i minus j. Per-start analytic intervals, no outcome input to decisions.",
        heads={
            name: {
                mode: audit_head(folds, h, c, data["menu"], rows)
                for c, mode in enumerate(menus.MASS)
            }
            for h, name in enumerate(menus.HEADS)
        },
    )


if __name__ == "__main__":
    result = audit()
    publish(RESULT, result)
    for name, v in result["heads"].items():
        for mode, stats in v.items():
            print(name, mode, {k: x for k, x in stats.items() if k not in ("rows", "command_only")})
