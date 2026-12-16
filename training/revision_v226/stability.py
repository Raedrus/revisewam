"""Post-lock arithmetic on every replayed reset. No selected outcomes or grades.

Cross one pickup prediction with another capture's conditional response only
for the same archived reset parent. A crossing is a sensitivity diagnostic,
not a valid new execution, a refit, or a measurement of physical effects.
"""

from itertools import combinations
from collections import Counter
import numpy as np

from training.revision_v22.contracts import check, digest, load, serial
from .journal import check_complete
from .planner import Prospect


def value(pickup, response):
    """Keep the primary aggregator, canonical draw order and tie rule."""
    scores = []
    for members in pickup:
        scores.append(
            sum(
                a["transport"] * Prospect(tuple(a["distribution"]), tuple(map(tuple, q))).value(2)
                for a, q in zip(members, response, strict=True)
            )
            / len(members)
        )
    return np.array(scores, dtype=float)


def _winner(v):
    return int(v.argmax()) if v.max() > 0 else None


def cross(aa, ab, ba, bb):
    """Decompose each action's change symmetrically over the two replacement orders."""
    pickup = ((ba - aa) + (bb - ab)) / 2.0
    placement = ((ab - aa) + (bb - ba)) / 2.0
    check(np.allclose(pickup + placement, bb - aa, rtol=0, atol=1.0e-14), "Lost interaction")
    i, j, k, l = map(_winner, (aa, ab, ba, bb))
    return dict(
        both_changed=int(i != l),
        pickup_changed=int(i != k) + int(l != j),
        response_changed=int(i != j) + int(l != k),
        pickup_max_abs=float(np.abs(pickup).max()),
        response_max_abs=float(np.abs(placement).max()),
        max_score_delta=float(abs(aa.max() - bb.max())),
    )


def summarize(rows):
    keys = ("pickup_max_abs", "response_max_abs", "max_score_delta")
    return dict(
        pairs=len(rows),
        directed_crossings=2 * len(rows),
        **{
            k: sum(row[k] for row in rows)
            for k in ("pickup_changed", "response_changed", "both_changed")
        },
        **{
            k: dict(median=float(np.median([r[k] for r in rows])), maximum=max(r[k] for r in rows))
            for k in keys
        },
    )


def audit(root):
    from .control_replay import observations
    from .route_probe import REPORT, ROSTER

    manifest = REPORT / "jobs.json"
    check(digest(manifest) == ROSTER, "Changed historical roster")
    roster = sorted(load(manifest)["rows"], key=lambda r: r["slot"])
    reset = load(root / "reset.json")
    heads = load(root / "journals/reset.json")
    check(len(roster) == len(reset["records"]) == len(heads) == 32, "Inexact denominator")
    check(
        len(set(r["slot"] for r in roster)) == 32 and len(set(r["group"] for r in roster)) == 4,
        "Expected four parents",
    )
    from .control_replay import CAPTURES

    check(
        [r["slot"] for r in roster] == sorted(p.name for p in CAPTURES.iterdir() if p.is_dir()),
        "Unmatched images",
    )
    sources, q, values, margins = [], [], [], []
    for i, (head, receipt, o) in enumerate(
        zip(heads, reset["records"], observations(), strict=True)
    ):
        decision = check_complete(
            root / "journals/reset" / f"{i:02d}.jsonl", reset["identity"], head["head"]
        )[0]["data"]
        check(
            digest(serial(decision)) == receipt["decision"]
            and decision["observation"] == o.key()
            and decision["selected"] == receipt["chosen"],
            "Detached decision",
        )
        packets = [item["forecast"]["members"] for item in decision["estimates"][:7]]
        response = [row["conditional_ow"] for row in packets[0]]
        check(
            len(packets) == 7
            and len(response) == 3
            and all([row["conditional_ow"] for row in p] == response for p in packets),
            "Action directly enters placement score",
        )
        v = value(packets, response)
        check(
            receipt["values"] == v.tolist() and _winner(v) == receipt["chosen"],
            "Unexplained release choice",
        )
        sources.append(packets)
        q.append(response)
        values.append(v)
        margins.append(float(np.diff(np.sort(v)[-2:])[0]))
    groups = {}
    for i, r in enumerate(roster):
        key = (r["draw"], r["layout"])
        groups.setdefault(key, []).append(i)
    check(
        len(groups) == 8
        and all(len({roster[i]["arm"] for i in ids}) == len(ids) == 4 for ids in groups.values()),
        "Dropped replicate",
    )
    within, other = [], []
    for i, j in combinations(range(32), 2):
        a, b = roster[i], roster[j]
        if a["group"] != b["group"]:
            continue
        check(a["jitter"] == b["jitter"] and a["draw"] == b["draw"], "Unmatched reset")
        pairs = within if a["layout"] == b["layout"] else other
        pairs.append(cross(values[i], value(sources[i], q[j]), value(sources[j], q[i]), values[j]))
    check((len(within), len(other)) == (48, 64), "Unexpected factorization")
    setups = []
    for (draw, layout), ids in sorted(groups.items()):
        top = [float(values[i].max()) for i in ids]
        picks = [_winner(values[i]) for i in ids]
        setups.append(
            dict(
                draw=draw,
                layout=layout,
                indices=ids,
                choices=picks,
                top=top,
                span=max(top) - min(top),
                stable=len(set(picks)) == 1,
            )
        )
    return dict(
        scope="Post-lock, exploratory frozen release predictions. No labels, training or grades.",
        reset=digest(root / "reset.json"),
        roster=ROSTER,
        parents=4,
        captures=32,
        executed_counterfactuals=0,
        actual_motion=False,
        seating=False,
        aggregation="Same three-member conditional O x W backup throughout. Per-action symmetric replacement.",
        winner_counts=dict(Counter(str(_winner(x)) for x in values)),
        gaps=dict(minimum=min(margins), median=float(np.median(margins)), maximum=max(margins)),
        stable_setups=sum(x["stable"] for x in setups),
        setups=setups,
        same_setup=summarize(within),
        opposite_layout=summarize(other),
    )
