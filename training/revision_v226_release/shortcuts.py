"""Host-only explanatory ceilings on the original development inventory. Never export a policy."""

from itertools import permutations
from collections import defaultdict
import numpy as np
from training.revision_v22.contracts import ROOT, PANEL, load, publish, digest, check
from training.revision_v226.provenance import PRIOR
from training.revision_v226_camera.readout import signed
from .score import RESULT, SOURCE, SCORES, REPORT, ARMS, facts, ranking, probability

PLAN = ROOT / "plans/revision-v226-release-controls.json"
OUT = REPORT / "shortcuts.json"


def upper(matches):
    check(matches.shape == (7, 7), "Wrong command inventory")
    i, j = np.triu_indices(7, 1)
    orders = np.array(list(permutations(range(7))))
    return int(matches[orders[:, i], orders[:, j]].sum(1).max())


def test_views(q, y, mode):
    check(
        q.shape == (7, 7) and y.shape == (7,) and mode in ("one_station", "one_hand"), "Wrong group"
    )
    exposures = q.T if mode == "one_station" else q
    ranks = [ranking(v, y, np.zeros(7)) for v in exposures]
    return np.array(
        [
            sum(r["credit"] for r in ranks) / 7,
            sum(r["pairs"] for r in ranks) / 7,
            float(np.square(exposures - y[None]).mean()),
        ]
    )


def audit():
    data = facts()
    check(digest(RESULT) == load(SCORES)["predictions"], "Changed fit")
    slots = signed(SOURCE)
    tags = {r["slot"]: r for r in load(PRIOR / "practice.json")["rows"] if r["role"] == "B_old_fit"}
    controls = ("one_station", "one_hand")
    findings = {a: {c: [] for c in controls} for a in ARMS}
    cells = defaultdict(list)
    counts = {k: np.zeros((7, 7), dtype=int) for k in ("IO", "OI")}
    commands = [[a.x, a.z] for a in PANEL]
    for (parent, y, layout, grid), f in zip(data, slots["folds"], strict=True):
        meta = [tags[slots["inputs"][idx]["slot"]] for idx in f["held"]]
        for rack in counts:
            idx = np.flatnonzero(layout == rack)
            ids = [commands.index(meta[i]["goal"]) for i in idx]
            check(
                sorted(ids) == list(range(7)) and all(meta[i]["group"] == parent for i in idx),
                "Unexpected preparation",
            )
            z = y[idx, 2].astype(int)
            for i, t in zip(ids, z, strict=True):
                cells[rack, i].append(int(t))
            for ai, a in enumerate(ids):
                for bi, b in enumerate(ids):
                    counts[rack][a, b] += int(z[ai] > z[bi])
            for arm in ARMS:
                q = probability(np.array(grid[arm]))[..., 2][np.ix_(idx, idx)]
                for c in controls:
                    findings[arm][c].append(test_views(q, z, c))
    pairs = sum(int(c.sum()) for c in counts.values())
    result = {}
    for arm, control in findings.items():
        result[arm] = {}
        for c, items in control.items():
            x = np.array(items)
            check(x.shape == (8, 3) and int(x[:, 1].sum()) == pairs, "Missing comparisons")
            result[arm][c] = dict(
                mean_credit=float(x[:, 0].sum()),
                rate=float(x[:, 0].sum() / pairs),
                brier_vs_original_event=float(x[:, 2].mean()),
            )
    check(len(cells) == 14 and all(len(v) == 4 for v in cells.values()), "Missing cell")
    return dict(
        plan=digest(PLAN),
        scores=digest(SCORES),
        posthoc=True,
        cells=len(cells),
        fixed_cells=sum(min(v) == max(v) for v in cells.values()),
        same_command_and_rack_discordances=sum(sum(v) * (len(v) - sum(v)) for v in cells.values()),
        same_command_and_rack_pairs=len(cells) * 6,
        minimum_table_errors=sum(min(sum(v), len(v) - sum(v)) for v in cells.values()),
        ranking_pairs=pairs,
        one_order_ceiling=upper(sum(counts.values())),
        rack_orders_ceiling=sum(upper(v) for v in counts.values()),
        controls=result,
    )


if __name__ == "__main__":
    results = audit()
    publish(OUT, results)
    print(results)
