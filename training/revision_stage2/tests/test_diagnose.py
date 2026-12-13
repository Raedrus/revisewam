"""Synthetic panels only. No acquisition, policy or archived labels."""
import json
import math

import pytest

from training.revision_stage2.diagnose import ARMS, COMMANDS, SEEDS, diagnose


def scores(index, code=False, observed=False):
    p = [.2, .2, .2]
    p[index] = .8
    out = dict(commands_mm=list(COMMANDS), logits=[math.log(x/(1-x)) for x in p],
               transport=[.5, .5, .5], seat=p, weighted=[x/2 for x in p],
               choices=dict(seat=COMMANDS[index], weighted=COMMANDS[index]))
    if code:
        out["code"] = [[0 if observed else 3, 0, 0, 0] for _ in COMMANDS]
    if not observed:
        out.update(lift=[1.]*3, arrival=[.5]*3)
    return out


def scene(name, block, target=0, complete=True):
    labels = ["failed", "partial_seat", "failed"]
    if target is not None:
        labels[target] = "seated"
    return dict(scene_id=name, session_id=f"session-{block}", reset=block, side="left", lip=8,
                pickup_condition="free", branches={str(mm): f"{name}-{mm}" for mm in COMMANDS},
                outcomes=[dict(lifted=True, arrived=complete or i != 2) for i in range(3)], status=labels,
                references=dict(rigid=-12, gap_aware=12, gap_rgb_mm=None if complete else 2.5),
                seeds={s: {arm: scores(i, arm in ("structured", "incumbent"))
                           for arm, i in zip(ARMS, [0, 1, 2, 0])} for s in SEEDS},
                observed={s: scores(1, True, True) for s in SEEDS} if complete else {})


def test_counts_and_equal_block_weighting():
    report = diagnose([scene("a", 0), scene("b", 0), scene("c", 1, 1), scene("d", 1, None)])
    json.dumps(report, allow_nan=False)
    counts = report["counts"]
    assert counts["executions"] == 12 and counts["blocks"] == 2
    assert counts["all_failed"] == 1 and counts["opportunities"] == counts["seated"] == 3
    assert report["all_failed"] == ["d"]
    assert len(report["warnings"]) == 12
    assert all(w["max_weighted"] == .4 and w["warning_score"] == .6 for w in report["warnings"])
    assert report["seeds"]["0"]["structured"]["weighted"]["regret_count"] == 1
    assert report["references"]["fixed_-12"]["successes"] == 2
    assert report["references"]["gap_aware"]["successes"] == 1
    assert "gap_rgb_mm" not in report["references"]
    paired = report["paired"]["direct"]["weighted"]
    assert paired["blocks"] == {"0": 1., "1": -.5} and paired["delta"] == .25
    assert [paired["seeds"]["0"][k] for k in ("wins", "losses", "ties")] == [2, 1, 1]
    assert report["paired"]["direct_aux"]["seat"]["delta"] == .5
    assert report["scenes"][-1]["seeds"]["0"]["structured"]["weighted"]["signed_margin"] is None
    rows = [scene("a", 0), scene("b", 0), scene("c", 1, 1)]
    assert diagnose(rows)["paired"]["direct"]["seat"]["delta"] == 0.
    rows[-1]["seeds"]["0"]["direct"] = scores(0)
    assert diagnose(rows)["paired"]["direct"]["seat"]["delta"] == pytest.approx(1/6)


def test_diagnostic_substitution():
    rows = [scene("a", 0), scene("b", 1, 1), scene("c", 2, 2), scene("d", 3, None),
            scene("incomplete", 4, 0, False)]
    report = diagnose(rows)
    assert report["counts"]["executions"] == 15 and report["counts"]["all_arrived"] == 4
    for arm in ("structured", "incumbent"):
        info = report["seeds"]["1"][arm]["substitution"]
        assert info["n"] == 4 and info["excluded_incomplete"] == 1
        assert info["rescues"] == info["harms"] == info["persistent_misses"] == info["coverage_incidents"] == 1
        assert info["mean_d_sub"] == 0 and info["mean_code_l2"] == 3
        assert report["scenes"][-1]["seeds"]["1"][arm]["substitution"] is None
        first = report["scenes"][0]["seeds"]["1"][arm]
        assert first["weighted"]["signed_margin"] == pytest.approx(.3)
        assert first["substitution"]["actions"][0]["observed_scorer_error"] == pytest.approx(.64)
    single = diagnose([rows[0]])["seeds"]["0"]["structured"]
    assert single["seat"]["brier"] == pytest.approx(.04)
    assert single["weighted"]["brier"] == pytest.approx((.36+.01+.01)/3)
    assert single["weighted"]["failed_brier"] is None
    assert diagnose([rows[-1]])["seeds"]["0"]["structured"]["substitution"]["mean_d_sub"] is None


@pytest.mark.parametrize("fault", [
    lambda r: r["branches"].pop("32"),
    lambda r: r["branches"].update({"32": r["branches"]["12"]}),
    lambda r: r["status"].pop(),
    lambda r: r["seeds"].pop("2"),
    lambda r: r["seeds"]["1"].pop("direct_aux"),
    lambda r: r["seeds"]["0"]["direct"]["commands_mm"].reverse(),
    lambda r: r["seeds"]["0"]["direct"]["choices"].update(seat=32),
    lambda r: r["seeds"]["0"]["structured"]["code"][0].pop(),
    lambda r: r["seeds"]["0"]["direct"]["logits"].__setitem__(0, math.nan),
    lambda r: r["seeds"]["0"]["direct"]["arrival"].__setitem__(0, math.inf),
    lambda r: r["seeds"]["0"]["direct"]["transport"].__setitem__(0, .6),
    lambda r: r["observed"].pop("0"),
    lambda r: r["observed"]["0"]["transport"].__setitem__(0, .7),
    lambda r: r["observed"]["0"]["code"][0].__setitem__(0, math.nan),
    lambda r: r["references"].pop("rigid"),
    lambda r: r["outcomes"][0].update(arrived=False),
    lambda r: r["status"].__setitem__(0, "unknown"),
])
def test_incomplete_or_inconsistent_panel(fault):
    row = scene("a", 0)
    fault(row)
    with pytest.raises(ValueError):
        diagnose([row])


def test_duplicate_scene_or_execution():
    with pytest.raises(ValueError):
        diagnose([scene("a", 0), scene("a", 1)])
    a, b = scene("a", 0), scene("b", 1)
    b["branches"]["12"] = a["branches"]["12"]
    with pytest.raises(ValueError):
        diagnose([a, b])
