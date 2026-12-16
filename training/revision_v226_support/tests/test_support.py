"""Intervention-screen tests with no knowledge of new handoff outcomes."""

from collections import Counter
from copy import deepcopy
import numpy as np
import pytest
from training.revision_v22.contracts import check, load, digest
from training.revision_v226_support import (
    registration as reg,
    recover,
    continuation,
    before,
    predict,
    results,
    measure,
    motors,
    capture,
)


def rows():
    return load(reg.REG)["rows"]


def observed(trials):
    return [
        dict(
            slot=r["slot"],
            index=before.old.GOALS.index(r["goal"]),
            xyz=[0.4, 0.1, 0.2],
            axis=[1.0, 0.0],
            initial_joints=[0.0] * 9,
            completed_carry=True,
            accepted=True,
            exact=True,
            hand=dict(
                gap=23.0,
                pitch=0.0,
                codes=np.zeros((4, 4)).tolist(),
                optical=dict(
                    centre_mm=[0.0, 0.0, 2.0 * (r["mode"] == "flat2")], sensitivity_mm=[0.6] * 3
                ),
            ),
        )
        for r in trials
    ]


def test_roles_and_budget():
    cfg = reg.config()
    schedule = rows()
    assert all(
        r["gap"] is None and r["role"] == "intervention_test" and r["arm"] == "P1" for r in schedule
    )
    assert (
        len(set(r["slot"] for r in schedule)) == 112 and len(set(r["group"] for r in schedule)) == 2
    )
    assert Counter(r["batch"] for r in schedule) == {0: 28, 1: 28, 2: 28, 3: 28}
    assert cfg["batches"] == ["IO", "OI", "OI", "IO"] and not any(cfg["forbidden"].values())
    assert schedule == reg.assign(cfg)
    assert (
        len({(r["group"], r["layout"], tuple(r["goal"]), r["mode"], r["repeat"]) for r in schedule})
        == 112
    )
    for a, b in zip(schedule[::2], schedule[1::2]):
        assert a["mode"] != b["mode"] and all(
            a[k] == b[k] for k in ("layout", "group", "goal", "repeat")
        )


def test_historical_exclusion():
    historical = reg.prov.assignments()
    protected = {tuple(x["jitter"]) for rr in historical.values() for x in rr}
    camera = {tuple(r["jitter"]) for r in load(reg.camera.REG)["rows"]}
    assert len(camera) == 6 and not ({tuple(r["jitter"]) for r in rows()} & (protected | camera))
    assert load(reg.SIGN)["parent"] == load(reg.camera.LOCK)["head"]


def test_preserve_interrupted_start():
    plan = rows()
    x = recover.recorded(plan)
    assert x[40]["completed"] is False and x[40]["retry"] is False
    src, _ = continuation.incident(40, plan[40], x[40])
    assert src.state == "interrupted" and src.slot == plan[40]["slot"]
    item = deepcopy(x[40])
    item["retry"] = True
    with pytest.raises(ValueError):
        continuation.incident(40, plan[40], item)
    with pytest.raises(ValueError):
        recover.seal_files(reg.STORE / plan[0]["slot"])


def test_missing_attempt_is_unmatched_and_not_a_contrast():
    cfg = reg.config()
    rr = rows()
    seen = observed(rr)
    all_blocks = results.crossed(rr, seen, cfg)
    assert len(results.witness(all_blocks, "z", "nominal")["confirmed"]) == 14
    assert not results.witness(all_blocks, "z", "sensitivity")["confirmed"]
    seen[40] = dict(slot=rr[40]["slot"], interruption="incident", hand=None, accepted=False)
    blocks = results.crossed(rr, seen, cfg)
    assert len(results.witness(blocks, "z", "nominal")["confirmed"]) == 13
    bad = next(b for b in blocks if 40 in b["indices"])
    assert not bad["match"]["eligible"] and bad["fields"]["z"] is None
    with pytest.raises(ValueError):
        results.crossed(rr[:-1], seen[:-1], cfg)


def test_opposite_directions_cannot_replicate():
    rr = rows()
    seen = observed(rr)
    for row, v in zip(rr, seen):
        if row["ordinal"] == 1:
            v["hand"]["optical"]["centre_mm"][2] *= -1
    groups = results.crossed(rr, seen, reg.config())
    proof = results.witness(groups, "z", "nominal")
    assert proof["separated_blocks"] == 28 and not proof["confirmed"]


def test_guard_refuses_place():
    class Trial:
        stage = 2

    with pytest.raises(ValueError):
        capture.Trace.step(Trial(), None)

    class Packet:
        stage = 2

    class Broker:
        identity = "test"

        def predict(self, *args):
            raise AssertionError("PLACE reached the policy")

    with pytest.raises(capture.EndPickup):
        capture.Upstream(Broker()).predict(Packet(), None, "P1")


def test_strict_pairwise_ranges():
    assert results.separation([2, 3, 3.5, 4.5], [0] * 4, 1.0)["sign"] == 0
    assert results.separation([2, 3, 4, 4.5], [0] * 4, 1.0)["sign"] == 1
    assert results.separation([4, 4.5, 2, 3], [0] * 4, 1.0)["sign"] == -1
    assert results.separation([2, 3, 4, 4.5], [0, 0.01, 0, 0], 1.0)["sign"] == 0
    with pytest.raises(ValueError):
        results.separation([0, 0, float("inf"), 0], [0] * 4, 1.0)
    with pytest.raises(ValueError):
        results.separation([0, 0, 0, 0], [0, -1, 0, 0], 1.0)


@pytest.mark.parametrize(
    "key,value", [("xyz", [0.403, 0.1, 0.2]), ("axis", [0.0, 1.0]), ("initial_joints", [0.001] * 9)]
)
def test_unmatched_pose_does_not_pass(key, value):
    records = observed(rows())[:4]
    assert results.match(records, reg.config()["matching"])["eligible"]
    records[-1][key] = value
    assert not results.match(records, reg.config()["matching"])["eligible"]


def test_action_isolation_and_missing_forecast():
    rr = rows()
    obs = observed(rr)
    predictions = [np.ones(predict.SHAPE) for _ in rr]
    for pred, o in zip(predictions, obs):
        pred[:, :, :, o["index"]] = 0
    predictions[0] = None
    obs[1]["exact"] = False
    report = results.forecasts(rr, obs, predictions, results.crossed(rr, obs, reg.config()))
    assert report["primary"]["total"]["n"] == 110
    assert report["all_readable"]["total"]["n"] == 111
    assert report["difference"]["n"] == 27
    assert set(report["primary"]["total"]["scores"].values()) == {0.0}


def test_unauthorized_forecast_fields():
    with pytest.raises(ValueError):
        before.decode(bytes(np.prod(predict.SHAPE) * 8 + 8))
    with pytest.raises(ValueError):
        predict.predict([None] * 4, bytes(predict.N * 4 + 1))
    bad = np.ones(predict.SHAPE)
    bad[1, 1, 1, 1, 1] = np.nan
    with pytest.raises(ValueError):
        before.decode(bad.tobytes())


def test_do_not_average_between_code_systems():
    y = np.ones((4, 4))
    p = np.zeros((4, 4, 4))
    p[1::2] = 2
    assert set(results.code_loss([results.error(p, y)])["scores"].values()) == {1.0}


def test_agreement_host_only():
    assert measure.load(measure.PLAN)["prediction_scope"] == digest(before.SCOPE)
    assert before.verified()["scope"]["arms"] == list(predict.NAMES)


def test_missing_call_cannot_be_a_latency():
    report = motors.latency([10000000, 35000000])
    assert report["late"] == 1 and report["n"] == 2
    with pytest.raises(ValueError):
        motors.latency([0, 1])
