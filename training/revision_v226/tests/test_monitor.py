"""Artificial host ticks and independent signatures. No controller or real streams."""
from dataclasses import replace

import pytest

from training.revision_v226.monitor import (
    CHANNELS, Arrival, Clocks, Monitor, Outcome, Pickup, Placement, signals, witness,
)
from training.revision_v226.rehearsal import _book, _key, _stream
from training.revision_v226.transaction import identity
from training.revision_v22.registry import Allocation


def test_conditional_masks_failure_outage_and_refusal():
    pickup = Pickup(identity("pickup"), 1, .9, (.9, .1))
    arrival = Arrival(3, 4, identity("entry"), True, 0, True)
    place = Placement(arrival.evidence, .91, .92, .95, .05, .8)
    outcome = Outcome(6, 7, identity("sensor"), True, True, True, True)
    good, _ = signals(pickup, arrival, place, outcome)
    assert good["representation"] == pytest.approx(-.9)
    miss, _ = signals(pickup, arrival, place, replace(outcome, seating=False))
    assert miss["representation"] == pytest.approx(.9)
    no_open = replace(outcome, opening=False, withdrawal=None, seating=None)
    closed, reason = signals(pickup, arrival, place, no_open)
    assert reason == "measured" and closed["opening"] == pytest.approx(.91 ** 2)
    assert closed["withdrawal"] is closed["seating"] is closed["representation"] is None
    assert closed["availability"] == 0.
    withdrawn, _ = signals(pickup, arrival, place, replace(outcome, withdrawal=False, seating=None))
    assert withdrawn["withdrawal"] == pytest.approx(.92 ** 2) and withdrawn["seating"] is None
    outage, status = signals(pickup, arrival, place, replace(outcome, seating=None, status="outage"))
    assert status == "outage" and outage["availability"] == 1. and outage["seating"] is None
    refused = replace(no_open, opening=None, execution=False, status="refusal")
    refusal, status = signals(pickup, arrival, place, refused)
    assert status == "refusal" and refusal["execution"] == pytest.approx(.8 ** 2)
    assert refusal["opening"] is None
    skipped, status = signals(pickup, replace(arrival, admitted=False))
    assert status == "unattempted" and skipped["forecast"] is not None
    failed, status = signals(pickup, replace(arrival, admitted=False, transport=False, hold=None))
    assert status == "transport_failure" and failed["transport"] == pytest.approx(.9 ** 2)
    assert failed["forecast"] is failed["execution"] is None
    with pytest.raises(ValueError, match="conditional"):
        replace(outcome, opening=False)
    with pytest.raises(ValueError, match="outage"):
        replace(outcome, seating=None)
    with pytest.raises(TypeError):
        replace(place, grade=True)


def test_channel_clocks_do_not_decay_or_reset_across_skips():
    clocks = Clocks(dict.fromkeys(CHANNELS, .2), 500., 3)
    full = dict.fromkeys(CHANNELS, 0.) | {"seating": .98, "representation": -.9}
    previous = clocks.update(full)
    assert previous["mean"]["representation"] == -.9
    for _ in range(12):
        state = clocks.update(full | {"seating": None, "representation": None})
        assert state["statistics"]["seating"] == previous["statistics"]["seating"]
    last = clocks.update(full)
    assert last["statistics"]["seating"] > previous["statistics"]["seating"]
    assert last["eligible"]["seating"] == 2 and last["missing"]["seating"] == 12
    assert last["eligible"]["execution"] == 14 and "seating" not in last["ranking"]


def test_pins_clock_identity_and_stage_denials(tmp_path):
    host, sensor = _key("allocator"), _key("sensor")
    model, cycle = identity("model"), identity("cycle")
    row = Allocation(identity("slot"), identity("subject"), "monitor", "monitor", cycle,
                     model, identity("match"))
    book = _book(host, identity("plan"), (row,))
    opts = dict(allocator=book.key, allocation=book.root,
                sensor=sensor.public_key().public_bytes_raw(), model=model, cycle=cycle,
                reference=dict.fromkeys(CHANNELS, .2), threshold=500., floor=1, conditional_nulls=False)
    with pytest.raises(ValueError, match="Repeated"):
        Monitor.begin(tmp_path / "prior", book, spent=(row.parent,), **opts)
    with pytest.raises(ValueError, match="authority"):
        Monitor.begin(tmp_path / "other", book, **(opts | {"allocation": identity("else")}))
    run = Monitor.begin(tmp_path / "monitor", book, **opts)
    p = Pickup(identity("frame"), 2, .9, (.8, .2))
    head = run.record(run.root, p, 3)
    assert run.inspect(head)["pending"] and run.inspect(head)["charged"] == 1
    with pytest.raises(ValueError):
        run.record(head, p, 4)
    arrival = Arrival(4, 5, identity("arrival"), True, 0, True)
    with pytest.raises(ValueError, match="Untrusted"):
        run.record(head, arrival, 6, host.sign(witness(run.root, head, arrival)))
    old = replace(arrival, start=3)
    with pytest.raises(ValueError, match="Late"):
        run.record(head, old, 6, sensor.sign(witness(run.root, head, old)))
    head2 = run.record(head, arrival, 6, sensor.sign(witness(run.root, head, arrival)))
    place = Placement(arrival.evidence, .9, .9, .9, .9, .9)
    with pytest.raises(ValueError, match="Wrong arrival"):
        run.record(head2, replace(place, packet=identity("other")), 7)
    with pytest.raises(ValueError, match="Stale journal"):
        run.record(head, place, 7)
    head3 = run.record(head2, place, 7)
    outcome = Outcome(8, 9, identity("result"), True, True, True, True)
    with pytest.raises(ValueError, match="Untrusted"):
        run.record(head3, outcome, 10, sensor.sign(witness(run.root, head2, outcome)))
    tail = run.record(head3, outcome, 10, sensor.sign(witness(run.root, head3, outcome)))
    assert Monitor(run.path, run.root).inspect(tail)["exhausted"]
    (run.path / "00000003.record").unlink()
    with pytest.raises(ValueError, match="truncated"):
        run.inspect(tail)


def test_selective_observation_is_not_an_observed_failure(tmp_path):
    run, head = _stream(tmp_path / "outage", identity("policy"), ["ok"] * 2 + ["outage"] * 26)
    state = run.inspect(head)
    assert state["detector"] == "empirical"
    last = state["history"][-1]
    assert last["crossing"] == ["availability"]
    assert last["eligible"]["seating"] == 2
    assert last["mean"]["seating"] == pytest.approx(.01 ** 2)
    assert last["missing"]["seating"] + 2 == state["charged"]
