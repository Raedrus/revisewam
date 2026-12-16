"""Portable no-motion tests. Native camera fixtures are rendered by projection only."""
from dataclasses import replace
from pathlib import Path
import math

import cv2
import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from training.revision_v2.contracts import PickupV2, digest
from training.revision_v2.policy import pack
from training.revision_v2.sensors import workspace_camera, wrist_camera
from training.revision_v21.invocation import START, CONTINUE, WIDTH
from training.revision_v22.contracts import Observation22, PANEL
from training.revision_v22.planning import Ledger
from training.revision_v226 import boundary, dispatch
from training.revision_v226.control_replay import MockWriter, Probe
from training.revision_v226.dispatch import CalibrationScope, Controller, Estimate, Option, RegionEvidence, choose
from training.revision_v226.journal import Journal, check_complete


@pytest.fixture
def obs():
    q = np.array([-.59, .44, .16, -2.09, -.11, 2.52, 1.57, .04, .04], np.float32)
    cam = workspace_camera(1280, 960)
    views = []
    for c in (cam, wrist_camera(cam, q)):
        im = np.zeros((960, 1280, 3), np.uint8)
        pts = [c.project((x, y, .01)) for x in (.42, .51) for y in (-.115, -.085)]
        cv2.fillConvexPoly(im, cv2.convexHull(np.int32(pts)), (255, 128, 0))
        views.append(im)
    return Observation22(*views, np.tile(q, (5, 1)), q, 0, 0)


class Actor:
    identity = digest(b"mock decoder")

    def __init__(self):
        self.calls = []
        self.event = 0

    def predict(self, packet, entry, mode):
        self.calls.append((mode, packet.goal.tobytes()))
        raw = np.zeros(WIDTH, np.float32)
        raw[7] = .04
        raw[64+self.event] = 1.
        return raw, digest(bytes([mode]) + pack(packet, entry))


class Policy:
    identity = digest(b"mock policy")

    def evaluate(self, o, ledger, options, goals, pickup):
        for opt in options:
            yield Estimate(1. if opt.intent not in PANEL else .5, None, {"q": [1., 0.]})


@pytest.fixture
def book(tmp_path):
    with Journal(tmp_path/"chain", Policy.identity) as journal:
        yield journal


def test_canonical_selection():
    a, b = [Option("GRASP", x) for x in PANEL[:2]]
    for rows in ((a, b), (b, a)):
        k, skill = choose(rows, [.5, .5], [None, None])
        assert rows[k] == a and skill == "GRASP"
    assert choose([a, b], [.5, math.nextafter(.5, 1.)], [None, None])[0] == 1
    assert choose([Option("PLACE"), Option("CARRY")], [.5, .5], [None, None])[0] == 1
    assert choose([a], [0.], [None]) == (None, "ABSTAIN")
    for scores, reasons in (([.5], ["veto"]), ([None], [None]), ([float("nan")], [None])):
        with pytest.raises(ValueError):
            choose([a], scores, reasons)
    with pytest.raises(ValueError):
        choose([a, a], [.5, .5], [None, None])


def test_mask_before_any_mixing(obs):
    a = boundary.localize(obs)
    original_hand = boundary.hand_input(obs)
    obs.workspace[324:424, 821:921] = (255, 128, 0)
    obs.wrist[:180] = (255, 128, 0)
    b = boundary.localize(obs)
    assert np.array_equal(a.views, b.views) and np.array_equal(a.pixels, b.pixels)
    assert all(a.goal(x) == b.goal(x) for x in PANEL)
    assert all(Probe.restricted(a, a.goal(x)) == Probe.restricted(b, b.goal(x)) for x in PANEL)
    assert all(np.array_equal(x, y) for x, y in zip(original_hand, boundary.hand_input(obs)))
    obs.workspace[300:345, 300:345] = (255, 128, 0)
    with pytest.raises(ValueError, match="ambiguous"):
        boundary.localize(obs)


def test_wire_dynamic_mask_and_goal_substitution(obs):
    pickup = boundary.localize(obs)
    panel = PANEL + tuple(PickupV2(-10.5+4.1*i, 13.25+.33*i) for i in range(9))
    goals = tuple(pickup.goal(x) for x in panel)
    mask = tuple(x in PANEL for x in panel)
    blob = boundary.encode_menu(panel, goals, mask)
    assert blob == boundary.encode_menu(panel[::-1], goals[::-1], mask[::-1])
    offered, reconstructed, admitted = boundary.decode_menu(blob, pickup)
    assert len(offered) == 16 and dict(zip(offered, admitted)) == dict(zip(panel, mask))
    assert all(g == pickup.goal(a) for g, a in zip(reconstructed, offered))
    for corrupt in (blob[:-1], blob + b"X", blob.replace(goals[2], goals[3]), b"G225"+blob[4:]):
        with pytest.raises(ValueError):
            boundary.decode_menu(corrupt, pickup)
    with pytest.raises(ValueError):
        boundary.canonical_panel(panel + (panel[0],))
    with pytest.raises(ValueError):
        PickupV2(32.001, 14.)


def test_region_proof_and_exact_interior(obs, book, tmp_path):
    a, b = PickupV2(5.25, 14.65), PickupV2(-1.25, 14.75)
    panel = PANEL + (a, b)
    actor = Actor()
    policy = Policy()
    key = Ed25519PrivateKey.generate()
    pub = key.public_key().public_bytes_raw()
    ancestry = digest(b"synthetic independent provenance")
    scope = CalibrationScope(digest(b"plan"), ancestry, digest(b"camera"), "free",
                             Ed25519PrivateKey.generate().public_key().public_bytes_raw(), pub)
    tested = (3., 7., 13.5, 15.5)
    cert = RegionEvidence(scope.identity(), policy.identity, actor.identity,
                          digest(b"held band validation"), ((tested, (4., 6., 14., 15.)),), b"")
    cert = replace(cert, signature=key.sign(cert.message()))
    for changed in (replace(cert, actor=digest(b"other")), replace(cert, regions=((tested, (-4., 6., 14., 15.)),))):
        with pytest.raises(ValueError):
            Controller(policy, actor, MockWriter(obs), book, panel=panel,
                       support=changed, scope=scope)
    for bad in (replace(scope, plan=digest(b"other")), replace(scope, family="flat2"),
                replace(scope, preprocessing=digest(b"new camera")), replace(scope, registration_key=pub)):
        with pytest.raises(ValueError):
            Controller(policy, actor, MockWriter(obs), book, panel=panel, support=cert, scope=bad)
    with pytest.raises(ValueError):
        Controller(policy, actor, MockWriter(obs), book, panel=panel,
                   support=replace(cert, signature=bytes(64)), scope=scope)
    with Journal(tmp_path/"none", policy.identity) as log:
        rejected = Controller(policy, actor, MockWriter(obs), log, panel=panel).step(obs)
        assert rejected["veto"].count("unqualified_interior") == 2
    result = Controller(policy, actor, MockWriter(obs), book, panel=panel,
                        support=cert, scope=scope).step(obs)
    assert result["veto"].count("unqualified_interior") == 1
    assert actor.calls[-1] == (START, boundary.localize(obs).goal(a))
    assert result["goal"] == actor.calls[-1][1].hex()


def test_changed_acknowledged_exposure(obs, book):
    actor, writer = Actor(), MockWriter(obs)
    ctl = Controller(Policy(), actor, writer, book, budget=2)
    first = ctl.step(obs)
    # A changed fresh image must not trigger re-localization on a continuation.
    obs.workspace[:] = 0
    # MockWriter retained a reference, so that mutation must also fail next-key validation.
    with pytest.raises(ValueError, match="Stale"):
        ctl.step(writer.obs)
    assert ctl.closed and first["skill"] == "GRASP" and len(actor.calls) == writer.calls == 1


def test_continue_exhaust_and_replay(obs, book):
    actor, writer = Actor(), MockWriter(obs)
    ctl = Controller(Policy(), actor, writer, book, budget=2)
    first = ctl.step(obs)
    second = ctl.step(writer.obs)
    assert first["goal"] == second["goal"] and [c[0] for c in actor.calls] == [START, CONTINUE]
    assert ctl.step(writer.obs)["skill"] == "STOP"
    records = check_complete(Path(book.file.name), Policy.identity, book.head)
    assert len(records) == 7 and records[0]["data"]["estimates"][0]["forecast"] == {"q": [1., 0.]}
    assert writer.calls == 2
    with pytest.raises(ValueError, match="closed"):
        ctl.step(writer.obs)


@pytest.mark.parametrize("mode", ["lost", "stale", "wrong_proposal", "target", "measurement"])
def test_wrong_ack_is_terminal(obs, book, mode):
    actor, writer = Actor(), MockWriter(obs)

    def faulty(*args):
        r = writer(*args)
        if mode == "lost":
            return None
        if mode == "stale":
            return replace(r, tick=r.tick-1)
        if mode == "wrong_proposal":
            return replace(r, proposal=digest(b"old"))
        if mode == "target":
            return replace(r, readback=bytes(36))
        return replace(r, observed=replace(r.observed, previous=np.zeros(9, np.float32)))

    ctl = Controller(Policy(), actor, faulty, book)
    with pytest.raises(ValueError):
        ctl.step(obs)
    assert ctl.closed and not sum(ctl.ledger.issued) and writer.calls == 1
    with pytest.raises(ValueError):
        ctl.step(obs)
    assert len(actor.calls) == 1


@pytest.mark.parametrize("mode", ["height", "identity", "wire", "abort", "extra", "missing"])
def test_no_fallback_or_unauthorized_write(obs, book, monkeypatch, mode):
    actor, writer = Actor(), MockWriter(obs)
    ctl = Controller(Policy(), actor, writer, book)
    if mode == "height":
        original = dispatch._wire

        def corrupt(o, option, goal, pixel, m):
            x = np.frombuffer(goal, "<f4").copy()
            x[2] = .017
            return original(o, option, x.tobytes(), pixel, m)

        monkeypatch.setattr(dispatch, "_wire", corrupt)
    elif mode == "wire":
        monkeypatch.setattr(actor, "predict", lambda *args: (np.zeros(WIDTH, np.float32), digest(b"other")))
    elif mode == "identity":
        actor.identity = digest(b"substitution")
    elif mode == "abort":
        actor.event = 2
    elif mode == "extra":
        obs = dict(observation=obs, stage=0, condition="hidden", grade=True)
    else:
        obs.workspace[:] = 0
    if mode in ("abort", "missing"):
        result = ctl.step(obs)
        assert result["skill"] == ("ABSTAIN" if mode == "missing" else "GRASP")
    else:
        with pytest.raises(ValueError):
            ctl.step(obs)
    assert writer.calls == 0 and ctl.closed and len(actor.calls) <= 1


def test_abandoned_memory_is_not_cold_entry():
    grasp, carry = Option("GRASP", PANEL[0]), Option("CARRY")
    first = Ledger(3).accepted(grasp, False, False)
    switched = first.accepted(carry, False, False)
    assert switched.veto(replace(grasp, resume=True), True) == "abandoned"
    assert switched.veto(grasp, True) == "already_used"
    assert switched.veto(Option("PLACE"), False) == "stale_entry"
    assert Ledger(3).veto(replace(carry, resume=True), True) == "abandoned"


@pytest.mark.parametrize("kind", ["decision", "proposal"])
def test_no_motion_without_durable_ack(obs, book, monkeypatch, kind):
    actor, writer = Actor(), MockWriter(obs)
    original = book.append

    def lost_ack(event, tick, payload):
        head = original(event, tick, payload)
        return digest(b"wrong acknowledgement") if event == kind else head

    monkeypatch.setattr(book, "append", lost_ack)
    ctl = Controller(Policy(), actor, writer, book)
    with pytest.raises(ValueError, match="Unacknowledged"):
        ctl.step(obs)
    assert writer.calls == 0 and len(actor.calls) == int(kind == "proposal")
    with pytest.raises(ValueError):
        check_complete(Path(book.file.name), Policy.identity, book.head)


def test_finish_requires_fresh_view_and_never_restarts(obs, book):
    actor, writer = Actor(), MockWriter(obs)
    actor.event = 1

    def cached(*args):
        receipt = writer(*args)
        writer.obs = replace(receipt.observed, exposure=0)
        return replace(receipt, observed=writer.obs)

    ctl = Controller(Policy(), actor, cached, book)
    ctl.step(obs)
    with pytest.raises(ValueError, match="refresh"):
        ctl.step(writer.obs)
    assert writer.calls == 1 and ctl.closed


def test_no_relocalization_during_continuation(obs, book):
    actor, writer = Actor(), MockWriter(obs)

    def changed(*args):
        receipt = writer(*args)
        writer.obs = replace(receipt.observed, workspace=np.zeros_like(obs.workspace))
        return replace(receipt, observed=writer.obs)

    ctl = Controller(Policy(), actor, changed, book)
    first = ctl.step(obs)
    second = ctl.step(writer.obs)
    assert first["goal"] == second["goal"] and second["menu"] is None
    assert [m for m, g in actor.calls] == [START, CONTINUE]
