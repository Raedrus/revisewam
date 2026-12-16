from dataclasses import asdict, replace
import numpy as np
import pytest
from training.revision_v21.events import Event
from training.revision_v22.events import SKILLS, Outcome, Scope
from training.revision_v22.contracts import PANEL, digest, serial
from training.revision_v22.qualification import Competence
from training.revision_v22.registry import Allocation, Source, envelope
from training.revision_v226 import readiness as rd
from training.revision_v226.discovery_probe import _qualification
from training.revision_v226.rehearsal import _book, _key, identity


def exits():
    return tuple(
        rd.Exit(
            identity("slot", i),
            identity("p", i),
            identity("group", i % 4),
            "valid" if i < 8 else "invalid",
            True,
            i < 8,
            False,
            1.0 if i < 8 else None,
        )
        for i in range(10)
    )


def test_reference_natural_failures_and_blackouts():
    rows = exits()
    assert rd.handoff(rows)["screened"]
    for case in (
        rows[:-1],
        rows[:-1] + (replace(rows[-1], natural=False),),
        rows[:-1] + (replace(rows[-1], optical="unknown", accepted=True),),
        tuple(replace(r, blackout_accepted=True) for r in rows),
        tuple(replace(r, error_mm=3.1) if r.accepted else r for r in rows),
    ):
        assert not rd.handoff(case)["screened"]
    with pytest.raises(ValueError):
        rd.handoff(rows + (rows[-1],))
    with pytest.raises(ValueError):
        rd.anonymous({"hidden": np.zeros(1)})
    assert rd.audit()["authorization"] is False


def test_signed_family_screen_has_no_release_authority(monkeypatch):
    policy = identity("frozen")
    s, c = _qualification(policy)
    # Disposable test credentials. No physical authority is issued.
    monkeypatch.setattr(rd, "REVIEWER", s.reviewer)
    host, cycle = _key("fake"), identity("qualification")
    ok = Event(True, 0, "synthetic")
    e = Outcome(Scope(SKILLS, True), *[ok] * 9, "s", 2, ())
    motors = tuple(
        Competence(
            identity("slot", k, n, i),
            identity("motor", k, n),
            s.family,
            policy,
            k,
            (p.x, p.z),
            e,
            "withdrawn",
            p.x,
            False,
            0,
            0,
            10,
            True,
        )
        for k in ("IO", "OI")
        for n in range(6)
        for i, p in enumerate(PANEL)
    )
    rows = exits()
    items = rows + motors
    roster = tuple(
        Allocation(
            x.slot,
            x.parent,
            *(("handoff_challenge", "hand") if type(x) is rd.Exit else ("actor_qualify", "actor")),
            cycle,
            policy,
            identity("prep", x.slot)
        )
        for x in items
    )
    b = _book(host, s.plan, roster)
    for i, x in enumerate(items):
        t = i * 4 + 2
        source = Source(
            x.slot,
            "complete",
            t,
            t + 1,
            digest(serial(asdict(x))),
            (identity("image", x.slot),),
            (int(identity(i)[:16], 16),),
        )
        b.ingest(source, t + 2, host.sign(envelope("source", b.plan, b.head, t + 2, (source,))))
    b.freeze(b.head)
    response = {k: dict.fromkeys(SKILLS, 0.001) for k in ("IO", "OI")}
    sig = host.sign(rd.statement(s.identity(), b.head, cycle, response))

    def call(r=rows, m=motors, p=c):
        return rd.screen(
            s,
            p,
            b,
            b.head,
            cycle,
            r,
            m,
            response,
            allocator=b.key,
            scope_pin=s.identity(),
            signature=sig,
        )

    assert call()["screened"] and not call()["permission"]
    with pytest.raises(ValueError):
        call(r=rows[:-1])
    with pytest.raises(ValueError):
        call(m=motors[:-1] + (replace(motors[-1], assistance=1),))
    with pytest.raises(ValueError):
        call(p=replace(c, calls=c.calls[::-1]))
    response["OI"]["PLACE"] = 10.0
    with pytest.raises(ValueError):
        call()
