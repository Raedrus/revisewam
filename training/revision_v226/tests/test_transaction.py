from dataclasses import replace

import pytest

from training.revision_v22.backend import Store
from training.revision_v22.compatibility import FIELDS
from training.revision_v22.contracts import load, serial
from training.revision_v21.forks import Score
from training.revision_v22.registry import Allocation

from training.revision_v226.rehearsal import (
    COMPONENTS, _book, _children, _fit, _key, _panel, _practice, _stream,
)
from training.revision_v226.transaction import (
    ARMS, BUDGETS, FIT_COUNT, MockRound, identity, preflight,
)


@pytest.fixture
def run(tmp_path):
    store = Store(tmp_path / "store")
    parts = {k: serial(0.) if k in COMPONENTS else serial(["synthetic", k]) for k in FIELDS}
    parts["core"] = b"rw226/synthetic-only"
    parent = store.snapshot(parts).identity
    monitor, head = _stream(tmp_path / "stream", parent, ["miss"] * 12)
    return MockRound(monitor, head, store, parent)


def test_alarm_spent_fits_and_role_denial(run):
    assert run.status == "OPEN"
    with pytest.raises(FileExistsError):
        MockRound(run.monitor, run.head, run.gate.store, run.parent)
    row = Allocation(identity("slot"), identity("practice"), "repair_fit", "pickup", "SCORE",
                     run.parent, identity("prep"))
    with pytest.raises(ValueError, match="lane"):
        run.reserve_fit(_book(_key("allocator"), run.alarm, (row,)))
    prior = next(iter(run.spent))
    with pytest.raises(ValueError, match="reuse"):
        run.reserve_fit(_book(_key("allocator"), run.alarm, (replace(row, lane="placement", parent=prior),)))
    with pytest.raises(ValueError, match="role"):
        run.reserve_fit(_book(_key("allocator"), run.alarm, (replace(row, lane="pair", role="SELECT"),)))
    book, samples = _practice(run, {"score": 0.}, set())
    assert run.practice == FIT_COUNT * (len(ARMS) - 1)
    slot = next(r.slot for r in book.slots.values() if r.cycle == "EXTEND")
    with pytest.raises(ValueError, match="Changed practice"):
        _fit(book, samples | {slot: b"forged"}, "EXTEND")
    with pytest.raises(ValueError):
        book.authorize("repair_fit", "fit", "pickup", [slot], cycle="EXTEND", expected=book.head)


def test_full_closure_and_no_unauthorized_edit(run):
    book, samples = _practice(run, {"forecast": .1}, set())
    store = run.gate.store
    children, proofs = _children(store, run.parent, book, samples)
    assert preflight(store, run.parent, children, proofs) == []
    parts = {k: store.read(key) for k, key in store.verify(children["SCORE"]).entries}
    parts["grasp"] = b"changed actor"
    children["SCORE"] = store.snapshot(parts).identity
    del proofs["DYNAMICS"]["qualification"]
    run.freeze(book, children, proofs)
    result = run.summary()
    assert result["status"] == "INSUFFICIENT" and result["active"] == run.parent
    assert len(result["reasons"]) == 2 and result["panels"] == {}
    with pytest.raises(ValueError):
        run.reserve()


def test_no_repeated_parent_pregraded_scores_or_updating_from_select(run):
    noise = {"score": 0., "forecast": .04}
    book, samples = _practice(run, noise, set())
    children, proofs = _children(run.gate.store, run.parent, book, samples)
    run.freeze(book, children, proofs)
    _panel(run, noise)
    assert run.status == "VERIFY" and run.gate.active(run.root) == run.parent
    cost = run.gate.charges(run.root)
    assert cost == run.observed + run.practice + len(ARMS) * sum(BUDGETS["SELECT"])
    with pytest.raises(ValueError, match="signature"):
        run.gate.submit(run.root, "VERIFY", "", [])
    selected = [Score(**r) for r in load(run.gate.path / "SELECT-charged.json")["rows"]]
    chosen = run.gate.replay(run.gate.manifest(run.root), "SELECT")
    reused = [replace(r, role="VERIFY", slot=identity("new", r.slot)) for r in selected
              if r.arm in ("KEEP", chosen)]
    with pytest.raises(ValueError, match="reused"):
        run.gate.reserve(run.root, "VERIFY", reused)
    pregraded = [replace(r, group=identity("other", r.group), sensor_y=True) for r in reused]
    with pytest.raises(ValueError, match="Pre-graded"):
        run.gate.reserve(run.root, "VERIFY", pregraded)
    assert run.gate.charges(run.root) == cost
    lease, slots = run.reserve()
    with pytest.raises(ValueError, match="Untrusted"):
        run.submit(lease, slots, [False] * len(slots), b"fake")
    with pytest.raises(FileExistsError):
        run.reserve()
    run.gate.interrupt(run.root)
    assert run.gate.active(run.root) == run.parent
    assert run.gate.charges(run.root) == cost + len(slots)
    with pytest.raises(ValueError, match="closed"):
        run.reserve()


def test_candidate_receipts_bind_the_signed_practice_inventory(run):
    book, samples = _practice(run, {"score": 0.}, set())
    children, proofs = _children(run.gate.store, run.parent, book, samples)
    reasons = preflight(run.gate.store, run.parent, children, proofs, source_head=identity("other"))
    assert len(reasons) == len(ARMS) - 1
    assert all("Detached practice evidence" in reason for reason in reasons)
