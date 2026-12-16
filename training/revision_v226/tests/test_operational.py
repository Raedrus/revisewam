"""Host authority, timing, projection and qualification denials on synthetic data only."""
from dataclasses import replace

import pytest
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from training.revision_v2.contracts import PickupV2
from training.revision_v22.registry import Allocation, Registry, envelope
from training.revision_v226 import qualification as q
from training.revision_v226.operational import authorize, inventory
from training.revision_v226.repair_fit import _fixture, _id, _synthetic_parent, _synthetic_sample


@pytest.fixture
def parent():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(22601)
        yield _synthetic_parent()


def _test_key(name):
    return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(_id(name)))


def _sign(auth, book):
    return replace(auth, signature=_test_key("test-allocator").sign(inventory(auth, book)))


def test_trusted_lane_cutoffs_and_actual_denominator(parent):
    auth, book, records = _fixture(parent, "pickup")
    approve = lambda a, rows: authorize("FORECAST", parent.identity(), a, book, rows)
    clone = approve(auth, records)
    assert len(clone) == 8 and clone[-1].sample is None
    assert all(r.role == "repair_fit" for r in clone)
    assert clone[0].parent == clone[1].parent
    with pytest.raises(ValueError, match="denominator"):
        approve(auth, records[:-1])
    with pytest.raises(ValueError, match="denominator"):
        approve(auth, records[:-1] + (records[0],))
    with pytest.raises(ValueError, match="Untrusted"):
        approve(replace(auth, steps=10), records)
    with pytest.raises(ValueError, match="source"):
        approve(_sign(replace(auth, deadline=80), book), records)
    with pytest.raises(ValueError, match="lane"):
        authorize("EXTEND", parent.identity(), auth, book, records)
    with pytest.raises(ValueError, match="allocation"):
        approve(replace(auth, allocator=_test_key("other").public_key().public_bytes_raw()), records)
    with pytest.raises(ValueError, match="source"):
        approve(auth, (replace(records[0], parent=_id("other")), *records[1:]))
    with pytest.raises(ValueError, match="source"):
        approve(auth, (replace(records[0], view=_id("other")), *records[1:]))
    with pytest.raises(ValueError, match="Noncausal"):
        replace(records[0], observed=records[0].executed)
    with pytest.raises(ValueError, match="role"):
        replace(records[0], role="VERIFY")
    original = clone[0].sample.prefix.pickup_key.clone()
    records[0].sample.prefix.pickup_key.zero_()
    assert torch.equal(original, clone[0].sample.prefix.pickup_key)
    with pytest.raises(ValueError, match="Altered source"):
        approve(auth, records)


def test_no_assessment_as_fit_even_with_valid_host_signature(parent):
    auth, book, records = _fixture(parent, "pickup")
    host = _test_key("test-allocator")
    # The allocator must also reject an assessment sibling across signed books.
    sibling = Allocation(_id("verify"), records[0].parent, "VERIFY", "pair", auth.cycle,
                         auth.bundle, _id("reset"))
    stamp = book.last + 1
    signature = host.sign(envelope("allocation", auth.plan, book.head, stamp, (sibling,)))
    with pytest.raises(ValueError, match="Sibling"):
        Registry(auth.allocator, auth.plan, book.head, stamp, (sibling,), signature, prior=(book,))
    # Even a signed pickup-permitted A_fit record is outside operational practice.
    replacement = replace(book.slots[records[0].slot], role="A_fit")
    book.slots = dict(book.slots) | {replacement.slot: replacement}
    auth = _sign(auth, book)
    with pytest.raises(ValueError, match="denominator"):
        authorize("FORECAST", parent.identity(), auth, book, records)


def test_strict_sensor_projections_and_bounded_commands(parent):
    pickup = _synthetic_sample("pickup", 0)
    with pytest.raises(ValueError, match="Unexecuted"):
        replace(pickup, executed=PickupV2(32, 17))
    with pytest.raises(TypeError):
        replace(pickup, fixture_id="extra")
    transition = _synthetic_sample("actor", 0)
    with pytest.raises(ValueError, match="bounded"):
        replace(transition, applied=transition.applied + .1)
    place = _synthetic_sample("placement", 0)
    with pytest.raises(ValueError, match="entry"):
        replace(place, entry_valid=False)
    with pytest.raises(ValueError, match="conditional"):
        replace(place, withdrawal=True, opening=None)
    with pytest.raises(ValueError, match="seat"):
        replace(place, seating=False)
    with pytest.raises(TypeError):
        replace(place, terminal_grade=False)
    auth, book, records = _fixture(parent, "placement", sample_factory=lambda lane, i: pickup)
    with pytest.raises(ValueError, match="Ineligible"):
        authorize("SCORE", parent.identity(), auth, book, records)


def test_matching_scope_still_requires_independent_qualification(parent):
    reference, locked = _test_key("reference"), _test_key("locked")
    scope = q.Scope("free", _id("challenge"), q.roster(()), _id("reviewer"), _id("calibration"),
                    _id("preprocessing"), parent.policy, reference.public_key().public_bytes_raw(),
                    locked.public_key().public_bytes_raw())

    def measured(lane, i):
        sample = _synthetic_sample(lane, i)
        if sample.withdrawal is True:
            return replace(sample, seating=False, optical_scope=scope.identity())
        return sample

    args = _fixture(parent, "placement", sample_factory=measured, optical_scope=scope.identity())
    with pytest.raises(ValueError, match="Missing seating"):
        authorize("EXTEND", parent.identity(), *args)
    empty = q.Certificate((), (), reference.sign(q.message(scope, "blind-rgb-reference", [])),
                          locked.sign(q.message(scope, "pre-reveal-calls", ())))
    with pytest.raises(ValueError, match="Unqualified RGB"):
        authorize("SCORE", parent.identity(), *args, qualification=(scope, empty))
    with pytest.raises(ValueError, match="Missing seating"):
        authorize("FIXTURE", parent.identity(), *args,
                  qualification=(replace(scope, family="flat2"), empty))


def test_completed_but_censored_assignment_is_charged_and_has_no_target(parent):
    from training.revision_v22.registry import Source
    from training.revision_v226.operational import Authority, Record, payload

    host = _test_key("test-allocator")
    plan, cycle, model = _id("plan"), _id("cycle"), parent.identity()
    zero = "0" * 64
    a = Allocation(_id("slot"), _id("parent"), "repair_fit", "placement", cycle, model, _id("prep"))
    book = Registry(host.public_key().public_bytes_raw(), plan, zero, 1, (a,),
                    host.sign(envelope("allocation", plan, zero, 1, (a,))))
    r = Record(a.slot, a.parent, a.role, _id("view"), 3, None, 5, None, "no_entry")
    src = Source(a.slot, "complete", 2, 6, payload(r), (r.view,), (1,))
    book.ingest(src, 7, host.sign(envelope("source", plan, book.head, 7, (src,))))
    book.freeze(book.head)
    auth = Authority(book.key, plan, cycle, model, a.lane, book.root, book.head, zero, 6, None, b"")
    (result,) = authorize("SCORE", model, _sign(auth, book), book, (r,))
    assert result.censored == "no_entry" and result.sample is None
    with pytest.raises(ValueError, match="censoring"):
        replace(r, sample=_synthetic_sample("placement", 0))
