import numpy as np
import pytest
from training.revision_v226.probes import design, Rule, audit, PickupV2


def test_information_consensus_and_exclusion():
    r = audit()
    assert r["informative"]["probabilities"] == pytest.approx([0.95, 0.05, 0.0])
    assert r["unanimous"]["probabilities"] == [0, 0, 0]
    assert "probabilities" not in r["sparse"]


def test_direct_bayes_calculation():
    rule = Rule(2, 0.02, 0.0, 0.0)
    menu = tuple(PickupV2(x, 13) for x in (-12, 0, 12))
    q = np.array([[0.9, 0.3, 0.4], [0.5, 0.8, 0.4], [0.1, 0.6, 0.7]])

    def compute(v):
        return design(menu, v, np.ones_like(v, dtype=bool), rule)

    z = compute(q)
    for i, pr in enumerate(q.T):
        expected = 0.0
        for y in [pr, 1 - pr]:
            expected += y.mean() * (y / y.sum() @ q).max()
        assert z["information"][i] == pytest.approx(expected - q.mean(0).max())
    assert compute(q[::-1])["probabilities"] == z["probabilities"]
    with pytest.raises(ValueError):
        compute(q * 3.0)
    with pytest.raises(ValueError):
        design(menu[::-1], q, q > 0.0, rule)


def test_post_alarm_paid_attempts(tmp_path):
    from dataclasses import replace
    from training.revision_v226.rehearsal import _key, _stream, _book, identity
    from training.revision_v226.probes import allocation_plan, reserve
    from training.revision_v22.registry import Allocation, Source, envelope

    host = _key("allocator")
    model = identity("model")
    menu = tuple(PickupV2(x, 13) for x in (-12, 0, 12))
    rule = Rule(2, 0.05, 0.1, 0.001)
    committee = [[0.99, 0.1, 0.8], [0.01, 0.9, 0.8]]
    mask = [[True, True, False]] * 2

    def run(label, sequence):
        mon, head = _stream(tmp_path / label, model, sequence)
        plan = allocation_plan(mon, head, rule, 22, menu)
        rows = tuple(
            Allocation(
                identity("s", i),
                identity("p", i),
                "repair_fit",
                "pickup",
                head,
                model,
                identity("prep", i),
            )
            for i in range(2)
        )
        bank = _book(host, plan, rows)

        def req(i=0, prior=(), seed=22, gap=True, book=bank):
            return reserve(
                mon,
                head,
                book,
                rows[i].slot,
                menu,
                committee,
                mask,
                rule,
                prior=prior,
                seed=seed,
                coverage_gap=gap,
            )

        return req, bank, rows

    quiet, _, _ = run("quiet", ["ok"] * 8)
    with pytest.raises(ValueError):
        quiet()
    stop, _, _ = run("stop", ["miss"] * 8)
    withheld = stop(gap=False)
    assert withheld["status"] == "KEEP" and withheld["selected"] is None
    with pytest.raises(ValueError):
        stop()
    req, b, r = run("alarm", ["miss"] * 8)
    with pytest.raises(ValueError):
        req(seed=21)
    with pytest.raises(ValueError):
        req(i=1)
    with pytest.raises(ValueError):
        req(book=_book(host, b.plan, (replace(r[0], preparation=identity("match", 0)), r[1])))
    first = req()
    assert first["selected"] in (0, 1)
    with pytest.raises(ValueError):
        req()
    with pytest.raises(ValueError):
        req(1, (first,))
    src = Source(r[0].slot, "interrupted", 2, 3, identity("interrupted"), (), ())
    b.ingest(src, 4, host.sign(envelope("source", b.plan, b.head, 4, (src,))))
    with pytest.raises(ValueError):
        req(1, (dict(first, selected=2),))
    last = req(1, (first,))
    assert last["prior_sources"] == b.head and last["number"] == 1
    with pytest.raises(ValueError):
        req(0, (first, last))
