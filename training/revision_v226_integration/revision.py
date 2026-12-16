"""Non-promoting I-01 integration fixture. Artificial task packets and test keys only.

A scripted discrepancy starts a real signed monitor. All fits reference one
pre-alarm parent. Operational training records retain their actual lanes.
No new-B role, robot task, oracle score, real credential or deployment exists.
"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

from training.revision_v2.contracts import PickupV2, check, serial, digest
from training.revision_v21.relabel import fingerprint
from training.revision_v22 import archive, retrospect
from training.revision_v22.compatibility import roots, closure
from training.revision_v22.decision import Option
from training.revision_v22.registry import Allocation, Source, Registry, envelope
from training.revision_v226 import discovery_probe as d, operational as op, repair_fit as fit
from training.revision_v226 import qualification, reread, rehearsal, transaction
from .scope import isolated_rng, plan
from .fixture import convert
from .admission import stage
from .leverage import extremes, leverage, verdict
from .tree import exercise, software_leaf, terminal, Candidate
from .learning import sample
from .belief import Stream
from .stream_probe import artificial
from .diagnosis import verify


def key(*items):
    return digest(serial(["i01/test-only", *items]))


def _before():
    # Reuse exactly the synthetic pre-shift hand tensors. A new software
    # snapshot gets its own identity before opening any placement evidence.
    prior, basis, panels, old, pk = d._seal()
    old.verify(pk, prior, basis, panels)
    parent = replace(prior, place=convert(prior.place))
    signer = d._key("i01-old")
    snapshot = replace(old, parent=parent.identity(), signature=b"")
    snapshot = replace(snapshot, signature=signer.sign(snapshot.message()))
    public = signer.public_key().public_bytes_raw()
    snapshot.verify(public, parent, basis, panels)
    return parent, basis, panels, snapshot, public


def cohorts(parent, alarm, host, certificate, spent):
    """Single allocator and one signed roster. All practice is after the alarm.

    Eight assigned packets per lane, one interrupted in each. Three placement
    hypotheses share exactly the same evidence. Only generation uses test IDs.
    """
    cycle = key("practice", alarm)
    bundle = parent.identity()
    rows = []
    for lane in ("placement", "pickup", "actor"):
        for i in range(8):
            rows.append(
                Allocation(
                    key(cycle, lane, i),
                    key(cycle, "parent", lane, max(0, i - 1)),
                    "repair_fit",
                    lane,
                    cycle,
                    bundle,
                    key(cycle, "prep", lane, i),
                )
            )
    rows = tuple(rows)
    check(
        set(spent).isdisjoint(k for a in rows for k in (a.slot, a.parent, a.preparation)),
        "Reused monitoring or archive draw",
    )
    previous = "0" * 64
    stamp = 1000
    book = Registry(
        host.public_key().public_bytes_raw(),
        alarm,
        previous,
        stamp,
        rows,
        host.sign(envelope("allocation", alarm, previous, stamp, rows)),
    )
    records = {k: [] for k in op.PROJECTIONS}
    for j, a in enumerate(rows):
        lane, i = a.lane, j % 8
        tick = stamp + 10 * (j + 1)
        x = fit._synthetic_sample(lane, i) if i != 7 else None
        if lane == "placement" and x is not None and x.withdrawal is True:
            x = replace(x, seating=(i == 0), optical_scope=certificate)
        view = key("view", a.slot) if x is not None else None
        record = op.Record(
            a.slot,
            a.parent,
            a.role,
            view,
            tick + 1,
            tick + 2 if x else None,
            tick + 4 if x else None,
            x,
        )
        src = Source(
            a.slot,
            "complete" if x else "interrupted",
            tick,
            tick + 5,
            op.payload(record),
            (view,) if x else (),
            (int(view[:16], 16),) if x else (),
        )
        book.ingest(
            src, tick + 6, host.sign(envelope("source", alarm, book.head, tick + 6, (src,)))
        )
        records[lane].append(record)
    book.freeze(book.head)
    result = {}
    for lane in records:
        auth = op.Authority(
            book.key,
            alarm,
            cycle,
            bundle,
            lane,
            book.root,
            book.head,
            previous,
            1300,
            certificate if lane == "placement" else None,
            b"",
        )
        auth = replace(auth, signature=host.sign(op.inventory(auth, book)))
        result[lane] = (auth, book, tuple(records[lane]))
    return result


def assess_fits(parent, fits):
    check(set(fits) == set(op.LANES), "Cannot drop a repair arm")
    result = {}
    for name, child in fits.items():
        child.verify()
        r = child.report
        check(
            (r["arm"], r["role"], r["lane"], r["parent"])
            == (name, "repair_fit", op.LANES[name], parent.identity())
            and r["changed_parameters"] > 0
            and r["used"] <= r["charged"],
            "Invalid child lineage",
        )
        if name in ("SCORE", "FIXTURE"):
            check(
                fingerprint(child.module.reader) == fingerprint(parent.place.reader), "Reader drift"
            )
        if name == "SCORE":
            check(
                fingerprint(child.module.fixture) == fingerprint(parent.place.fixture), "Slot drift"
            )
        if name == "FIXTURE":
            check(
                fingerprint(child.module.fixture) != fingerprint(parent.place.fixture),
                "Empty fixture fit",
            )
        if name == "EXTEND":
            check(
                fingerprint(child.module.base) == fingerprint(parent.place), "Changed nested core"
            )
        changed = roots("C1", name)
        result[name] = dict(
            report=r,
            receipt=child.report_seal,
            writable=sorted(changed),
            invalidated=sorted(closure(changed) - set(changed)),
        )
    check(
        len({r["report"]["charged"] for r in result.values()}) == 1
        and len(
            {digest(serial(result[k]["report"]["sources"])) for k in ("SCORE", "FIXTURE", "EXTEND")}
        )
        == 1,
        "Unequal budget or unequal placement sources",
    )
    return result


@torch.no_grad()
def _trees(model, leaf, extended, qual, update, lock, views, effect, access):
    """Actual learned refinement weights × common conditional factors.

    Synthetic held-out decisions use the factual prefix only. Each terminal
    receives one distribution of holds. No action identifier reaches Q.
    """
    qualification.require_qualified(*qual)
    extended.verify()
    lock.verify()
    check(
        lock.bundle == update.identity()
        and lock.cohort == retrospect.identity(access.rows)
        and extended.report["arm"] == "EXTEND"
        and all(d._evidence(extended).qualified),
        "Ineligible expansion",
    )
    module = extended.module
    dictionary = update.dictionary
    dictionary.verify()
    x = dictionary.pair
    j, k, _ = x.shape
    c = x.reshape(j * k, 8)
    encoded = module.base.encode_fixture(*views)
    v = tuple(t.expand(j * k, *t.shape[1:]) for t in encoded)
    summary = effect(c[:, :4].contiguous())
    q = module.response(c, v, summary).sigmoid().reshape(j, k, 3)
    prior = module.base.score(c[:, :4].contiguous(), v, summary).sigmoid().reshape(j, k, 3)
    # The same task observation is shared by both candidates. The pickup
    # forecast never receives this fixture context or the posterior sensor hand.
    historical = sample(len(access.rows) // 2, 33901, offset=20000).past.sensors[::2]
    actions = (Option("GRASP", PickupV2(0, 13)), Option("GRASP", PickupV2(12, 17)))
    lo, hi = extremes(q, dictionary.valid)
    hold_scores = []
    limits = []
    for index in range(0, len(access.rows), 2):
        past = Stream(historical[index // 2 : index // 2 + 1], encoded[1][:, None].expand(1, 4, -1))
        s = model.observe(past)
        entry = {}
        for name, payoffs, weights in (
            ("old_prior", prior, lock.prior),
            ("old_revised", prior, lock.revised),
            ("expanded_prior", q, lock.prior),
            ("expanded_revised", q, lock.revised),
            ("lower", q, lo.expand_as(lock.revised)),
            ("upper", q, hi.expand_as(lock.revised)),
        ):
            candidates = []
            for n, opt in enumerate(actions):
                i = index + n
                coords = access.prefix.localized_intent[i, -2:]
                check(
                    torch.equal(coords, coords.new_tensor(opt.intent.normalized())),
                    "Goal-to-forecast mismatch",
                )
                prospect = terminal(lock.coarse[i], weights[i], dictionary.valid, payoffs)
                candidates.append(
                    Candidate(opt, access.prefix.lift_summary[i], prospect, bool(lock.supported[i]))
                )
            test = exercise(model, s, tuple(candidates), 1110, leaf, qualification=qual)
            entry[name] = dict(
                winner=test["index"],
                values=test["values"],
                transition=test["root"],
                tree=key(test["forecasts"]),
            )
        check(len({row["transition"] for row in entry.values()}) == 1, "Different action branches")
        limits.append(
            leverage(
                actions,
                *[
                    entry[key]["values"]
                    for key in ("lower", "upper", "expanded_prior", "expanded_revised")
                ]
            )
        )
        hold_scores.append(entry)
    return dict(
        held=len(hold_scores),
        multiple=sum(t["legal"] > 1 for t in limits),
        possible=sum(t["feasible"] is True for t in limits),
        bounds=limits,
        terminal=archive.signature(q, prior),
        cases=hold_scores,
        changed_by_refinement=sum(
            z["expanded_prior"]["winner"] != z["expanded_revised"]["winner"] for z in hold_scores
        ),
        eligible_physical_decisions=0,
        qualification="disposable software fixture",
        independent_outcomes=False,
    )


def _run(model, leaf, log, path):
    parent, basis, panels, old, pk = _before()
    dictionary, train, access = panels
    original = parent.identity()
    log.update(
        parent=original,
        old=old.verify(pk, parent, basis, panels),
        belief=fingerprint(model),
        leaf=leaf.receipt,
    )
    # Explicit fault injection, never a measured autonomous discovery.
    mon, head = rehearsal._stream(path, original, ["miss"] * 16)
    status = mon.inspect(head)
    phase, _ = transaction.eligible(status, rehearsal.EXPOSURE_FLOOR)
    log["monitor"] = dict(
        alarm=status["alarm"],
        charged=status["charged"],
        status=phase,
        head=head,
        empirical=True,
        scripted_fixture=True,
    )
    check(phase == "OPEN" and status["alarm"], "No eligible alarm")
    alarm = key(mon.root, head, original, fingerprint(model), leaf.receipt)
    host = rehearsal._key("allocator")
    check(
        host.public_key().public_bytes_raw().hex() == mon._spec()["allocator"],
        "Untrusted allocation",
    )
    views = (torch.rand(1, 3, 128, 192), torch.randn(1, 16, 24, 384))
    effect = torch.nn.Linear(4, 64).eval().requires_grad_(False)
    qual = d._qualification(parent.policy)
    spent = set(status["spent"]) | {r.parent for panel in panels for r in panel.rows}
    books = cohorts(parent, alarm, host, qual[0].identity(), spent)
    candidates = {
        name: fit.fit(
            name, parent, *books[lane], qualification=qual if lane == "placement" else None
        )
        for name, lane in op.LANES.items()
    }
    log["fits"] = assess_fits(parent, candidates)
    log["charged_practice"] = sum(len(rows) for _, _, rows in books.values())
    score, extra = candidates["SCORE"], candidates["EXTEND"]
    coarse, log["no_reread"] = d._no_reread(
        parent, score, basis, access.prefix, access.supported, views, effect, qual
    )
    fixed = key(log["no_reread"])
    auth, book, records = books["placement"]
    sig = host.sign(extra.export_statement(auth, qual))
    export = reread.transfer(extra, parent, auth, book, records, qual, old, pk, basis, panels, sig)
    log["hand_export"] = dict(
        seal=export.reader_seal,
        receipt=export.receipt,
        modules=sorted(dict(export.reader.named_children())),
        test_only=True,
    )
    reads = tuple(reread.read_fit(p, i, old, pk, export) for i, p in enumerate((dictionary, train)))
    updates = {
        name: reread.refit(
            name,
            basis,
            dictionary,
            train,
            reads,
            receipt=export.receipt,
            seed=d.SEED,
            steps=d.STEPS,
            folds=d.FOLDS,
        )
        for name in d.VARIANTS
    }
    check(
        len({updates[k].dictionary.seal for k in ("scene", "restricted", "shuffled")}) == 1,
        "Changed representative support",
    )
    # Eligibility is sealed before A-access disclosure. No challenge signal can
    # open an operational update or alter calibration.
    gate = stage(parent, alarm, candidates, updates["scene"], export)
    check(
        gate["status"] == "INSUFFICIENT" and gate["active"] == original,
        "Missing dependent rebuilds admitted",
    )
    log.update(admission=gate, disposition=gate["disposition"], active=gate["active"])
    locks = {
        k: u.predict(access.rows, access.prefix, coarse, access.supported, issued=1400)
        for k, u in updates.items()
    }
    log["locks"] = {k: v.checksum for k, v in locks.items()}
    log["crossed"] = {
        k: d._cross(
            updates[k].dictionary,
            locks[k],
            score,
            extra,
            qual,
            views,
            effect,
            old_only=k == "old_detail",
        )
        for k in ("scene", "old_detail")
    }
    log["integrated"] = _trees(
        model, leaf, extra, qual, updates["scene"], locks["scene"], views, effect, access
    )
    locked = key(log["integrated"], log["crossed"], log["locks"])
    tests, observed, old_only = reread.reveal(
        locks, updates, access, old, pk, export, revealed=1401
    )
    log["access"] = {k: d._summarize(v) for k, v in tests.items()}
    log["old_detail"] = dict(
        **old_only, same_gain=tests["scene"]["conditional"] == tests["old_detail"]["conditional"]
    )
    log["read_ledger"] = [reads[0].ledger, reads[1].ledger, observed]
    log["pre_reveal"] = locked
    check(
        locked == key(log["integrated"], log["crossed"], log["locks"])
        and fixed == key(log["no_reread"])
        and parent.identity() == original
        and fingerprint(model) == log["belief"],
        "Modified forecast, baseline or parent after reveal",
    )
    log["discovery_check"] = verdict(log["old_detail"], log["access"], log["integrated"])
    log["status"] = "EXERCISED"


def audit():
    verify()
    plan()
    m = artificial()
    leaf = software_leaf(m)
    log = dict(
        scope="I-01 synthetic operational integration with a scripted alarm. No controlled new B or physical arm.",
        physical_starts=0,
        operational_data_fits=0,
        deployment=False,
        discovery_credit=False,
        selection="NOT RUN",
        verification="NOT RUN",
        eligible=False,
        blockers=[
            "No family-specific instrument or retention proof",
            "Incomplete physical calibration and dependency rebuilds",
            "No blind paired SELECT or VERIFY observations",
        ],
        real_rq3="NOT RUN",
    )
    with TemporaryDirectory(prefix="i01-operations-") as tmp, isolated_rng(22601):
        try:
            _run(m, leaf, log, Path(tmp) / "monitor")
        except ValueError as exc:
            if str(exc) not in {
                "No supported extra cells",
                "Insufficient coarse coverage",
                "Sparse dictionary",
                "Insufficient independent parents",
                "No supported conditional contrast",
                "Cannot shuffle without siblings",
            }:
                raise
            log.update(
                status="INSUFFICIENT", reason=str(exc), active=log.get("parent"), disposition="KEEP"
            )
    return log
