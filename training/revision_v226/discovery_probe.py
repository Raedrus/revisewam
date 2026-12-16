"""Synthetic EXTEND rehearsal from pre-seal through held-out reset predictions.

No task files, live credentials or historical weights. The single synthetic
family exercises qualification plumbing, not reviewer validity. Random
projections stand in for the old pickup encoder and predicted PLACE effects.
No arm is selected or promoted, regardless of its measured toy losses.
"""
from dataclasses import asdict, replace

import numpy as np
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from training.revision_v2.contracts import DEST, PickupV2, check, digest, serial
from training.revision_v21.fit_place import Evidence
from training.revision_v21.pools import Hand, Lineage, PickupPrefix
from training.revision_v21.relabel import fingerprint
from training.revision_v22 import archive, retrospect
from training.revision_v22.forecast import train_prior
from training.revision_v22.revision import tilt

from . import attribution, qualification as qa, reread, repair_fit
from .bounds import certificate


SEED = 22601
STEPS = 4
FOLDS = 4
VARIANTS = ("scene", "restricted", "shuffled", "old_detail")


def _id(*parts):
    return digest(serial(["rw226/synthetic-discovery/1", SEED, *parts]))


def _key(name):
    return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(_id("test-only", name)))


def _qualification(policy):
    """Independent deterministic test signers. These calls are synthetic symbols."""
    reference, recorder = _key("blind"), _key("calls")
    refs, calls = [], []
    for i in range(24):
        for live in (True, False):
            pixels = _id("pixels", i, live)
            answer = "s" if i % 2 == 0 else "m"
            failure = None if answer == "s" else ("escape" if i % 4 == 1 else "perch")
            refs.append(qa.Reference(_id("challenge", i), pixels, live, i if live else None,
                    i < 20 if live else None, (sorted(qa.STRATA)[i % 7],), failure, answer))
            calls.append((pixels, "m" if i % 2 else "s"))
    scope = qa.Scope("free", _id("test-plan"), qa.roster(refs), _id("test-reviewer"),
                     _id("test-calibration"), _id("test-preprocessing"), policy,
                     reference.public_key().public_bytes_raw(), recorder.public_key().public_bytes_raw())
    calls = tuple(calls)
    locked = recorder.sign(qa.message(scope, "pre-reveal-calls", calls))
    blind = reference.sign(qa.message(scope, "blind-rgb-reference", [asdict(r) for r in refs]))
    return scope, qa.Certificate(tuple(refs), calls, blind, locked)


def _panel(name, n, parent, prototype, variation):
    """Two legal commands per synthetic parent. Generate all prefix data before its future hand."""
    indices = torch.arange(n)
    owner, command = indices // 2, indices % 2
    modes = (owner + command) % 4
    subtype = ((owner // 4) % 2) * 2 - 1
    scene = torch.randn(n // 2, 12288)[owner] + .1 * subtype[:, None]
    actions = (PickupV2(0, 13), PickupV2(12, 17))
    goals = torch.tensor([[.3 + a.x * .001, .1, a.z * .001, 0., *a.normalized().tolist()]
                          for a in actions])[command]
    # Shared exogenous variation affects the two mock sensors. The model sees
    # only the legal projection, never the generator's mode or subtype.
    prior = scene[:, :4] * .04 + goals[:, -1:] * .01
    prefix = PickupPrefix(scene, goals, torch.tensor([DEST]).repeat(n, 1), prior,
                          scene[:, :64] * .1 + goals[:, -1:], scene[:, 64:128] * .1)
    measured = torch.ones(n, dtype=torch.bool)
    supported = torch.ones(n, dtype=torch.bool)
    if name == "access":
        measured[-1] = False
        supported[1:3] = False
    if name == "training":
        measured[-1] = False

    def channel(x, d):
        base = x[modes]
        scale = subtype.reshape(n, *([1] * (x.ndim - 1)))
        return (base + .04 * d[modes] * scale + .003 * torch.randn_like(base))[measured]

    hands = Hand(*(channel(x, d) for x, d in zip(prototype.triple(), variation.triple(), strict=True)))
    old = torch.full((n, 4), torch.nan)
    old[measured] = parent.place.reader(*hands.triple())
    hashes = reread.sources(prefix, hands, measured)
    role = "A_access" if name == "access" else "A_fit"
    rows = tuple(Lineage(_id(name, "slot", i), _id(name, "parent", i // 2), role, 1, 4, h)
                 for i, h in enumerate(hashes))
    return reread.Panel(rows, prefix, hands, measured, old, supported)


def _seal():
    parent = repair_fit._synthetic_parent()
    prototype, variation = (repair_fit._synthetic_hand(4) for _ in range(2))
    panels = tuple(_panel(k, n, parent, prototype, variation)
                   for k, n in (("dictionary", 64), ("training", 48), ("access", 24)))
    rows, _, codes, _ = panels[0].training()
    basis = archive.seal_coarse(rows, codes, groups=4, min_parents=2)
    fit_rows, fit_prefix, fit_codes, _ = panels[1].training()
    observed = torch.cdist(fit_codes / basis.scale, basis.original / basis.scale).argmin(-1)
    # A one-row RestrictedPrior has an ordinary categorical output over the J
    # old cells. Only this old fit panel can update the frozen coarse predictor.
    train_prior(parent.prior.requires_grad_(True), fit_prefix, fit_rows,
                (torch.zeros_like(observed), observed), STEPS, .001)
    parent = replace(parent, centers=basis.original, scale=basis.scale)
    signer = _key("old-archive")
    old = reread.OldSeal(parent.identity(), fingerprint(parent.place.reader), basis.seal,
                         reread.validate_panels(panels, 6), 6, b"")
    old = replace(old, signature=signer.sign(old.message()))
    return parent, basis, panels, old, signer.public_key().public_bytes_raw()


def _practice(parent, qualification):
    def sample(lane, i):
        row = repair_fit._synthetic_sample(lane, i)
        if row.withdrawal is True:
            return replace(row, seating=i % 8 == 0, optical_scope=qualification[0].identity())
        return row

    return repair_fit._fixture(parent, "placement", sample_factory=sample,
                               optical_scope=qualification[0].identity())


def _attest(learned, authority, qualification):
    """Recreate only the disposable test allocator from repair_fit._fixture."""
    host = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(repair_fit._id("test-allocator")))
    check(host.public_key().public_bytes_raw() == authority.allocator, "Wrong synthetic allocator")
    return host.sign(learned.export_statement(authority, qualification))


def _evidence(fitted):
    counts = fitted.report["counts"]
    return Evidence(tuple(counts["known"]), tuple(counts["positive"]))


def _summarize(test):
    def summarize(b):
        if b is None:
            return None
        return {k: b[k] for k in ("estimate", "groups", "interval")}

    return dict(assigned=test["assigned"], measured=test["measured"], supported=test["supported"],
                evaluated=test["evaluated"], lock=test["lock"], conditional=summarize(test["conditional"]),
                brier=summarize(test.get("brier")), within_command={k: summarize(v)
                for k, v in test.get("by_command", {}).items()},
                within_intent=test["continuous"]["within_intent"] if test["continuous"] else None)


@torch.no_grad()
def _no_reread(parent, score, basis, prefix, supported, views, effect, qualification):
    """Matched SCORE repair on the old support. Never receives the extra reader or paired codes."""
    qa.require_qualified(*qualification)
    score.verify()
    check(score.report["arm"] == "SCORE" and score.report["parent"] == parent.identity()
          and all(_evidence(score).qualified), "Unqualified no-reread scorer")
    prior = parent.coarse_prior(prefix)
    coarse = parent.forecast(prefix, prior)
    codes = basis.original
    encoded = tuple(v.expand(len(codes), *v.shape[1:]) for v in score.module.encode_fixture(*views))
    logits = score.module.score(codes, encoded, effect(codes))
    payoff = _evidence(score).probability(logits)[None, None, :, None].expand(1, 2, -1, -1)
    pairs = []
    for i in range(0, len(supported), 2):
        mask = supported[i:i+2][None, :, None, None].expand_as(payoff)
        result = certificate(payoff.numpy(), mask.numpy(), np.ones((1, 2)), mask.float().numpy(),
                             coarse=coarse[i:i+2][None].numpy())
        pairs.append(dict(winner=result["winner"], score=result["score"], supported=result["supported"]))
    return coarse, dict(score_model=score.seal, paired=False, coarse=archive.signature(coarse),
                        payoff=archive.signature(payoff), pairs=pairs)


@torch.no_grad()
def _cross(book, lock, old_score, extension, qualification, views, effect, *, old_only=False):
    # The same fixed effect convention depends on old code only. New coordinates
    # have no path into the baseline's predicted PLACE summary.
    summary = effect(book.pair[:, :, :4])
    if old_only:
        # This dictionary subdivides on the old coordinates alone. Its copied
        # coordinates must never be passed to the expanded response model.
        instrument = qa.require_qualified(*qualification)
        old_score.verify()
        book.verify()
        codes = book.pair[:, :, :4].reshape(-1, 4)
        encoded = tuple(v.expand(len(codes), *v.shape[1:]) for v in old_score.module.encode_fixture(*views))
        logits = old_score.module.score(codes, encoded, summary.reshape(-1, 64))
        old = _evidence(old_score).probability(logits).reshape_as(book.valid)
        q = dict(instrument=instrument, old=old)
    else:
        q = attribution.paired_payoffs(old_score.module, extension.module, book, views, summary,
               _evidence(old_score), _evidence(extension), scope=qualification[0],
               certificate_record=qualification[1])
    size = len(lock.coarse)
    comparisons = []
    for i in range(0, size, 2):
        ix = slice(i, i + 2)
        support = book.valid[None, None] & lock.supported[ix][None, :, None, None]
        prior, revised = (torch.where(support, x[ix][None], 0.).numpy()
                          for x in (lock.prior, lock.revised))
        args = support.numpy(), np.ones((1, 2)), lock.coarse[ix][None].numpy(), prior, revised
        payoff = {k: v[None, None].expand(1, 2, -1, -1).numpy() for k, v in q.items() if k != "instrument"}
        def comparison(before, after):
            result = attribution.crossed(payoff[before], payoff[after], *args)
            return dict(pair=result["pairs"][0], winners={k: v["winner"] for k, v in result["corners"].items()},
                        possible_flip=result["corners"]["C"]["possible_flip"])

        if old_only:
            comparisons.append(dict(old_detail=comparison("old", "old")))
            continue
        comparisons.append(dict(refit=comparison("old", "expanded"),
                                zeroed=comparison("old", "zero_residual"),
                                frozen_null=comparison("zero_residual", "zero_residual")))
    check(all(row["old_detail" if old_only else "frozen_null"]["pair"].get("interaction", 0.) == 0.
              for row in comparisons),
          "Identical payoffs generated a spurious interaction")
    return dict(instrument=q["instrument"], response=archive.signature(
        *(v for k, v in q.items() if k != "instrument")), assignments=len(comparisons), comparisons=comparisons)


def _run(report):
    parent, basis, panels, old, key = _seal()
    dictionary, train, access = panels
    report["old_archive"] = old.verify(key, parent, basis, panels)
    report["old_parent"] = parent.identity()
    views = (torch.rand(1, 3, 128, 192), torch.randn(1, 16, 24, 384))
    effect = torch.nn.Linear(4, 64).eval().requires_grad_(False)
    qualification = _qualification(parent.policy)
    report["synthetic_qualification"] = qa.require_qualified(*qualification)
    cohort = _practice(parent, qualification)
    score, extended = (repair_fit.fit(k, parent, *cohort, qualification=qualification)
                       for k in ("SCORE", "EXTEND"))
    # Lock the old-only comparison before the hand export exists.
    coarse, report["no_reread"] = _no_reread(parent, score, basis, access.prefix, access.supported,
                                             views, effect, qualification)
    baseline_seal = digest(serial(report["no_reread"]))
    attestation = _attest(extended, cohort[0], qualification)
    export = reread.transfer(extended, parent, *cohort, qualification, old, key, basis, panels, attestation)
    report["transfer"] = dict(score=score.seal, extension=extended.seal, receipt=export.receipt,
        reader=export.reader_seal, placement_head=cohort[0].head, counts=extended.report["counts"],
        role=extended.report["role"], attestation=digest(attestation),
        components=sorted(dict(export.reader.named_children())))
    paired = tuple(reread.read_fit(panel, i, old, key, export)
                   for i, panel in enumerate((dictionary, train)))
    ledgers = tuple(x.ledger for x in paired)
    rows, _, previous, use = dictionary.training()
    base = archive.coarse_only(basis, rows, previous)
    zero = archive.refine(basis, rows, torch.cat((previous, torch.zeros_like(previous)), dim=1))
    check(not zero.valid[:, 1].any() and torch.equal(base.pair[:, 0], zero.pair[:, 0, :4]),
          "Unsupported extra information acquired mass")
    refined = archive.refine(basis, rows, paired[0].codes[use])
    report["support"] = dict(coarse=base.seal, paired=refined.seal, valid=refined.valid.tolist(),
                             constant_extra_cells=int(zero.valid[:, 1].sum()))
    if not refined.valid[:, 1].any():
        raise ValueError("No supported extra cells")
    fit_rows, fit_prefix, _, _ = train.training()
    permutation = retrospect.permute(fit_rows, fit_prefix)
    check(all(fit_rows[i].parent != fit_rows[j].parent for i, j in enumerate(permutation))
          and torch.equal(fit_prefix.command(), fit_prefix.command()[permutation]), "Invalid shuffle")
    report["shuffle"] = dict(moved=len(permutation), permutation=digest(serial(permutation)))
    updates = {k: reread.refit(k, basis, dictionary, train, paired, receipt=export.receipt,
                               seed=SEED, steps=STEPS, folds=FOLDS)
               for k in VARIANTS}
    check(all(updates[k].dictionary.seal == refined.seal for k in VARIANTS[:3]),
          "Forecast controls changed dictionary")
    report["frozen_coarse_prior"] = fingerprint(parent.prior)
    locks = {k: update.predict(access.rows, access.prefix, coarse, access.supported, issued=100)
             for k, update in updates.items()}
    for lock in locks.values():
        check(torch.equal(lock.prior, tilt(lock.prior, torch.zeros_like(lock.prior)))
              and torch.equal(lock.prior[~lock.supported], lock.revised[~lock.supported]),
              "Nonzero null or unsupported forecast")
    report["forecasts"] = {k: dict(bundle=v.key, prior=fingerprint(v.prior),
                            residual=fingerprint(v.residual), dictionary=v.dictionary.seal,
                            fold_parents=len(v.folds)) for k, v in updates.items()}
    report["crossed"] = {k: _cross(updates[k].dictionary, locks[k], score, extended,
                          qualification, views, effect, old_only=k == "old_detail")
                          for k in ("scene", "old_detail")}
    locked_cross = digest(serial(report["crossed"]))
    tests, access_ledger, identity = reread.reveal(locks, updates, access, old, key, export, revealed=101)
    report["old_detail_control"] = identity
    report["old_detail_control"]["same_conditional_gain"] = (
        tests["scene"]["conditional"] == tests["old_detail"]["conditional"])
    report["access"] = {k: _summarize(v) for k, v in tests.items()}
    report["reread"] = [dict(assigned=len(p.rows), measured=int(p.measured.sum()), ledger=ledger)
                        for p, ledger in zip(panels, (*ledgers, access_ledger), strict=True)]
    check(locked_cross == digest(serial(report["crossed"]))
          and baseline_seal == digest(serial(report["no_reread"]))
          and archive.signature(coarse) == report["no_reread"]["coarse"]
          and old.verify(key, parent, basis, panels) == report["old_archive"], "Changed locked evidence")
    report["chain"] = digest(serial([baseline_seal, export.receipt, report["reread"], report["forecasts"],
                                     locked_cross, report["access"]]))


def audit():
    report = dict(schema="rw226/synthetic-reread/1", synthetic_only=True, seed=SEED, steps=STEPS,
                  folds=FOLDS, point="reset", operational_starts=0, historical_fits=0,
                  seating_authority=False, behavioral_evidence=False, c1_ready=False,
                  rq1="NOT RUN", promotion=False,
                  scope="Artificial sensor records and a test-only qualification. No execution or task gain.")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        try:
            _run(report)
        except ValueError as exc:
            # A fixed seed and finite cohort. Never retry a failed support gate.
            if str(exc) not in {"No supported extra cells", "Insufficient coarse coverage",
                                "Sparse dictionary", "Insufficient independent parents",
                                "No supported conditional contrast", "Cannot shuffle without siblings"}:
                raise
            report.update(status="INSUFFICIENT", reason=str(exc))
        else:
            report["status"] = "SOFTWARE_EXERCISED"
    return report
