"""Adversarial checks of source, model, role, transfer and held-target chronology."""
from dataclasses import replace
import json

import pytest
import torch

from training.revision_v21.relabel import HandExport
from training.revision_v226 import discovery_probe as probe
from training.revision_v226 import qualification as qa, repair_fit, reread


@pytest.fixture
def prepared():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(probe.SEED)
        parent, basis, panels, old, key = probe._seal()
        qualification = probe._qualification(parent.policy)
        cohort = probe._practice(parent, qualification)
        learned = repair_fit.fit("EXTEND", parent, *cohort, qualification=qualification)
        args = parent, *cohort, qualification, old, key, basis, panels, probe._attest(
            learned, cohort[0], qualification)
        export = reread.transfer(learned, *args)
        yield parent, basis, panels, old, key, export, learned, args


def test_synthetic_access_fixed_seed_and_nonpromotion():
    before = torch.random.get_rng_state().clone()
    report = json.loads(json.dumps(probe.audit(), allow_nan=False))
    assert torch.equal(before, torch.random.get_rng_state())
    assert report["status"] == "SOFTWARE_EXERCISED" and report["seed"] == 22601
    assert not report["promotion"] and not report["behavioral_evidence"] and not report["c1_ready"]
    assert not report["seating_authority"] and report["rq1"] == "NOT RUN"
    assert report["transfer"]["components"] == ["core", "extra"]
    assert report["transfer"]["counts"]["trainable"] == [True, True, True]
    assert report["transfer"]["role"] == "repair_fit"
    assert len(report["chain"]) == 64 and report["support"]["constant_extra_cells"] == 0
    assert report["shuffle"]["moved"] == 47
    assert report["no_reread"]["score_model"] == report["transfer"]["score"]
    assert not report["no_reread"]["paired"] and len(report["no_reread"]["pairs"]) == 12
    assert report["old_detail_control"] == dict(eligible=21, matching_labels=21,
                                                 same_conditional_gain=True)
    for key, data in report["access"].items():
        assert (data["assigned"], data["measured"], data["supported"], data["evaluated"]) == (24, 23, 22, 21)
        assert len(data["within_command"]) == 2 and report["forecasts"][key]["fold_parents"] == 24
    scene = report["crossed"]["scene"]["comparisons"]
    assert len(scene) == 12
    assert sum(c["refit"]["pair"]["status"] == "unidentified" for c in scene) == 2
    assert all(c["frozen_null"]["pair"].get("interaction", 0.) == 0 for c in scene)


def test_preseal_role_and_record_tampering(prepared):
    parent, basis, panels, old, key, *_ = prepared
    dictionary, train, access = panels
    with pytest.raises(ValueError, match="signature|Untrusted"):
        old.verify(probe._key("other").public_key().public_bytes_raw(), parent, basis, panels)
    with pytest.raises(ValueError, match="role"):
        old.verify(key, parent, basis, (dictionary, access, train))
    rows = (replace(train.rows[0], parent=dictionary.rows[0].parent), *train.rows[1:])
    with pytest.raises(ValueError, match="sibling"):
        old.verify(key, parent, basis, (dictionary, replace(train, rows=rows), access))
    train.hand.patch[0].zero_()
    with pytest.raises(ValueError, match="source substitution"):
        old.verify(key, parent, basis, panels)


def test_transfer_denies_changed_qualification_export_and_fit(prepared):
    parent, basis, panels, old, key, export, learned, args = prepared
    assert type(export.reader) is HandExport
    assert set(dict(export.reader.named_children())) == {"core", "extra"}
    scope, cert = args[4]
    bad = replace(cert, calls=cert.calls[::-1])
    with pytest.raises(ValueError):
        qa.require_qualified(scope, bad)
    with pytest.raises(ValueError):
        reread.transfer(learned, *args[:4], (scope, bad), *args[5:])
    with pytest.raises(ValueError, match="receipt"):
        reread.transfer(replace(learned, report=learned.report | {"head": probe._id("other")}), *args)
    with pytest.raises(ValueError, match="export"):
        reread.read_fit(panels[0], 0, old, key, replace(export, receipt=probe._id("different")))
    next(export.reader.extra.parameters()).add_(1.)
    with pytest.raises(ValueError, match="export"):
        reread.read_fit(panels[0], 0, old, key, export)


def test_reread_never_imputes_or_accepts_substituted_targets(prepared):
    _, basis, panels, old, key, export, *_ = prepared
    d, t, access = panels
    with pytest.raises(ValueError, match="early access"):
        reread.read_fit(access, 2, old, key, export)
    paired = tuple(reread.read_fit(p, i, old, key, export) for i, p in enumerate((d, t)))
    assert torch.equal(paired[1].codes[t.measured, :4], t.old[t.measured])
    assert paired[1].codes[~t.measured].isnan().all()
    paired[1].codes[0, 4:] *= -1
    with pytest.raises(ValueError, match="Changed reread"):
        reread.refit("scene", basis, d, t, paired, receipt=export.receipt,
                     seed=probe.SEED, steps=probe.STEPS, folds=probe.FOLDS)


def test_all_predictions_must_precede_held_reveal(prepared):
    parent, basis, panels, old, key, export, *_ = prepared
    d, t, access = panels
    paired = tuple(reread.read_fit(p, i, old, key, export) for i, p in enumerate((d, t)))
    models = {v: reread.refit(v, basis, d, t, paired, receipt=export.receipt,
              seed=probe.SEED, steps=probe.STEPS, folds=probe.FOLDS) for v in probe.VARIANTS}
    coarse = parent.coarse_prior(access.prefix)
    locks = {k: model.predict(access.rows, access.prefix, coarse, access.supported, 100)
             for k, model in models.items()}
    with pytest.raises(ValueError, match="Incomplete"):
        reread.reveal({"scene": locks["scene"]}, models, access, old, key, export, revealed=101)
    with pytest.raises(ValueError, match="mismatch"):
        reread.reveal(locks, models, access, old, key, export, revealed=100)
    locks["shuffled"].prior[0, 0, 0] += .001
    with pytest.raises(ValueError, match="after lock"):
        reread.reveal(locks, models, access, old, key, export, revealed=101)


def test_export_requires_exact_signed_fit_even_with_qualified_seat(prepared):
    parent, _, _, _, _, _, learned, args = prepared
    kwargs = dict(parent=parent, authority=args[1], book=args[2], records=args[3], qualification=args[4])
    with pytest.raises(ValueError, match="INSUFFICIENT"):
        learned.export_hand(**kwargs)
    with pytest.raises(ValueError, match="Untrusted"):
        learned.export_hand(**kwargs, attestation=b"untrusted")
    # Recomputing a cheap local report digest cannot replace the trusted signature.
    report = learned.report | {"steps": 40}
    forged = replace(learned, report=report, report_seal=probe.digest(probe.serial(report)))
    with pytest.raises(ValueError, match="Untrusted"):
        forged.export_hand(**kwargs, attestation=args[-1])
    learned.report["counts"]["positive"][2] += 1
    with pytest.raises(ValueError, match="Changed fit"):
        learned.export_hand(**kwargs, attestation=args[-1])
