"""Crossed reader and forecast audit on *identical* real paired representatives.

The four corners are estimates, never outcomes or labels. This module does not
select a repair. Keep model attribution separate from parent-level comparisons.
"""

from itertools import combinations

import numpy as np
import torch
from training.revision_v2.contracts import check
from training.revision_v21.fit_place import Evidence
from training.revision_v22.archive import Dictionary
from training.world_model.models_v21 import Place21, ResponseExtension21
from .bounds import certificate
from .qualification import require_qualified


def crossed(old, expanded, support, survival, coarse, restricted, revised, *, order=None):
    """Arrays [seed,action,cell,atom]. Use the same action *pair* for all four margins."""
    mask = np.asarray(support)
    check(
        mask.ndim == 4 and mask.dtype == bool and mask.shape[1] >= 2,
        "Expected common paired support",
    )
    for q in (old, expanded):
        x = np.asarray(q)
        check(
            x.shape == mask.shape and np.isfinite(x).all() and ((0 <= x) & (x <= 1)).all(),
            "Invalid conditional payoff",
        )
    cells = {}
    for label, q, r in (
        ("A", old, restricted),
        ("B", old, revised),
        ("C", expanded, restricted),
        ("D", expanded, revised),
    ):
        cells[label] = certificate(q, mask, survival, r, coarse=coarse, order=order)
    pairs = []
    for a, b in combinations(cells["A"]["priority"], 2):
        if not all(cells["A"]["supported"][i] for i in (a, b)):
            pairs.append(dict(pair=[a, b], status="unidentified"))
            continue
        margins = {k: v["score"][a] - v["score"][b] for k, v in cells.items()}
        recovered = margins["B"] - margins["A"]
        total = margins["D"] - margins["C"]
        pairs.append(
            dict(
                pair=[a, b],
                status="modeled",
                margin=margins,
                recovered=recovered,
                total=total,
                interaction=total - recovered,
            )
        )
    return dict(corners=cells, pairs=pairs, behavioral_evidence=False)


@torch.inference_mode()
def paired_payoffs(
    old,
    extension,
    dictionary,
    fixture_views,
    summary,
    old_evidence,
    new_evidence,
    *,
    scope,
    certificate_record
):
    """Full-seating scoring requires a pinned external RGB authority, even in analysis.

    summary is per *atom*, recomputed from lawful predicted effects. There is
    no axis for the preparation command, measured future or upstream action.
    """
    qualification = require_qualified(scope, certificate_record)
    check(
        type(old) is Place21
        and type(extension) is ResponseExtension21
        and not extension.control
        and type(dictionary) is Dictionary,
        "Unregistered readout",
    )
    dictionary.verify()
    check(
        all(
            not net.training and all(not p.requires_grad for p in net.parameters())
            for net in (old, extension)
        ),
        "Unsealed scorer",
    )
    check(
        all(type(ev) is Evidence and all(ev.qualified) for ev in (old_evidence, new_evidence)),
        "All conditional outcomes need eligible fit support",
    )
    check(
        all(
            torch.equal(old.reader.state_dict()[k], v)
            for k, v in extension.base.reader.state_dict().items()
        ),
        "Changed original reader",
    )
    J, K, D = dictionary.pair.shape
    check(
        D == 8
        and summary.shape == (J, K, 64)
        and summary.isfinite().all()
        and not summary.requires_grad,
        "Need a PLACE prediction per paired hold",
    )
    check(
        tuple(x.shape for x in fixture_views) == ((1, 3, 128, 192), (1, 16, 24, 384))
        and all(not x.requires_grad and x.isfinite().all() for x in fixture_views),
        "One common observed fixture required",
    )
    codes = dictionary.pair.reshape(J * K, D)
    effects = summary.reshape(J * K, 64)

    def encode(net):
        return tuple(x.expand(J * K, *x.shape[1:]) for x in net.encode_fixture(*fixture_views))

    v = encode(extension.base)
    baseline = old.score(codes[:, :4].contiguous(), encode(old), effects)
    extra = extension.response(codes, v, effects)
    null = extension.base.score(codes[:, :4].contiguous(), v, effects)
    return dict(
        old=old_evidence.probability(baseline).reshape(J, K),
        expanded=new_evidence.probability(extra).reshape(J, K),
        zero_residual=new_evidence.probability(null).reshape(J, K),
        instrument=qualification,
    )


def audit():
    """Two analytic controls. Only the second needs the extra coordinate."""
    mask = np.ones((1, 2, 1, 2), bool)
    s = np.ones((1, 2))
    p = np.ones((1, 2, 1))
    prior = np.array([[[[0.8, 0.2]], [[0.5, 0.5]]]])
    revised = prior[..., ::-1]
    detail = np.array([[[[0.2, 0.8]], [[0.5, 0.5]]]])
    flat = np.array([[[[0.4, 0.4]], [[0.5, 0.5]]]])
    recovered = crossed(detail, detail, mask, s, p, prior, revised)
    additional = crossed(flat, detail, mask, s, p, prior, revised)
    check(
        abs(recovered["pairs"][0]["interaction"]) < 1.0e-12
        and abs(additional["pairs"][0]["interaction"] - 0.36) < 1.0e-12,
        "Factorial control failed",
    )
    return dict(
        source="synthetic arithmetic", recovered_only=recovered, extra_information=additional
    )
