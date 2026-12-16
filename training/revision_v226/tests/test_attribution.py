from dataclasses import asdict, replace
import numpy as np
import pytest
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from training.revision_v226 import qualification as qa, attribution as ax
from training.revision_v22.contracts import digest, serial
from training.revision_v21.pools import Lineage
from training.revision_v22.archive import seal_coarse, refine
from training.revision_v21.fit_place import Evidence
from training.world_model.models_v21 import Place21, ResponseExtension21


def key(v):
    return digest(serial(v))


def signed(bad=False, monoculture=False):
    refs = []
    for i in range(24):
        for live in (True, False):
            answer = "m" if i % 2 else "s"
            failure = ("escape" if i % 4 == 1 else "perch") if answer == "m" else None
            refs.append(
                qa.Reference(
                    key(i),
                    key([i, live]),
                    live,
                    (0 if monoculture else i) if live else None,
                    i < 20 if live else None,
                    (sorted(qa.STRATA)[i % 7],),
                    failure,
                    answer,
                )
            )
    rng = [Ed25519PrivateKey.generate() for _ in range(2)]
    scope = qa.Scope(
        "free",
        key(1),
        qa.roster(refs),
        key(2),
        key(3),
        key(4),
        key(5),
        *(k.public_key().public_bytes_raw() for k in rng)
    )
    calls = tuple((r.view, "s" if bad and i == 46 else r.answer) for i, r in enumerate(refs))
    return scope, qa.Certificate(
        tuple(refs),
        calls,
        rng[0].sign(qa.message(scope, "blind-rgb-reference", [asdict(x) for x in refs])),
        rng[1].sign(qa.message(scope, "pre-reveal-calls", calls)),
    )


def test_qualification():
    s, p = signed()
    assert len(qa.require_qualified(s, p)) == 64
    for args in (
        signed(bad=True),
        signed(monoculture=True),
        (s, replace(p, calls=p.calls[::-1])),
        (replace(s, policy=key(6)), p),
        (replace(s, family="flat2"), p),
    ):
        with pytest.raises(ValueError):
            qa.require_qualified(*args)


def test_crossed_control():
    z = ax.audit()
    r = z["recovered_only"]
    assert r["corners"]["A"]["winner"] == 1 and r["corners"]["B"]["winner"] == 0
    assert r["pairs"][0]["interaction"] == 0.0
    assert not r["behavioral_evidence"]
    assert z["extra_information"]["pairs"][0]["interaction"] == pytest.approx(0.36)


def test_unsupported_remains_unidentified():
    mask = np.array([[[[False, False]], [[True, True]]]])
    p = np.array([[[[0.0, 0.0]], [[0.5, 0.5]]]])
    q = np.ones_like(p)
    x = ax.crossed(q, q, mask, [[1.0, 1.0]], [[[1.0], [1.0]]], p, p)
    assert x["pairs"][0]["status"] == "unidentified"
    with pytest.raises(ValueError):
        ax.crossed(q, q, mask, [[1.0, 1.0]], [[[1.0], [1.0]]], p, p + 1)


def test_matched_holds_and_signed_qualification():
    torch.manual_seed(22601)
    records = [Lineage(str(i), str(i), "A_fit", 1, 2, key(i)) for i in range(16)]
    core = torch.arange(4.0).repeat_interleave(4).reshape(-1, 1).expand(16, 4).contiguous()
    old = seal_coarse(records, core)
    codes = torch.cat((core, torch.tensor([0.0, 1.0] * 8)[:, None].expand(-1, 4)), dim=1)
    book = refine(old, records, codes)
    model = Place21().eval().requires_grad_(False)
    other = ResponseExtension21(model).eval().requires_grad_(False)
    v = (torch.rand(1, 3, 128, 192), torch.rand(1, 16, 24, 384))
    summary = torch.randn(4, 2, 64)
    e = Evidence((8, 6, 4), (6, 4, 2))
    s, p = signed()
    test = lambda h, c: ax.paired_payoffs(
        model, other, book, v, h, e, e, scope=s, certificate_record=c
    )
    y = test(summary, p)
    assert torch.equal(y["old"], y["expanded"]) and torch.equal(y["old"], y["zero_residual"])
    with pytest.raises(ValueError):
        test(summary[0], p)
    with pytest.raises(ValueError):
        test(summary, None)
