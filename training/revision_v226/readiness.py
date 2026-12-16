"""Host-side evidence checks, never a launch or feedback policy.

Screen the original optical pose instrument independently of any simulator
score. No assessor image, family, setup tag, reference or challenge label
is routed to learning. A numerical screen alone cannot qualify a family.
"""

from dataclasses import asdict, dataclass
from math import isfinite
from statistics import median
import numpy as np
from training.revision_v22.contracts import ROOT, digest, load, check, serial
from training.revision_v22.qualification import summarize, Competence
from training.revision_v22.registry import Registry, sha, authenticate
from training.revision_v22 import reviewer
from .qualification import FAMILIES, Scope, Certificate, assess

PINS = {
    "revision-v21-handoff.json": "ae4346dda43f23a50a6af326e7d584257e6cff307d6059439b82369d08759720",
    "revision-v2-acquisition.json": "485f766098321ae90ac54e13e86f2dc3790efd763228de5967427b1b3bc745ff",
    "revision-v2-policy-controls.json": "e283a774bf7e6112c9ab016a868e52017e1cf154db525f4a71abd2950b8b0e62",
}
REVIEWER = "4a357c263fa4031bc5607ed6ad509c139e57f5a5c35009c134bb981d0f9b3bd8"


def rules():
    for file, pin in PINS.items():
        check(digest(ROOT / "plans" / file) == pin, "Inherited family requirement changed")
    return load(ROOT / "plans/revision-v21-handoff.json")["qualification"]


def anonymous(rgb):
    """The only payload suitable for the separate blind grading site."""
    check(
        type(rgb) is np.ndarray and rgb.shape == reviewer.SHAPE and rgb.dtype == np.uint8,
        "Expected the four anonymous RGB images only",
    )
    data = rgb.tobytes(order="C")
    return digest(data), data


def lock_calls(scope, images):
    """Commit exact anonymous reviewer answers before opening reference labels.

    Host-side signing and blind references reside outside this module. The
    frozen reviewer worker receives only uncompressed pixels in public order.
    """
    check(
        type(scope) is Scope and scope.reviewer == REVIEWER == reviewer.verify_reviewer(),
        "Unpinned reviewer",
    )
    calls = []
    with reviewer.clean() as judge:
        for image in images:
            view, _ = anonymous(image)
            r = judge(image)
            check(view == r.pixels and r.instrument == REVIEWER, "Altered feedback")
            calls.append((view, r.answer))
    check(len(calls) == 48 and len(dict(calls)) == 48, "Incomplete blind roster")
    return tuple(calls)


@dataclass(frozen=True, slots=True)
class Exit:
    slot: str
    parent: str
    group: str
    optical: str
    natural: bool
    accepted: bool
    blackout_accepted: bool
    error_mm: float | None

    def __post_init__(self):
        check(
            all(sha(x) for x in (self.slot, self.parent, self.group))
            and self.optical in ("valid", "invalid", "unknown")
            and all(type(x) is bool for x in (self.natural, self.accepted, self.blackout_accepted)),
            "Malformed optical handoff evidence",
        )
        if self.accepted and self.optical == "valid":
            check(
                type(self.error_mm) in (float, int)
                and isfinite(self.error_mm)
                and self.error_mm >= 0,
                "Missing optical center comparison",
            )
        else:
            check(self.error_mm is None, "Error without an accepted measured reference")


def handoff(rows):
    """Exactly one registered optical exit and blackout descendant per parent."""
    cfg = rules()
    check(
        type(rows) is tuple
        and all(type(r) is Exit for r in rows)
        and len({r.slot for r in rows}) == len({r.parent for r in rows}) == len(rows),
        "Repeated or mixed exit evidence",
    )
    valid = [r for r in rows if r.optical == "valid"]
    accepted = [r.error_mm for r in valid if r.accepted]
    errors = sum(r.accepted and r.optical != "valid" for r in rows)
    invalid = sum(r.natural and r.optical == "invalid" for r in rows)
    rejected = sum(not r.blackout_accepted for r in rows)
    groups = len({r.group for r in valid})
    checks = dict(
        references=len(valid) >= cfg["min_reference_per_family"],
        groups=groups >= cfg["min_draws_per_family"],
        negatives=invalid >= cfg["min_known_invalid"],
        false_accept=errors <= cfg["max_false_accept"],
        coverage=bool(valid) and len(accepted) >= cfg["min_coverage_given_reference"] * len(valid),
        blackout=bool(rows) and rejected >= cfg["min_blackout_reject"] * len(rows),
        precision=bool(accepted) and median(accepted) <= cfg["max_center_median_mm"],
    )
    return dict(
        assigned=len(rows),
        measured_valid=len(valid),
        groups=groups,
        natural_invalid=invalid,
        unresolved=sum(r.optical == "unknown" for r in rows),
        accepted_valid=len(accepted),
        accepted_invalid_or_unresolved=errors,
        blackout_rejected=rejected,
        median_mm=median(accepted) if accepted else None,
        checks=checks,
        screened=all(checks.values()),
    )


def statement(scope_pin, head, cycle, response):
    return serial(["rw226/controls/1", scope_pin, head, cycle, response])


def screen(
    scope,
    certificate,
    book,
    head,
    cycle,
    rows,
    motors,
    response,
    *,
    allocator,
    scope_pin,
    signature
):
    """Host pins the family scope, signed ledger and preprocessing independently.

    Role-bound packet digests prevent passing a favorable subset or substituting
    a different exit. Each motor report retains full per-rack controls.
    Separate operating permissions and retention evidence remain necessary.
    """
    check(
        type(scope) is Scope
        and type(certificate) is Certificate
        and scope.identity() == scope_pin
        and scope.reviewer == REVIEWER
        and type(book) is Registry
        and book.key == allocator
        and book.plan == scope.plan
        and set(response) == {"IO", "OI"},
        "Different instrument or protocol",
    )
    authenticate(allocator, signature, statement(scope_pin, head, cycle, response))

    def verify(items, role, lane):
        slots = tuple(x.slot for x in items)
        sources = book.authorize(role, "screen", lane, slots, cycle=cycle, expected=head)
        for x, s in zip(items, sources, strict=True):
            a = book.slots[x.slot]
            check(
                a.parent == x.parent
                and a.bundle == scope.policy
                and s.payload == digest(serial(asdict(x))),
                "Different policy, parent or sensor receipt",
            )

    check(
        type(motors) is tuple
        and all(
            type(m) is Competence
            and m.policy == scope.policy
            and m.family == scope.family
            and m.layout in ("IO", "OI")
            for m in motors
        ),
        "Incompatible frozen actor or task",
    )
    verify(rows, "handoff_challenge", "hand")
    verify(motors, "actor_qualify", "actor")
    parents = {r.parent for r in certificate.references}
    check(parents.isdisjoint(r.parent for r in (*rows, *motors)), "Shared qualification source")
    optical = assess(scope, certificate)
    hand = handoff(rows)
    motor = {k: summarize([r for r in motors if r.layout == k], response[k]) for k in ("IO", "OI")}
    return dict(
        family=scope.family,
        optical=optical,
        handoff=hand,
        motor=motor,
        screened=optical["eligible"]
        and hand["screened"]
        and all(m["screened"] for m in motor.values()),
        retention_verified=False,
        permission=False,
    )


def audit():
    cfg = rules()
    check(reviewer.verify_reviewer() == REVIEWER, "Frozen reviewer changed")
    return dict(
        reviewer=REVIEWER,
        requirements=PINS,
        reviewer_identity_verified=True,
        scope="Evidence available under this offline registration only. No challenge has been issued.",
        authorization=False,
        eligibility="BLOCKED",
        qualification_trials=0,
        families={
            k: dict(
                pickup_stop=None,
                blind_reference_parents_required=24,
                reference_certificate=None,
                motor_certificate=None,
                retention=None,
                handoff_certificate=None,
                eligible=False,
            )
            for k in FAMILIES
        },
        handoff_minimum={
            k: cfg[k]
            for k in (
                "min_reference_per_family",
                "min_draws_per_family",
                "min_known_invalid",
                "min_coverage_given_reference",
                "max_center_median_mm",
                "min_blackout_reject",
                "max_false_accept",
            )
        },
    )
