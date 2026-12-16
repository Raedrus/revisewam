"""Read-only bridge between scoped neural fits and the C1 candidate store.

Unpromoted training artifacts can never stand in for a rebuilt candidate.
A verified complete set may be queued for independent selection only. This
module neither chooses a winner nor mutates the stored parent.
"""

from dataclasses import dataclass
from training.revision_v22.backend import Store
from training.revision_v21.relabel import fingerprint
from training.revision_v22.retrospect import Update
from training.revision_v226.reread import Transfer
from training.revision_v22.compatibility import roots, closure, validate, STUDIES
from training.revision_v22.contracts import digest, check, serial
from training.revision_v22.registry import sha, authenticate
from training.revision_v226.repair_fit import Fit
from training.revision_v226.operational import LANES


@dataclass(frozen=True, slots=True)
class Rebuild:
    snapshot: str
    training: str
    child: str
    evidence: dict
    signature: bytes

    def message(self, alarm, name, original):
        return serial(
            [
                "rw226-I01/rebuilt",
                alarm,
                name,
                original,
                self.snapshot,
                self.training,
                self.child,
                self.evidence,
            ]
        )


def training_key(name, child, refinement, export):
    check(name in LANES and type(child) is Fit, "No trained model")
    child.verify()
    check(
        child.report["model"] == child.seal
        and child.report["arm"] == name
        and child.report["lane"] == LANES[name]
        and child.report["role"] == "repair_fit"
        and child.report["changed_parameters"] > 0,
        "Wrong fit",
    )
    if name == "EXTEND":
        check(
            type(refinement) is Update
            and refinement.identity() == refinement.key
            and refinement.variant == "scene"
            and type(export) is Transfer
            and child.report["counts"]["trainable"] == [True] * 3
            and fingerprint(child.module.extra) == fingerprint(export.reader.extra)
            and fingerprint(child.module.base.reader) == fingerprint(export.reader.core)
            and fingerprint(export.reader) == export.reader_seal
            and export.receipt
            == digest(serial([export.archive, export.origin, export.reader_seal])),
            "Missing hand reread or refinement forecast",
        )
        link = [refinement.key, export.receipt]
    else:
        check(refinement is None and export is None, "Unexpected second repair")
        link = None
    return digest(serial([child.report_seal, child.seal, link]))


def stage(
    parent,
    alarm,
    children,
    update,
    export,
    *,
    store=None,
    snapshot=None,
    rebuilds=None,
    verifier=None
):
    """Only an external trusted verifier can bind rebuilt roots and qualified dependents.

    The external verifier must sign the exact deployment snapshot, fit receipt,
    alarm and transitive rebuild proof. No fallback to a subset of the family.
    """
    check(sha(alarm) and type(children) is dict and set(children) <= set(LANES), "Unexpected edit")
    original = parent.identity()
    rejected = []
    if rebuilds is None:
        rebuilds = {}
    check(type(rebuilds) is dict and set(rebuilds) <= set(LANES), "Unknown rebuild")
    prev = None
    if store is not None:
        check(
            type(store) is Store
            and sha(snapshot)
            and type(verifier) is bytes
            and len(verifier) == 32,
            "Unbound operational store",
        )
        prev = store.verify(snapshot)
    elif rebuilds:
        raise ValueError("Detached rebuilds")
    receipts = {}
    charges = []
    for name in STUDIES["C1"]:
        if name == "KEEP":
            continue
        if name not in children:
            rejected.append(name + ": missing fit")
            continue
        child = children[name]
        check(child.report["parent"] == original, "Different pre-alarm snapshot")
        charges.append(child.report["charged"])
        receipts[name] = training_key(
            name, child, update if name == "EXTEND" else None, export if name == "EXTEND" else None
        )
        if name not in rebuilds:
            missing = closure(roots("C1", name)) - set(roots("C1", name))
            rejected.append(name + ": unverified " + ", ".join(sorted(missing)))
            continue
        proof = rebuilds[name]
        check(
            type(proof) is Rebuild
            and proof.snapshot == snapshot
            and proof.training == receipts[name],
            "Detached model or fit",
        )
        authenticate(verifier, proof.signature, proof.message(alarm, name, original))
        post = store.verify(proof.child)
        validate("C1", name, prev, post, proof.evidence)
        store.validate_evidence(name, proof.evidence)
    if len(set(charges)) != 1 or not charges or min(charges) <= 0:
        rejected.append("Unequal or missing practice")
    check(parent.identity() == original, "Parent changed before selection")
    return dict(
        status="INSUFFICIENT" if rejected else "AWAIT_SELECT",
        active=original,
        candidates=list(STUDIES["C1"]),
        training=receipts,
        rejections=rejected,
        disposition="KEEP" if rejected else None,
        deployed=False,
    )
