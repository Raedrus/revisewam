"""One-way hand transfer and prediction-before-reveal for an offline A archive.

The archive host retains source tensors and target masks. Only the frozen hand
export crosses from operational placement into retrospective relabeling. The
forecast fit receives old pickup prefixes and paired targets, never a fixture,
placement outcome or new pickup. Historical assessment rows cannot enter fit.
"""
from dataclasses import dataclass, fields

import torch

from training.revision_v2.contracts import check, digest, serial
from training.revision_v21.pools import Hand, PickupPrefix, verify_split
from training.revision_v21.relabel import HandExport, fingerprint
from training.revision_v22 import archive, retrospect
from training.revision_v22.forecast import subset
from training.revision_v22.registry import authenticate, sha

from .operational import authorize
from .qualification import require_qualified
from .repair_fit import Fit, Parent


def sources(prefix, hand, valid):
    """Content identity excludes names and roles. Missing hands have no stand-in."""
    result = []
    j = 0
    for i, measured in enumerate(valid.tolist()):
        x = archive.signature(*(getattr(prefix, f.name)[i] for f in fields(prefix)))
        y = archive.signature(*(v[j] for v in hand.triple())) if measured else None
        result.append(digest(serial([x, y])))
        j += int(measured)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Panel:
    rows: tuple
    prefix: PickupPrefix
    hand: Hand
    measured: torch.Tensor
    old: torch.Tensor
    supported: torch.Tensor

    def verify(self, role):
        n = len(self.rows)
        verify_split(self.rows)
        check(n and all(r.role == role for r in self.rows) and type(self.prefix) is PickupPrefix
              and type(self.hand) is Hand and len(self.prefix.pickup_key) == n
              and self.measured.dtype == self.supported.dtype == torch.bool
              and self.measured.shape == self.supported.shape == (n,)
              and len(self.hand.image) == int(self.measured.sum())
              and not self.old.requires_grad and self.old.shape == (n, 4)
              and self.old[self.measured].isfinite().all() and self.old[~self.measured].isnan().all(),
              "Wrong archive role, mask or original codes")
        check(tuple(r.source for r in self.rows) == sources(self.prefix, self.hand, self.measured),
              "Archive source substitution")
        return digest(serial([retrospect.identity(self.rows),
                              archive.signature(self.measured, self.old, self.supported)]))

    def training(self):
        self.verify("A_fit")
        mask = self.measured & self.supported
        rows = tuple(r for r, used in zip(self.rows, mask, strict=True) if used)
        check(rows, "No old fit evidence")
        return rows, subset(self.prefix, mask), self.old[mask], mask


@dataclass(frozen=True, slots=True)
class OldSeal:
    parent: str
    core: str
    basis: str
    panels: tuple
    finished: int
    signature: bytes

    def message(self):
        return serial(["rw226/old-seal/1", self.parent, self.core, self.basis,
                       self.panels, self.finished])

    def verify(self, key, parent, basis, panels):
        check(type(parent) is Parent and parent.identity() == self.parent
              and fingerprint(parent.place.reader) == self.core and basis.seal == self.basis
              and torch.equal(basis.original, parent.centers) and torch.equal(basis.scale, parent.scale),
              "Detached parent or support")
        check(self.panels == validate_panels(panels, self.finished), "Changed archive")
        rows, _, original, _ = panels[0].training()
        basis.check(rows, original)
        return authenticate(key, self.signature, self.message())


def validate_panels(panels, finished):
    dictionary, train, access = panels
    keys = tuple(p.verify(role) for p, role in zip(panels, ("A_fit", "A_fit", "A_access"), strict=True))
    archive.separate(dictionary.rows, train.rows, access.rows)
    check(max(r.finished for p in panels for r in p.rows) <= finished, "Post-shift archive record")
    return keys


@dataclass(frozen=True, slots=True)
class Transfer:
    reader: HandExport
    reader_seal: str
    archive: str
    origin: str
    receipt: str

    def verify(self, archive_key, old):
        check(type(self.reader) is HandExport and not self.reader.training
              and not any(p.requires_grad for p in self.reader.parameters())
              and set(dict(self.reader.named_children())) == {"core", "extra"}
              and fingerprint(self.reader.core) == old.core and fingerprint(self.reader) == self.reader_seal
              and self.archive == archive_key and sha(self.origin)
              and self.receipt == digest(serial([archive_key, self.origin, self.reader_seal])),
              "Wrong hand export or old archive")


def transfer(learned, parent, authority, book, records, qualification, old, key, basis, panels,
             attestation):
    """Check the operational lineage on the host before discarding every non-hand path."""
    archive_key = old.verify(key, parent, basis, panels)
    check(type(learned) is Fit, "Unregistered fit")
    learned.verify()
    admitted = authorize("EXTEND", old.parent, authority, book, records, qualification=qualification)
    instrument = require_qualified(*qualification)
    check(authority.optical_scope == qualification[0].identity()
          and qualification[0].policy == parent.policy, "Different policy or population")
    prior = [r for p in panels for r in p.rows]
    held = {r.parent for r in qualification[1].references}
    check(not {r.parent for r in prior}.intersection(held | {r.parent for r in admitted})
          and not {r.source for r in prior}.intersection(book.payloads)
          and not {r.slot for r in prior}.intersection(book.slots)
          and old.finished < min(s.begun for s in book.sources.values()), "Role or time leakage")
    report = learned.report
    check(report["arm"] == "EXTEND" and report["parent"] == old.parent
          and report["model"] == learned.seal and report["head"] == authority.head
          and report["allocation"] == authority.allocation and report["lane"] == "placement"
          and report["role"] == "repair_fit" and all(report["counts"]["trainable"])
          and report["sources"] == [book.sources[r.slot].payload for r in admitted]
          and fingerprint(learned.module.base) == fingerprint(parent.place), "Detached EXTEND receipt")
    reader = learned.export_hand(parent=parent, authority=authority, book=book, records=records,
                                 qualification=qualification, attestation=attestation)
    seal = fingerprint(reader)
    origin = digest(serial([authority.head, instrument, report, digest(attestation)]))
    receipt = digest(serial([archive_key, origin, seal]))
    result = Transfer(reader, seal, archive_key, origin, receipt)
    result.verify(archive_key, old)
    return result


@dataclass(frozen=True, slots=True)
class ReadBatch:
    codes: torch.Tensor
    ledger: str
    seal: str

    def verify(self, panel, receipt):
        check(self.seal == digest(serial([receipt, panel.verify("A_fit"), self.ledger,
                                          archive.signature(self.codes)])),
              "Changed reread or detached export")


def read_fit(panel, index, old, key, export):
    check(index in (0, 1), "No early access to assessment hands")
    return _read(panel, index, old, key, export)


def _read(panel, index, old, key, export):
    """Reread once per supplied batch and verify original bytes, including signed zeros."""
    archive_key = authenticate(key, old.signature, old.message())
    export.verify(archive_key, old)
    check(index in (0, 1, 2) and panel.verify("A_access" if index == 2 else "A_fit") ==
          old.panels[index], "Unsealed hand panel")
    paired, ledger = archive.read_again(export.reader, export.reader_seal, panel.rows, panel.hand,
                                         panel.measured, panel.old)
    known = panel.measured
    check(archive.signature(paired[known, :4]) == archive.signature(panel.old[known])
          and paired[~known].isnan().all(), "Original coordinates changed")
    ledger_key = digest(serial(ledger))
    seal = digest(serial([export.receipt, old.panels[index], ledger_key, archive.signature(paired)]))
    return ReadBatch(paired, ledger_key, seal)


def refit(variant, basis, dictionary, training, paired, *, receipt, seed, steps, folds):
    """Equal initialization and grouped cross-fitting, with no assessment parameters."""
    for read, panel in zip(paired, (dictionary, training), strict=True):
        read.verify(panel, receipt)
    rows, _, _, use = dictionary.training()
    fit_rows, prefix, _, active = training.training()
    dictionary_codes, training_codes = paired[0].codes[use], paired[1].codes[active]
    if variant == "old_detail":
        # Equally fine cell refinement using only the frozen original coordinates.
        dictionary_codes = dictionary_codes[:, :4].repeat(1, 2)
        training_codes = training_codes[:, :4].repeat(1, 2)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return retrospect.fit(basis, rows, dictionary_codes, fit_rows, prefix, training_codes,
            point="reset", steps=steps, lr=.001, folds=folds,
            variant="scene" if variant == "old_detail" else variant)


def reveal(locks, updates, panel, old, key, export, *, revealed):
    """Validate all sealed forecasts before reading a single held-out hand."""
    check(set(locks) == set(updates) == {"scene", "restricted", "shuffled", "old_detail"},
          "Incomplete control family")
    for name, lock in locks.items():
        lock.verify()
        check(lock.bundle == updates[name].identity() == updates[name].key
              and updates[name].variant == ("scene" if name == "old_detail" else name)
              and lock.cohort == retrospect.identity(panel.rows)
              and lock.point == "reset" and lock.issued < revealed
              and torch.equal(lock.supported, panel.supported)
              and torch.equal(lock.coarse, locks["scene"].coarse), "Access lock mismatch")
    batch = _read(panel, 2, old, key, export)
    targets = batch.codes
    controls = targets[:, :4].repeat(1, 2)
    tests = {k: v.assess(locks[k], panel.rows, controls if k == "old_detail" else targets, revealed)
             for k, v in updates.items()}
    eligible = panel.measured & panel.supported
    labels = updates["scene"].dictionary.targets(targets[eligible])
    old_labels = updates["old_detail"].dictionary.targets(controls[eligible])
    matching = (labels[0] == old_labels[0]) & (labels[1] == old_labels[1])
    return tests, batch.ledger, dict(eligible=int(eligible.sum()), matching_labels=int(matching.sum()))
