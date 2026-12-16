"""Non-promoting C1 software exercise. No entry point to a live model store.

Uses the production snapshot, dependency, paired admission, reservation and
atomic commit implementations. Only the synthetic host supplies toy sensor
readings. These signatures do not qualify a reviewer or any real controller.
"""
from dataclasses import asdict, replace
import json

from training.revision_v21.admission import Admission
from training.revision_v21.forks import Score, durable
from training.revision_v22.backend import Store
from training.revision_v22.compatibility import STUDIES, roots, validate
from training.revision_v22.contracts import check, digest, load, serial
from training.revision_v22.forks import Competition
from training.revision_v22.registry import Registry, authenticate

from .monitor import CHANNELS, Monitor


ARMS = STUDIES["C1"]
# Synthetic examples deliberately have large effects. No power claim.
BUDGETS = {"SELECT": (96, 128), "VERIFY": (80, 100)}
FIT_COUNT = 24
LANES = {"FORECAST": "pickup", "SCORE": "placement", "FIXTURE": "placement",
         "EXTEND": "placement", "DYNAMICS": "actor"}


def identity(*parts):
    return digest(serial(["rw226/synthetic-only", *parts]))


def eligible(state, floor):
    check(not state["pending"] and (state["alarm"] or state["exhausted"]),
          "Monitor still open")
    last = state["history"][-1]
    reasons = [f"insufficient {k} exposure" for k in CHANNELS if last["eligible"][k] < floor]
    if reasons:
        return "INSUFFICIENT", reasons
    if not state["alarm"]:
        return "QUIET", []
    check(last["ranking"][0] in last["crossing"], "Unranked discrepancy")
    return "OPEN", []


def preflight(store, parent, children, proofs, *, source_head=None):
    """Preserve all failures. An invalid required challenger closes the full family."""
    before = store.verify(parent)
    reasons = []
    check((set(children) | set(proofs)) <= set(ARMS), "Unregistered challenger")
    for arm in ARMS:
        if arm not in children or arm not in proofs:
            reasons.append(f"{arm}: unavailable")
            continue
        try:
            child = store.verify(children[arm])
            validate("C1", arm, before, child, proofs[arm])
            store.validate_evidence(arm, proofs[arm])
            if arm != "KEEP" and source_head is not None:
                # Check the actual practice inventory and frozen fitted scalars.
                components = dict(child.entries)
                fitted = {k: json.loads(store.read(components[k])) for k in roots("C1", arm)}
                expected = serial(dict(synthetic=True, book=source_head, cycle=arm, fit=fitted))
                for item in proofs[arm].values():
                    receipt = json.loads(store.read(item["receipt"]))
                    check(store.read(receipt["evidence"]) == expected, "Detached practice evidence")
        except (KeyError, ValueError, OSError, TypeError) as exc:
            reasons.append(f"{arm}: {exc}")
    return reasons


class _SignedPanels(Competition):
    """Bind each synthetic panel to a previously charged lease and the same sensor key."""
    def __init__(self, path, store, key):
        super().__init__(path, store)
        self.key = key

    def submit(self, *args, **kwargs):
        raise ValueError("Synthetic panel signature required")

    def submit_signed(self, root, role, lease, rows, signature):
        check(role in BUDGETS and self.manifest(root)["authority"] == self.key.hex(),
              "Unknown panel or scorer")
        message = statement(root, role, lease, rows)
        authenticate(self.key, signature, message)
        durable(self.path / (role + "-signature.json"), signature.hex())
        return super().submit(root, role, lease, rows)

    def replay(self, manifest, role):
        proof = load(self.path / (role + "-result.json"))
        rows = [Score(**r) for r in proof["rows"]]
        signature = bytes.fromhex(load(self.path / (role + "-signature.json")))
        authenticate(self.key, signature, statement(digest(self.path / "parent.json"), role,
                                                    proof["cost"], rows))
        return super().replay(manifest, role)


def statement(root, role, lease, rows):
    return serial(["rw226/synthetic-panel", root, role, lease, [asdict(r) for r in rows]])


class MockRound:
    """One-shot alarm claim, including on unsupported practice and failed rebuilds."""
    def __init__(self, monitor, head, store, parent):
        check(type(monitor) is Monitor and type(store) is Store, "Wrong backend")
        self.monitor, self.head, self.parent = monitor, head, parent
        spec = monitor._spec()
        check(spec["model"] == store.verify(parent).identity
              and store.read(dict(store.verify(parent).entries)["core"]) == b"rw226/synthetic-only",
              "Wrong parent or non-synthetic store")
        state = monitor.inspect(head)
        self.status, self.reasons = eligible(state, spec["floor"])
        self.spent = set(state["spent"])
        self.observed = state["charged"]
        self.practice = 0
        self.root = None
        self.key = bytes.fromhex(spec["sensor_key"])
        self.allocator = bytes.fromhex(spec["allocator"])
        self.gate = _SignedPanels(monitor.path / "comparison", store, self.key)
        self.claim = monitor.path / "claim.json"
        self.binding = dict(monitor=monitor.root, head=head, evidence=digest(serial(state)),
                            parent=parent, observed=self.observed, status=self.status,
                            ranking=state["history"][-1]["ranking"], budgets=BUDGETS,
                            per_arm=FIT_COUNT, lanes=LANES, arms=ARMS, probes=0,
                            admission=asdict(self._rule()))
        durable(self.claim, self.binding)
        self.alarm = digest(self.claim)
        self.last = state["history"][-1]

    @staticmethod
    def _rule():
        return Admission(.05, .90, .05, FIT_COUNT, {
            k: [len(roots("C1", k)), 0 if k == "KEEP" else FIT_COUNT] for k in ARMS
        })

    def _check(self):
        check(digest(self.claim) == self.alarm and
              digest(serial(self.monitor.inspect(self.head))) == self.binding["evidence"],
              "Damaged alarm history")

    def reserve_fit(self, book):
        self._check()
        check(self.status == "OPEN" and type(book) is Registry and book.key == self.allocator
              and book.plan == self.alarm and not book.sources and not book.locked,
              "No practice authority")
        rows = tuple(book.slots.values())
        for a in rows:
            check(a.role == "repair_fit" and a.bundle == self.parent and a.cycle in LANES
                  and a.lane == LANES[a.cycle], "Wrong repair role, lane or parent")
        ids = [v for r in rows for v in (r.slot, r.parent, r.preparation)]
        check(len(set(ids)) == len(ids) and not self.spent.intersection(ids), "Practice reuse")
        for arm in LANES:
            n = sum(a.cycle == arm for a in rows)
            check(n in (0, FIT_COUNT), "Unequal practice budget")
            if not n:
                self.reasons.append(f"{arm}: unavailable practice")
        durable(self.monitor.path / "practice.json", dict(alarm=self.alarm, root=book.root, ids=ids))
        self.practice = len(rows)
        self.spent.update(ids)
        self.status = "FITTING"

    def freeze(self, book, children, proofs):
        self._check()
        practice = load(self.monitor.path / "practice.json")
        check(self.status == "FITTING" and type(book) is Registry and book.locked
              and book.root == practice["root"] and practice["alarm"] == self.alarm,
              "Detached practice")
        self.reasons.extend(preflight(self.gate.store, self.parent, children, proofs,
                                      source_head=book.head))
        if self.reasons:
            self.status = "INSUFFICIENT"
            durable(self.monitor.path / "insufficient.json", self.reasons)
            return
        cost = self.observed + self.practice
        maximum = cost + len(ARMS) * sum(BUDGETS["SELECT"]) + 2 * sum(BUDGETS["VERIFY"])
        self.root = self.gate.start(alarm=self.alarm, study="C1", parent=self.parent,
            children=children, proofs=proofs, policy=None, prior_slots=sorted(self.spent),
            excluded=sorted(self.spent), budgets=BUDGETS, threshold=0., admission=self._rule(),
            practice=cost, max_interactions=maximum, authority=self.key.hex())
        self.status = "SELECT"

    def reserve(self):
        self._check()
        role = self.status
        check(role in BUDGETS, "No panel available")
        manifest = self.gate.manifest(self.root)
        names = ARMS if role == "SELECT" else ("KEEP", self.gate.replay(manifest, "SELECT"))
        slots = []
        for partition, size in zip(("new", "protected"), BUDGETS[role], strict=True):
            for i in range(size):
                group = identity(self.root, role, partition, i)
                for name in names:
                    slots.append(Score(role, group, identity(group, name), identity(group, "match"),
                        partition, name, manifest["candidates"][name], self.key.hex(), None))
        return self.gate.reserve(self.root, role, slots), tuple(slots)

    def submit(self, lease, slots, readings, signature):
        self._check()
        check(self.status in BUDGETS, "Round closed")
        rows = tuple(replace(row, sensor_y=y) for row, y in zip(slots, readings, strict=True))
        choice = self.gate.submit_signed(self.root, self.status, lease, rows, signature)
        if choice == "KEEP":
            self.status = "KEEP"
        elif self.status == "SELECT":
            check(self.gate.active(self.root) == self.parent, "Premature activation")
            self.status = "VERIFY"
        else:
            self.status = "MOCK_COMMIT"
        return choice

    def summary(self):
        self._check()
        total = self.observed + self.practice
        active, results = self.parent, {}
        if self.root is not None:
            active = self.gate.active(self.root)
            total = self.gate.charges(self.root)
            for role in BUDGETS:
                path = self.gate.path / (role + "-result.json")
                if path.exists():
                    record = load(path)
                    results[role] = dict(decision=record["decision"], bounds=record["bounds"],
                                         assignments=len(record["rows"]))
            if (self.gate.path / "rollback.json").exists() and self.status != "KEEP":
                self.status = "ROLLED_BACK"
        return dict(status=self.status, reasons=self.reasons, parent=self.parent, active=active,
                    disposition="KEEP" if active == self.parent else results["VERIFY"]["decision"],
                    alarm=self.alarm, crossing=self.last["crossing"], ranking=self.last["ranking"],
                    eligible=self.last["eligible"], missing=self.last["missing"],
                    observed=self.observed, practice=self.practice, total=total,
                    panels=results)
