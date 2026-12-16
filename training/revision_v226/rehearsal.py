"""Deterministic integration fixtures, with disposable test keys and storage.

The toy observations, one-dimensional regressions, sensor bits and dependency
rebuilds are synthetic. They exercise the software contract only. This is not
an operational trainer, a physical comparison, or evidence for RQ3.
"""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import numpy as np

from training.revision_v22.backend import Store
from training.revision_v22.compatibility import FIELDS, GRAPH, closure, roots
from training.revision_v22.contracts import check, digest, serial
from training.revision_v22.registry import Allocation, Registry, Source, envelope

from .monitor import Arrival, CHANNELS, Monitor, Outcome, Pickup, Placement, witness
from .transaction import ARMS, BUDGETS, FIT_COUNT, LANES, MockRound, identity, statement

REFERENCE = dict.fromkeys(CHANNELS, .2) | {"availability": .7, "representation": .55}
THRESHOLD = 500.
EXPOSURE_FLOOR = 3


def _key(tag):
    return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(identity(tag)))


def _book(host, plan, rows):
    zero = "0" * 64
    sig = host.sign(envelope("allocation", plan, zero, 1, rows))
    return Registry(host.public_key().public_bytes_raw(), plan, zero, 1, rows, sig)


def _stream(path, parent, sequence, *, conditional=False, late_draw=None):
    host, sensor = _key("allocator"), _key("sensor")
    cycle = identity("monitor", parent)
    rows = tuple(Allocation(identity("slot", i), identity("parent", i), "monitor", "monitor",
                            cycle, parent, identity("match", i)) for i in range(len(sequence)))
    book = _book(host, identity(cycle, "schedule"), rows)
    monitor = Monitor.begin(path, book, allocator=book.key, allocation=book.root,
        sensor=sensor.public_key().public_bytes_raw(), model=parent, cycle=cycle,
        reference=REFERENCE, threshold=THRESHOLD, floor=EXPOSURE_FLOOR,
        conditional_nulls=conditional)
    head = monitor.root
    for i, code in enumerate(sequence):
        t = 10 + i * 20
        pickup = Pickup(identity("pickup", i), t, .99, (.99, .01))
        head = monitor.record(head, pickup, t + 1)
        hold = int(code in ("pickup", "mixed"))
        arrival = Arrival(t + 2, t + 3, identity("observed", i), True, hold, code != "skip")
        head = monitor.record(head, arrival, t + 4, sensor.sign(witness(monitor.root, head, arrival)))
        if arrival.admitted:
            place = Placement(arrival.evidence, .99, .99, .99, .01, .99)
            head = monitor.record(head, place, t + 5)
            # Only the host generates these observations, after both forecast locks.
            if code == "late":
                code = "miss" if late_draw(head) else "ok"
            y = {"ok": (True, True, True, True), "miss": (True, True, False, True),
                 "pickup": (True, True, True, True), "execution": (True, True, True, False),
                 "mixed": (True, True, False, False),
                 "outage": (True, True, None, True, "outage"),
                 "refusal": (None, None, None, False, "refusal"),
                 "closed": (False, None, None, True)}[code]
            outcome = Outcome(t + 6, t + 7, identity("outcome", i), *y)
            head = monitor.record(head, outcome, t + 8, sensor.sign(witness(monitor.root, head, outcome)))
        state = monitor.inspect(head)
        if state["alarm"]:
            break
    return monitor, head


def _exercise_monitor(path):
    cases = {
        "persistent": ["miss"] * 16,
        "skip_then_persistent": ["skip"] + ["miss"] * 15,
        "long_gap": ["miss"] * 2 + ["skip"] * 12 + ["miss"] * 15,
        "recovery": ["miss"] * 2 + ["ok"] * 15,
        "delayed": ["ok"] * 6 + ["miss"] * 15,
        "selective_missing": ["ok"] * 2 + ["outage"] * 24,
        "clean": ["ok"] * 16,
        "pickup": ["pickup"] * 12,
        "execution": ["execution"] * 12,
        "mixed": ["mixed"] * 12,
    }
    report = {}
    for name, sequence in cases.items():
        monitor, head = _stream(path / name, identity("parent"), sequence,
                                conditional=name in ("long_gap", "skip_then_persistent", "persistent"))
        state = monitor.inspect(head)
        last = state["history"][-1]
        onset = sequence.index("miss") if "miss" in sequence else None
        report[name] = dict(detector=state["detector"], alarm=state["alarm"],
            assigned=state["charged"], scheduled=len(sequence), crossing=last["crossing"],
            eligible=last["eligible"], missing=last["missing"], mean=last["mean"],
            delay_including_onset=state["charged"] - onset if state["alarm"] and onset is not None else None)
    baseline = report["persistent"]["eligible"]["seating"]
    for name in ("persistent", "skip_then_persistent", "long_gap"):
        row = report[name]
        check("seating" in row["crossing"] and row["eligible"]["seating"] == baseline,
              "Eligible exposure changed after a gap")
    check(not report["clean"]["alarm"] and not report["recovery"]["alarm"]
          and report["delayed"]["alarm"], "Unexpected alarm or missed delay")
    for name, required in (("pickup", {"forecast"}), ("execution", {"execution"}),
                           ("mixed", {"forecast", "execution", "seating"})):
        check(required <= set(report[name]["crossing"]), "Missing channel-specific alarm")
    return report


def _late_disturbance(path):
    """Replay one parent. A future draw cannot alter either forecast lock."""
    rng = np.random.default_rng(404)
    locks = []
    responses = []

    def draw(head):
        locks.append(head)
        return bool(rng.integers(2))

    for i in range(8):
        monitor, head = _stream(path / str(i), identity("late"), ["late"], late_draw=draw)
        responses.append(monitor.inspect(head)["history"][0]["values"]["seating"])
    check(len(set(locks)) == 1 and len(set(responses)) == 2, "Future draw entered a forecast")
    return dict(replays=len(locks), distinct_prediction_locks=len(set(locks)),
                distinct_observed_losses=len(set(responses)), independent_parents=1)


# Each synthetic predictor has access only to its own scalar observations.
# The scorer applies the same decision and observation functions to every bundle.
COMPONENTS = sorted(set().union(*(roots("C1", name) for name in ARMS)))


def _observe(rng, sign, noise):
    return {k: sign * (-1 if rng.random() < noise.get(k, .23) else 1) for k in COMPONENTS}


def _practice(round_, noise, unavailable):
    host = _key("allocator")
    rows = tuple(Allocation(identity(arm, i, "slot"), identity(arm, i, "practice"), "repair_fit",
                            lane, arm, round_.parent, identity(arm, i, "prep"))
                 for arm, lane in LANES.items() if arm not in unavailable for i in range(FIT_COUNT))
    book = _book(host, round_.alarm, rows)
    round_.reserve_fit(book)
    rng = np.random.default_rng(102)
    samples = {}
    for i, row in enumerate(rows):
        target = int(rng.choice([-1, 1]))
        observed = _observe(rng, target, noise)
        sample = ({k: observed[k] for k in roots("C1", row.cycle)}, target)
        payload = serial([row.slot, sample])
        samples[row.slot] = payload
        t = 10 + i * 4
        view = identity("practice-view", row.slot)
        source = Source(row.slot, "complete", t, t + 1, digest(payload), (view,),
                        (int(view[:16], 16),))
        book.ingest(source, t + 2, host.sign(envelope("source", book.plan, book.head, t + 2, (source,))))
    book.freeze(book.head)
    return book, samples


def _fit(book, samples, arm):
    slots = [a.slot for a in book.slots.values() if a.cycle == arm]
    sources = book.authorize("repair_fit", "fit", LANES[arm], slots, cycle=arm, expected=book.head)
    inputs = []
    for source in sources:
        data = samples[source.slot]
        check(digest(data) == source.payload, "Changed practice source")
        slot, (x, y) = json.loads(data)
        check(slot == source.slot and set(x) == roots("C1", arm), "Illegal toy projection")
        inputs.append((x, y))
    # Least squares for one scalar with x^2=1, independently per writable root.
    return {k: sum(x[k] * y for x, y in inputs) / len(inputs) for k in roots("C1", arm)}


def _children(store, parent, book, samples):
    original = {k: store.read(v) for k, v in store.verify(parent).entries}
    children, proofs = {"KEEP": parent}, {"KEEP": {}}
    for arm in sorted({r.cycle for r in book.slots.values()}):
        weights = _fit(book, samples, arm)
        parts = original.copy()
        dirty = closure(weights)
        evidence = serial(dict(synthetic=True, book=book.head, cycle=arm, fit=weights))
        proof = {}
        # Rebuild from the new immediate predecessors, in dependency order.
        while dirty:
            ready = sorted(k for k in dirty if not any(k in GRAPH.get(src, ()) for src in dirty))
            check(ready, "Cyclic dependency")
            for k in ready:
                inputs = {src: digest(parts[src]) for src in GRAPH if k in GRAPH[src]}
                parts[k] = (serial(weights[k]) if k in weights else
                            serial(dict(component=k, inputs=inputs, synthetic=True)))
                proof[k] = store.attach(arm, k, parent, inputs, digest(parts[k]), evidence)
                dirty.remove(k)
        children[arm] = store.snapshot(parts).identity
        proofs[arm] = proof
    return children, proofs


def _readings(store, slots, noise, role, challenge):
    """Only matched held-out toy packets. No arm or partition in the decision function."""
    rng = np.random.default_rng(203 if role == "SELECT" else 304)
    sensors, coefficients, readings = {}, {}, []
    for row in slots:
        if row.model not in coefficients:
            entries = dict(store.verify(row.model).entries)
            coefficients[row.model] = {k: json.loads(store.read(entries[k])) for k in COMPONENTS}
        if row.group not in sensors:
            protected = row.partition == "protected"
            target = -1 if protected else int(rng.choice([-1, 1]))
            observed = _observe(rng, target, noise) if not protected else dict.fromkeys(COMPONENTS, -1)
            if challenge == "no_gain" and not protected:
                observed = dict.fromkeys(COMPONENTS, -1)
            if challenge == "lost_wins" and protected and rng.random() < .25:
                observed = dict.fromkeys(COMPONENTS, 1)
            missing = challenge == "coverage" and not protected and rng.random() < .4
            sensors[row.group] = observed, target, missing
        x, y, missing = sensors[row.group]
        action = 1 if sum(x[k] * w for k, w in coefficients[row.model].items()) > 0 else -1
        readings.append(None if missing else action == y)
    return readings


def _panel(round_, noise, challenge=None):
    role = round_.status
    lease, slots = round_.reserve()
    values = _readings(round_.gate.store, slots, noise, role, challenge)
    rows = [replace(row, sensor_y=y) for row, y in zip(slots, values, strict=True)]
    message = statement(round_.root, role, lease, rows)
    return round_.submit(lease, slots, values, _key("sensor").sign(message))


def _case(path, *, sequence=None, noise=None, fault=None):
    store = Store(path / "store")
    parts = {k: serial(0.) if k in COMPONENTS else serial(["synthetic", k]) for k in FIELDS}
    parts["core"] = b"rw226/synthetic-only"
    parent = store.snapshot(parts).identity
    sequence = sequence or ["skip"] + ["miss"] * 15
    noise = noise or {"score": 0., "forecast": .04}
    monitor, head = _stream(path / "monitor", parent, sequence)
    run = MockRound(monitor, head, store, parent)
    if run.status != "OPEN":
        return run.summary()
    book, samples = _practice(run, noise, {"EXTEND"} if fault == "missing" else set())
    children, proofs = _children(store, parent, book, samples)
    if fault == "zero":
        children["FORECAST"] = parent
    if fault == "stale":
        proofs["FIXTURE"]["calibration"]["inputs"] = {}
    run.freeze(book, children, proofs)
    if run.status == "INSUFFICIENT":
        return run.summary()
    chosen = _panel(run, noise, "no_gain" if fault == "no_gain" else None)
    if chosen == "KEEP":
        return run.summary()
    gate = run.gate
    if fault == "interrupted":
        # The real atomic publisher must fail before linking its final receipt.
        pending = gate.path / f".committed.json.{os.getpid()}.pending"
        pending.write_bytes(b"partial write")
        try:
            _panel(run, noise)
        except FileExistsError as exc:
            check(Path(exc.filename) == pending and (gate.path / "VERIFY-result.json").exists()
                  and not (gate.path / "committed.json").exists()
                  and gate.active(run.root) == parent, "Unexpected commit failure")
            gate.interrupt(run.root)
        else:
            raise AssertionError("Partial commit incorrectly published")
    else:
        _panel(run, noise, fault)
    if fault == "corrupt":
        key = gate.active(run.root)
        check(key != parent, "No accepted child to corrupt")
        total = gate.charges(run.root)
        component = dict(store.verify(key).entries)["calibration"]
        file = store.path / "objects" / component
        original = file.read_bytes()
        file.write_bytes(b"damaged child")
        check(gate.active(run.root) == parent, "Failed rollback")
        file.write_bytes(original)
        check(gate.active(run.root) == parent and total == gate.charges(run.root),
              "Reactivated quarantined child or lost charge")
    return run.summary()


def run_rehearsal():
    """Return replayable JSON evidence. All active pointers disappear with this directory."""
    with TemporaryDirectory(prefix="rw226-synthetic-") as tmp:
        root = Path(tmp)
        monitor = _exercise_monitor(root / "clocks")
        late = _late_disturbance(root / "late")
        cases = {
            "clean": dict(sequence=["ok"] * 16),
            "unobservable": dict(sequence=["ok"] * 2 + ["outage"] * 24),
            "actionable": {},
            "alternate": dict(noise={"dynamics": 0., "forecast": .06}),
            **{case: dict(fault=case) for case in ("missing", "zero", "stale", "no_gain",
                                                  "lost_wins", "coverage", "interrupted", "corrupt")},
        }
        results = {name: _case(root / name, **opts) for name, opts in cases.items()}
    expected = dict(clean="QUIET", unobservable="INSUFFICIENT", actionable="MOCK_COMMIT",
                    alternate="MOCK_COMMIT", missing="INSUFFICIENT", zero="INSUFFICIENT",
                    stale="INSUFFICIENT", no_gain="KEEP", lost_wins="KEEP", coverage="KEEP",
                    interrupted="ROLLED_BACK", corrupt="ROLLED_BACK")
    for name, result in results.items():
        check(result["status"] == expected[name] and
              (result["active"] != result["parent"]) == (result["status"] == "MOCK_COMMIT"),
              f"Unexpected mock disposition: {name}")
        check(result["total"] == result["observed"] + result["practice"] +
              sum(panel["assignments"] for panel in result["panels"].values()), "Lost charge")
    check(results["actionable"]["disposition"] != results["alternate"]["disposition"],
          "No discrimination between synthetic rivals")
    return dict(schema="rw226/synthetic-rehearsal/1", software_only=True, promoted=False,
                physical_starts=0, real_fits=0, reviewer_qualified=False, rq3="NOT RUN",
                scope="Toy scalar fits, synthetic measurements and dependency payloads. No deployment.",
                admission=asdict(MockRound._rule()), budgets=BUDGETS,
                channels=list(CHANNELS), late_disturbance=late,
                rule=dict(reference=REFERENCE, threshold=THRESHOLD, exposure_floor=EXPOSURE_FLOOR,
                          simultaneous_channels=len(CHANNELS), grid=[.1, .8, 12], restarts=0,
                          censoring="pause only the ineligible channel", lifetime_error=None,
                          nulls="Conditional fixtures assume exogenous skips. Other streams are empirical."),
                quiet_false_alarms=int(monitor["clean"]["alarm"]),
                quiet_streams=1, monitor=monitor, cases=results)
