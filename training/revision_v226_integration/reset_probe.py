"""Restricted first decision, with a real learned decoder and a nonmoving register.

No assessment row, archived action, grade, task label, elapsed stage, or
cross-episode ranker is an input. The harness owns the roster and the files.
"""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
import cv2

from training.revision_v2.contracts import TICKS, check, serial, digest
from training.revision_v21.relabel import fingerprint
from training.revision_v22.contracts import Observation22, PANEL
from training.revision_v22.planning import Ledger
from training.revision_v22.invocation import request
from training.revision_v226.reset import FrozenReset, Predictor, explain
from training.revision_v226.control_replay import isolated_actor, MockWriter
from training.revision_v226.dispatch import Controller, Option, Estimate
from training.revision_v226.journal import Journal, check_complete
from .station_replay import index, source, paired
from . import fixture


class Restricted(FrozenReset):
    def __init__(self):
        super().__init__(Predictor())
        members = paired(self.members)
        self.members = tuple((forecast, new) for forecast, _, new in members)
        self.identity = digest(
            serial(
                [
                    "rw226-I01/reset",
                    self.identity,
                    digest(__file__),
                    digest(fixture.__file__),
                    [fingerprint(head) for _, head in self.members],
                ]
            )
        )


def inputs(row):
    check(row["role"] == "route_fit", "Unauthorized capture")
    ws, wr = source(row, "start-workspace.png"), source(row, "start-wrist.png")
    q, rest = source(row, "motion.npz")
    return Observation22(ws, wr, q, rest, 0, 0)


def verify(obs, d, records, actor, writer):
    ref = dict(
        observation=obs.key(),
        decision=digest(serial(d)),
        chosen=d["selected"],
        writes=writer.calls,
        disposition=d["skill"],
        veto=d["veto"],
    )
    if d["selected"] is None:
        check(
            len(records) == 1 and writer.calls == 0 and d["skill"] == "ABSTAIN",
            "Unreported fallback",
        )
        return ref
    ix = d["selected"]
    check(
        d["skill"] == "GRASP"
        and ix < 7
        and d["selected"] == d["scores"].index(max(d["scores"][:7])),
        "Unexplained goal",
    )
    packet, px, mode = request(obs, Option("GRASP", PANEL[ix]), Ledger(sum(TICKS)), None)
    raw, wire = actor.predict(packet, px, mode)
    proposal = records[1]["data"]
    check(
        wire == d["wire"] == proposal["wire"]
        and d["goal"] == packet.goal.tobytes().hex()
        and raw.tobytes() == np.array(proposal["raw"], "<f4").tobytes(),
        "Actor substitution",
    )
    guard = proposal["guard"]["veto"]
    if guard:
        check(records[-1]["kind"] == "veto" and not writer.calls, "Post-veto write")
    else:
        check(
            writer.calls == 1
            and records[-1]["kind"] == "applied"
            and writer.register.tobytes().hex()
            == proposal["target"]
            == records[-1]["data"]["readback"],
            "Register mismatch",
        )
    estimates = [Estimate(**r) for r in d["estimates"][:7]]
    predicted = explain(estimates)
    check(predicted["nominal"] == ix, "Forecast replay differs")
    return dict(
        **ref,
        raw=digest(raw.tobytes()),
        wire=wire,
        goal=d["goal"],
        guard=guard,
        target=proposal["target"],
        diagnostic=predicted,
    )


@torch.inference_mode()
def audit(folder=None):
    rows = index("route_fit")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    policy = Restricted()
    items = []
    with TemporaryDirectory(prefix="i01-replay-") as tmp, isolated_actor() as actor:
        base = Path(tmp)
        if folder is not None:
            base = Path(folder)
            base.mkdir(parents=True, exist_ok=False)
        for i, r in enumerate(rows):
            obs = inputs(r)
            writer = MockWriter(obs)
            f = base / f"{i:02d}.jsonl"
            with Journal(f, policy.identity) as journal:
                decision = Controller(policy, actor, writer, journal).step(obs)
            records = check_complete(f, policy.identity, journal.head)
            receipt = verify(obs, decision, records, actor, writer)
            items.append(receipt)
    check(len(items) == 42, "Incomplete observation list")
    return dict(
        scope="Frozen fit-role first-tick release preflight. No later observation, seating, motion or evaluation credit.",
        assigned=len(rows),
        parents=len({r["parent"] for r in rows}),
        model=policy.identity,
        actor=actor.identity,
        recorded_task_commands_used=0,
        physical_starts=0,
        seat=False,
        choices=dict(Counter(str(r["chosen"]) for r in items)),
        predicted=sum(r["chosen"] is not None for r in items),
        mock_writes=sum(v["writes"] for v in items),
        items=items,
    )
