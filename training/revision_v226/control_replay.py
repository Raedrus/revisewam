"""No-motion diagnostics. Only the two start images, causal q window and rest
target are read per capture. No recorded action, outcome, or file identifier
is provided to the policy or decoder. The writer and next q are synthetic.
"""
from contextlib import contextmanager
from dataclasses import replace
import json
from multiprocessing import Pipe
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from training.revision_v2.contracts import ROOT, check, digest, serial
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.features import wrist_points
from training.revision_v2.isolation import assemble
from training.revision_v2.policy import pack
from training.revision_v2.sensors import pickup_frame
from training.revision_v21.invocation import START, CONTINUE, WIDTH
from training.revision_v22.contracts import Observation22, PANEL
from training.revision_v22.controller import bounded
from training.revision_v22.invocation import request
from training.revision_v22.planning import Ledger
from . import boundary
from .dispatch import Controller, Estimate, Option
from .journal import Journal, Receipt, check_complete

CAPTURES = ROOT / "outputs/revision-v225-20261215/v225-continuous"
BC05 = ROOT / "outputs/revision-v2-20261214/actors/bc05"
P1 = ROOT / "outputs/revision-v225-20261215/p1"
MOTOR = ROOT / "training/revision_v21/invocation.py"
PIN = ("691752e4691d87c358f2857482caaf1c4369defda4effde8b945ee91eb30633f",
       "5accaab4619318f1436ef6811f5b89d277e4d791b7e97b0769b2be16579a6913",
       "617fd41987904412362c0dfc8ede769845e444823a6200bc11fcd92e49c04fc5")


class _Client:
    identity = digest("".join(PIN).encode())

    def __init__(self, channel):
        self.channel = channel

    def predict(self, packet, pixels, mode):
        wire = bytes([mode]) + pack(packet, pixels)
        self.channel.send_bytes(wire)
        check(self.channel.poll(30), "Decoder timeout")
        raw = np.frombuffer(self.channel.recv_bytes(4*WIDTH), "<f4")
        check(raw.shape == (WIDTH,) and np.isfinite(raw).all(), "Invalid worker output")
        return raw, digest(wire)


@contextmanager
def isolated_actor():
    """Use the unchanged read-isolated v21 order-independent invocation worker."""
    check(tuple(digest(p) for p in (BC05/"bundle.json", P1/"bundle.json", MOTOR)) == PIN,
          "Changed BC05/P1 or invocation worker")
    with TemporaryDirectory(prefix="v226-motor-") as tmp:
        d = Path(tmp)
        base = assemble(d, BC05)
        for src in [MOTOR, *(MOTOR.parent/name for name in ("__init__.py", "actors.py", "events.py")),
                    ROOT/"training/revision_v2/feedback.py"]:
            dst = d/src.relative_to(ROOT)
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dst)
        weights = d/"p1"
        for name in ["bundle.json", *json.loads((P1/"bundle.json").read_bytes())]:
            dst = weights/name
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(P1/name, dst)
        parent, child = Pipe()
        env = {**os.environ, "PYTHONPATH": tmp, "PYTHONNOUSERSITE": "1"}
        proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", "training.revision_v21.invocation",
                                 str(child.fileno()), str(base), str(weights)],
                                cwd=d, env=env, pass_fds=(child.fileno(),))
        child.close()
        try:
            check(parent.poll(120) and parent.recv_bytes() == "".join(PIN).encode(),
                  "Decoder handshake failed")
            yield _Client(parent)
        finally:
            try:
                if proc.poll() is None:
                    parent.send_bytes(b"")
            finally:
                parent.close()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            check(proc.returncode == 0, "Failed decoder shutdown")


def observations():
    paths = sorted(p for p in CAPTURES.iterdir() if p.is_dir())
    check(len(paths) == 32, "Incomplete historical captures")
    for p in paths:
        views = [cv2.cvtColor(cv2.imread(str(p/f"start-{name}.png")), cv2.COLOR_BGR2RGB)
                 for name in ("workspace", "wrist")]
        with np.load(p/"motion.npz", allow_pickle=False) as m:
            yield Observation22(*views, m["initial"], m["rest"], 0, 0)


class MockWriter:
    """A mock register and stationary next sample. No target is sent to hardware."""
    def __init__(self, obs):
        self.obs = obs
        self.calls = 0
        self.register = np.empty(9, np.float32)

    def __call__(self, tick, proposal, target):
        self.calls += 1
        o = self.obs
        self.register[:] = np.frombuffer(target, "<f4")
        history = np.vstack((o.history[1:], o.history[-1]))
        self.obs = Observation22(o.workspace, o.wrist, history, self.register.copy(), tick+1, tick+1)
        return Receipt(tick, proposal, self.register.tobytes(), self.obs)


class Probe:
    """A deterministic software fixture for the restricted input, never fitted."""
    identity = digest(b"v226-local-pixel-probe-v1")

    @staticmethod
    def restricted(pickup, goal):
        # A change anywhere in these two restricted crops is independently detected
        # by byte comparison below, even if it happens to preserve the probe value.
        occupancy = float(pickup.views.mean()/255.)
        dx, dz = np.frombuffer(goal, "<f4")[-2:].astype(float)
        return dict(transport=float(.5 + .25*occupancy - .1*dx**2 - .05*dz**2),
                    mixture=[occupancy, 1.-occupancy])

    def evaluate(self, obs, ledger, options, goals, pickup):
        for opt, goal in zip(options, goals, strict=True):
            if opt.intent and goal and pickup:
                f = self.restricted(pickup, goal)
                yield Estimate(f["transport"], None, f)
            else:
                yield Estimate(None, "probe_not_applicable", {})


def _locality(o):
    a = boundary.localize(o)
    center, axis = pickup_frame(o.workspace, o.wrist, o.history[-1])
    check(np.array_equal(a.center, center) and np.array_equal(a.axis, axis)
          and np.array_equal(a.pixels, wrist_points(o.wrist)), "Legacy sensor parity")
    goals = tuple(a.goal(k) for k in PANEL)
    check(all(g == grasp_goal(dict(tab_xyz=center, tab_axis=axis), k).tobytes()
              for g, k in zip(goals, PANEL, strict=True)), "Legacy goal parity")
    changed = replace(o, workspace=o.workspace.copy())
    changed.workspace[324:424, 821:921] = (255, 128, 0)
    try:
        pickup_frame(changed.workspace, changed.wrist, o.history[-1])
    except ValueError:
        legacy_rejected = 1
    else:
        legacy_rejected = 0
    b = boundary.localize(changed)
    check(a.center == b.center and a.axis == b.axis and np.array_equal(a.views, b.views)
          and np.array_equal(a.pixels, b.pixels) and goals == tuple(b.goal(k) for k in PANEL)
          and all(Probe.restricted(a, g) == Probe.restricted(b, g) for g in goals),
          "Station leakage")
    return changed, legacy_rejected


def _downstream_replay(actor, o):
    """Synthetic decoder parity only. Never submitted as a supported policy choice."""
    results = {}
    for skill, members in (("CARRY", 1), ("PLACE", 3)):
        packet, pixels, _ = request(o, Option(skill), Ledger(2), None)
        passes = []
        for _ in range(2):
            raw, _ = actor.predict(packet, pixels, START)
            target, guard = bounded(packet.q[-1], raw, 0)
            memories = raw[88:88+members*64].reshape(members, 64)[:, :40]
            check(len({h.tobytes() for h in memories}) == members, "Merged member states")
            trace = [digest(raw.tobytes())]
            if guard["event"] == 0:
                q = np.vstack((packet.q[1:], packet.q[-1]))
                prior = replace(packet, q=q, previous=target, tick=1)
                nxt, _ = actor.predict(prior, pixels, CONTINUE)
                trace.append(digest(nxt.tobytes()))
            passes.append(trace)
        check(passes[0] == passes[1], "Inconsistent cold decoder replay")
        results[skill] = dict(members=members, raw=passes[0])
    return results


def run(policy=None, *, journal_dir=None):
    """Optionally retain full exclusive journals. Compact receipts omit wall-clock data."""
    policy = Probe() if policy is None else policy
    receipts, legacy_rejected = [], 0
    with isolated_actor() as actor, TemporaryDirectory(prefix="v226-journal-") as tmp:
        directory = Path(tmp)
        if journal_dir is not None:
            directory = Path(journal_dir)
            directory.mkdir(parents=True, exist_ok=False)
        for i, o in enumerate(observations()):
            if i == 0:
                synthetic = _downstream_replay(actor, o)
            changed, rejected = _locality(o)
            legacy_rejected += rejected
            writer = MockWriter(o)
            path = directory/f"{i:02d}.jsonl"
            with Journal(path, policy.identity) as book:
                ctl = Controller(policy, actor, writer, book, budget=1)
                d = ctl.step(o)
                check(d["skill"] == "GRASP" and writer.calls == 1, "Missing mock write")
                stop = ctl.step(writer.obs)
                check(stop["skill"] == "STOP" and writer.calls == 1, "Uncharged budget")
            records = check_complete(path, policy.identity, book.head)
            proposal = records[1]["data"]
            pick = Option("GRASP", PANEL[d["selected"]])
            p, pixels, mode = request(o, pick, Ledger(1), None)
            check(mode == START and d["goal"] == p.goal.tobytes().hex(), "Wrong goal")
            # Independent fresh legacy construction and second worker evaluation.
            raw, key = actor.predict(p, pixels, mode)
            check(key == d["wire"] and raw.tobytes() == np.asarray(proposal["raw"], "<f4").tobytes(),
                  "Actor replay differs")
            if type(policy) is Probe:
                alt = MockWriter(changed)
                patch_path = directory/f"{i:02d}-patch.jsonl"
                with Journal(patch_path, policy.identity) as log:
                    test = Controller(policy, actor, alt, log, budget=1).step(changed)
                check_complete(patch_path, policy.identity, log.head)
                check(alt.calls == 1 and all(test[k] == d[k] for k in
                      ("menu", "veto", "estimates", "selected", "wire"))
                      and alt.register.tobytes() == writer.register.tobytes(), "Pickup admission drift")
            receipts.append(dict(observation=d["observation"], winner=d["options"][d["selected"]],
                                 wire=key, decision=digest(serial(d)), goal=d["goal"],
                                 raw=digest(raw.tobytes()), target=proposal["target"]))
            if journal_dir is not None:
                receipts[-1]["head"] = book.head
                if type(policy) is Probe:
                    receipts[-1]["patch_head"] = log.head
    cohort = digest(serial(sorted(r["observation"] for r in receipts)))
    check(cohort == "29d328b1ea0abf7f9ef383614277c3bdb3ba30a10c36ec0244d1907ccab18161",
          "Historical sensor cohort changed")
    return dict(scope="Offline first tick only, synthetic writer and next sample",
                model=policy.identity, actor=actor.identity, captures=len(receipts), cohort=cohort,
                legacy_rejected_orange=legacy_rejected, nominal_localization_parity=len(receipts),
                exact_anchor_goals=len(receipts)*len(PANEL), isolated_grasp_replays=len(receipts),
                unchanged_orange_localization_and_probe=len(receipts),
                unchanged_orange_dispatch=len(receipts) if type(policy) is Probe else None,
                synthetic_decoder_only=synthetic, physical_writes=0, qualified=False, receipts=receipts)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
