"""Trusted host only. Instrument, enrollment and execution remain outside the model."""

from contextlib import contextmanager
from pathlib import Path
import torch

from training.revision_v22.contracts import ROOT, load, digest, check
from training.revision_v226 import provenance

PLAN = ROOT / "plans/revision-v226-integration-offline.json"
PIN = "16f3227bdb7f536fbe91ded443d72c2ce3f4da88f757720855343c964dc5dfaa"
REPORT = ROOT / "reports/revision-v226-integration-20261216"
HERE = Path(__file__).resolve().parent


def plan():
    check(digest(PLAN) == PIN, "Changed scope")
    note = load(PLAN)
    check(not any(note["authority"].values()), "No live authority")
    for name, sha in note["inputs"].items():
        check(digest(ROOT / name) == sha, "Predecessor changed " + name)
    from handoff.check_v226 import manifest

    manifest()
    return note


@contextmanager
def isolated_rng(seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        yield


def register_history():
    note = plan()
    audit = provenance.audit()
    check(
        audit == load(ROOT / "reports/revision-v226-20261216/provenance.json"),
        "Role history changed",
    )
    for role in ("B_old_fit", "route_fit"):
        check(audit["practice"][role]["records"] == note["historical"][role], "Incomplete roster")
    return audit
