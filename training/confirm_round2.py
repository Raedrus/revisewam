"""Confirm the frozen policy on fresh independent layouts, recording exact artifact hashes."""
import hashlib
import json

from .confirmation_layouts import confirmation_layouts
from .rollout_panel import panel
from .round2 import DATA, RUN


def main():
    frozen = json.loads((RUN / "frozen_policy.json").read_text())
    test = json.loads((RUN / frozen["mode"] / "test" / "summary.json").read_text())
    assert test["layouts"] == 7
    selected = json.loads((RUN / "selected.json").read_text())
    files = [RUN / selected["checkpoint"]]
    if frozen["mode"] != "native":
        files.append(RUN / "prior.npz")
    code = ["training/eval_round2.py", "training/motion_prior.py", "training/round2.py"]
    files.extend(RUN.parents[1] / f for f in code)
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    assert hashes[selected["checkpoint"]] == selected["sha256"]
    make_key = lambda t: (*t["cube_offset_xy_m"], *t["pad_offset_xy_m"], t["wall_height_m"])
    old = {make_key(t) for t in json.loads((DATA / "plan.json").read_text())}
    new = {make_key(t) for t in confirmation_layouts()}
    assert len(new) == 24 and old.isdisjoint(new)
    receipt = dict(frozen, sha256=hashes, independent_seed=827345, fresh_layouts=len(new), repeated_training_or_evaluation_layouts=len(old & new))
    (RUN / "confirmation_freeze.json").write_text(json.dumps(receipt, indent=2)+"\n")
    panel(frozen["mode"], "confirmation")


if __name__ == "__main__":
    main()
