"""Separate, conditional replication of the historical 142 mm pickup regime."""
from pathlib import Path

from .panel import Panel, cells, cli, read, require, verify


class Replication(Panel):
    SEED = 476402
    NAME = "revision-clearance-replication-20261212-v1"
    PLAN = "plans/revision-clearance-replication.md"
    BOUNDS = (.18, 5., 2.3)
    CELLS = [c | {"body_mm": 142 if c["layout"] == "tight" else 104} for c in cells()]

    def schedule(self):
        plan = super().schedule()
        plan["jitter_center"] = [-3.15, 0., -2.95]
        for job in plan["scenes"]:
            job["reset_jitter"] = [round(u + v, 4) for u, v in
                                   zip(job["reset_jitter"], plan["jitter_center"], strict=True)]
        return plan

    def runner_module(self):
        return "training.revision_clearance.replicate"

    def extra_files(self):
        parent = Panel().out
        verify(parent, {"closed.json": "b4697523c059c6c25c632150c968375a4ef44a7ccc6a9862fed1332d061e2f57"})
        require(not read(parent / "closed.json")["gate"]["passed"], "Unexpected previous result")
        verify(parent, read(parent / "precommit.sha256.json"))
        return [Path(__file__).resolve(), parent / "closed.json", parent / "manifest.json"]


if __name__ == "__main__":
    cli(Replication())
