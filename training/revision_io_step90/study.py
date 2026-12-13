"""Fresh fixed-condition trial with a passive, write-once PLACE sensor tap."""
from pathlib import Path
from time import time_ns

from training.revision_io_repeat.study import (
    Repeat, Forecast, ROOT, OUT as PREV, geometry, build_runner as frozen_runner,
    read, verify, digest, require, write, cli, COMMANDS,
)
from .endpoints import HZ, N, STEP, signal

HERE = Path(__file__).resolve().parent
REPORT = ROOT / "reports/revision-io-step90-20261213"
OUT = ROOT / "outputs/revision-io-step90-20261213-v1"


def observe_place(place, save):
    def instrument(sense, step, nest, axis, correction):
        count = 0

        def forward(command):
            nonlocal count
            step(command)
            count += 1
            if count == STEP:
                reading = signal(sense()[2].copy(), nest, axis, correction)
                save(dict(**reading, host_ns=time_ns()))

        return place(sense, forward, nest, axis, correction)
    return instrument


def build_runner(engine, plan, job, out, phase):
    runner = frozen_runner(engine, plan, job, out, phase)
    if phase == "execute":
        # One simulator interpreter per scene. traced_branch wraps this tap.
        execute = runner.execute
        active = None

        def bind(command, start, decision_hash):
            nonlocal active
            active = job["branches"][str(command)]
            return execute(command, start, decision_hash)

        def save(record):
            require(active is not None, "Unbound observation")
            write(out / "signals" / f"{active}.json", record)

        runner.execute = bind
        engine.execute_place = observe_place(engine.execute_place, save)
    return runner


def assess(out, rows):
    for j in rows:
        name = j["scene_id"] + ".json"
        a = read(out / "interventions" / ("capture-" + name))
        geometry.verify_geometry(j, a)
        require(a == read(out / "interventions" / ("execute-" + name)), "Geometry drift")
    require(not any(list((out / "interventions").glob(k+"-*")) for k in ("grasp", "arrival")),
            "Unexpected pose log")
    return dict(verified_starts=len(rows))


class Step90(Repeat):
    NAME = OUT.name
    PLAN = "plans/revision-io-step90.md"
    SEED = 477401
    BLOCKS = N
    build_runner = staticmethod(build_runner)
    assess = staticmethod(assess)

    def schedule(self):
        plan = Forecast.schedule(self)
        old = read(PREV / "manifest.json")
        ref = old["scenes"][0]
        require(all(plan[k] == old[k] for k in ("breakaway", "capture", "commands"))
                and plan["capture"]["control_hz"] == HZ, "Changed settings")
        fields = ("layout", "lip", "side", "variant", "guide_mm", "lip_mm",
                  "body_mm", "pickup_condition", "stop_gap_mm", "carry_goal_pose")
        require(all(j[k] == ref[k] for j in plan["scenes"] for k in fields), "Wrong condition")
        require(len({tuple(j["reset_jitter"]) for j in plan["scenes"]}) == N, "Duplicate")
        return plan

    def extra_files(self):
        return super().extra_files() + [HERE / "study.py", HERE / "endpoints.py",
                REPORT / "parent-v1.16.sha256", PREV / "manifest.json", PREV / "closed.json",
                ROOT / "training/revision_io_timing/sensors.py"]

    def runner_module(self):
        return "training.revision_io_step90.study"

    def phase(self, step):
        if step in ("evaluate", "close", "audit"):
            lock = read(OUT / "measurement-lock.json")
            require("before-grades.json" in lock, "Unsealed readings")
            verify(OUT, lock)
        super().phase(step)


if __name__ == "__main__":
    cli(Step90())
