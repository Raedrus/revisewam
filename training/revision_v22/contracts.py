"""Small immutable contracts shared by the offline and live paths."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from training.revision_v2.contracts import (ROOT, PickupV2, array, check, digest,
                                           load, publish, serial, verify)

HERE = Path(__file__).resolve().parent
OUT = ROOT / "outputs/revision-v22-20261215"
REPORT = ROOT / "reports/revision-v22-20261215"
DESIGN = ROOT / "REVISEWAM_2_2_ARCHITECTURE_DESIGN.md"
FIT_PLAN = ROOT / "plans/revision-v22-wiring-fit.json"
LIVE_PLAN = ROOT / "plans/revision-v22-wiring-live.json"
PANEL = tuple(PickupV2(*pair) for pair in
              ((-12, 13), (0, 13), (12, 13), (12, 17), (22, 13), (32, 13), (32, 17)))


@dataclass(frozen=True, slots=True)
class Observation22:
    workspace: np.ndarray
    wrist: np.ndarray
    history: np.ndarray
    previous: np.ndarray
    tick: int
    exposure: int

    def __post_init__(self):
        for v in self.workspace, self.wrist:
            array(v, (960, 1280, 3), np.uint8)
        array(self.history, (5, 9))
        array(self.previous, (9,))
        check(type(self.tick) is type(self.exposure) is int and
              0 <= self.exposure <= self.tick < self.exposure+3, "Exposure timing")

    def key(self):
        return digest(serial([self.tick, self.exposure]) + self.history.tobytes()
                      + self.previous.tobytes() + self.workspace.tobytes() + self.wrist.tobytes())

    def follows(self, prior, written):
        check(type(prior) is Observation22 and self.tick == prior.tick+1 and
              np.array_equal(self.history[:-1], prior.history[1:]) and
              np.array_equal(self.previous, written), "Broken sensor acknowledgement")
        if self.exposure != self.tick:
            check(self.exposure == prior.exposure and np.array_equal(self.workspace, prior.workspace)
                  and np.array_equal(self.wrist, prior.wrist), "Changed cached frame")


def hashes(paths):
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))}


def publish_once(path, data):
    if not path.exists():
        publish(path, data)
    check(load(path) == data, "Changed sealed record: " + path.name)
