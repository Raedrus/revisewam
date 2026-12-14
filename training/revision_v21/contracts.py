"""Development identities and sensor packets. No simulation dependency."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from training.revision_v2.contracts import ROOT, OUT as OLD, array, check, digest, load, publish

HERE = Path(__file__).parent
OUT = ROOT/"outputs/revision-v21-20261214"
REPORT = ROOT/"reports/revision-v21-20261214"
PLAN = ROOT/"plans/revision-v21-place.json"
DESIGN = ROOT/"REVISEWAM_2_1_ARCHITECTURE_DESIGN.md"
PARENT = OLD/"actors/bc05"


def once(path, data):
    if not path.exists():
        try:
            publish(path, data)
        except FileExistsError:
            pass
    check((path.read_bytes() if isinstance(data,bytes) else load(path)) == data, "Receipt changed "+str(path))


@dataclass(frozen=True, slots=True)
class Observation21:
    workspace: np.ndarray
    wrist: np.ndarray
    history: np.ndarray
    previous: np.ndarray
    tick: int
    exposure: int
    valid: tuple = (True, True, True, True, True)

    def __post_init__(self):
        array(self.history,(5,9))
        array(self.previous,(9,))
        for view in (self.workspace, self.wrist):
            array(view,(960,1280,3),np.uint8)
        check(type(self.tick) is int and type(self.exposure) is int and
              0 <= self.exposure <= self.tick < self.exposure+3, "Noncausal sensor observation")
        check(self.valid == (True,)*5, "Incomplete history")

    @property
    def age(self):
        return self.tick-self.exposure
