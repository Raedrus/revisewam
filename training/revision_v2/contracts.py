"""Sensor-side contracts. No simulator or teacher imports."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
OUT = ROOT / "outputs/revision-v2-20261214"
REPORT = ROOT / "reports/revision-v2-20261214"
SPEC = ROOT / "REVISEWAM_2_0_ARCHITECTURE_DESIGN.md"
SPEC_SHA = "dd231b670262ce9c2dace978d174a3c88123c2f81ea96b22f1f7001b3f124486"
GOALS = ((-12,13), (12,13), (32,13), (0,13), (22,13), (12,17), (32,17))
DEST = (.340, .115, 0.)
SKILLS = ("grasp", "carry", "place")
TICKS = (480, 260, 370)
WINDOW = 5
HORIZON = 8
STRIDE = 3


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def serial(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(x):
    if isinstance(x, bytes):
        return hashlib.sha256(x).hexdigest()
    with open(x, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(Path(p).read_bytes())


def publish(path, data):
    """Write once. Hardlink to prohibit a concurrent replacement."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("."+path.name+f".{os.getpid()}.pending")
    with temp.open("xb") as f:
        f.write(data if isinstance(data, bytes) else serial(data))
        f.flush()
        os.fsync(f.fileno())
    os.link(temp, path)
    temp.unlink()


def verify(root, hashes):
    for name, expected in hashes.items():
        check(digest(root/name) == expected, f"Digest mismatch {name}")


def array(a, shape, dtype=np.float32):
    check(isinstance(a,np.ndarray) and a.shape==shape and a.dtype==dtype and
          np.isfinite(a).all(), f"Expected finite {dtype} {shape}")
    return a


@dataclass(frozen=True)
class PickupV2:
    x: float
    z: float

    def __post_init__(self):
        check(all(type(x) in (float,int) for x in (self.x,self.z)) and
              -12 <= self.x <= 32 and 13 <= self.z <= 17, "Invalid pickup intent")

    def normalized(self):
        return np.array([(self.x-10)/22, (self.z-15)/2],np.float32)


def fingers(q, ticks, exposure):
    array(q,(WINDOW,9))
    check(np.array_equal(ticks, np.arange(exposure-4,exposure+1)), "Broken hand window")
    lr = q[:,7:]
    return np.column_stack((lr[1:], lr[1:].sum(1), np.diff(lr,axis=0)))


@dataclass(frozen=True, slots=True)
class ControlV2:
    """Minimal pre-action packet. Views are uint8 RGB resized crops."""
    q: np.ndarray
    previous: np.ndarray
    wrist: np.ndarray
    workspace: np.ndarray
    tick: int
    observed: int
    stage: int
    goal: np.ndarray

    def __post_init__(self):
        array(self.q,(5,9))
        array(self.previous,(9,))
        for v in (self.wrist,self.workspace):
            array(v,(128,128,3),np.uint8)
        check(type(self.tick) is int and type(self.observed) is int and
              0 <= self.observed <= self.tick < self.observed+STRIDE, "Timing")
        check(type(self.stage) is int and 0<=self.stage<3, "Bad skill")
        array(self.goal,(6,) if self.stage==0 else (3,))

