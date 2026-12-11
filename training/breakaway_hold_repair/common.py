"""Paths, fixtures, and immutable inputs for the breakaway hold repair."""
from pathlib import Path
import sys

from training.guide_reversal.protocol import (
    BOUNDS, GOAL, ORIGINAL, PYTHON, ROOT, digest, geometry, read, record_command, seal, verify, write,
)

OUT = ROOT / "outputs/breakaway-hold-repair-v1"
KNOWN = ROOT / "outputs/known-geometry-vq-v1"
A = ROOT / "outputs/pool-a-v1"
ARCHIVE = KNOWN / "prepickup"
PREPARED = ROOT / "outputs/guide-reversal-v1/practice/train"
QUALIFICATION = ROOT / "outputs/guide-reversal-v1/qualification/manifest.json"
SEEDS = (0, 1, 2)
COMMANDS = (-12, 12, 32)
SETTINGS = {key: geometry(24, 35)[key] for key in ("OI", "IO")}
STOP_GAPS = {"free": None, "close": .8, "far": 40.}

# Resolve the measurement helper without adding the mini-pilot's modules to sys.path.
def get_held_offset():
    from importlib.util import module_from_spec, spec_from_file_location

    file = ROOT / "outputs/mini-pilot-v2/held_offset.py"
    spec = spec_from_file_location("archived_hold_measurement", file)
    helper = module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper.held_offset


def log(module):
    record_command(OUT, [PYTHON, "-m", f"training.breakaway_hold_repair.{module}", *sys.argv[1:]])
