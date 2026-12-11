"""Paths and fixed settings for the grasp-depth study."""
import sys

from training.breakaway_hold_repair_v2.common import (
    A, BOUNDS, COMMANDS, GOAL, HOLDS, KNOWN, ORIGINAL, OUT as V2, PREPARED,
    PYTHON, QUALIFICATION, ROOT, SEEDS, SETTINGS, STOP_GAPS, WINNERS,
    digest, read, record_command, seal, verify, write,
)

OUT = ROOT / "outputs/breakaway-hold-repair-v3"
CANDIDATE_Z_M = (.0165, .0175, .0185)
DEEP_HOLDS = (-12, 12)


def log(module):
    record_command(OUT, [PYTHON, "-m", f"training.breakaway_hold_repair_v3.{module}", *sys.argv[1:]])
