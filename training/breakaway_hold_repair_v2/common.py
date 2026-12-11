"""Fixed paths and configuration for the four-hold study."""
import sys

from training.breakaway_hold_repair.common import (
    A, ARCHIVE, BOUNDS, COMMANDS, GOAL, KNOWN, ORIGINAL, PREPARED, PYTHON, QUALIFICATION, ROOT, SEEDS,
    SETTINGS, STOP_GAPS, digest, get_held_offset, read, record_command, seal, verify, write,
)

V1 = ROOT / "outputs/breakaway-hold-repair-v1"
OUT = ROOT / "outputs/breakaway-hold-repair-v2"
HOLDS = (-34, -12, 12, 32)
WINNERS = {"OI": -12, "IO": 12}


def log(module):
    record_command(OUT, [PYTHON, "-m", f"training.breakaway_hold_repair_v2.{module}", *sys.argv[1:]])
