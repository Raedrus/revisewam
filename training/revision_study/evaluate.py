"""Validate complete shared command panels before any outcome accounting (§17.2)."""
from dataclasses import dataclass
from itertools import product

from .contracts import COMMANDS


@dataclass(frozen=True, slots=True)
class Execution:
    start: str
    command: int
    trial_id: str
    seated: bool | None


def panel_counts(starts, arms, seeds, executions, choices):
    """Each physical branch counts once across seeds. Reject missing or ambiguous joins."""
    expected = set(product(starts, COMMANDS))
    expected_choices = set(product(starts, arms, seeds))
    if not expected or not expected_choices or set(choices) != expected_choices:
        raise ValueError("Missing or extra model decision")
    panel = {}
    seen = set()
    for item in executions:
        key = (item.start, item.command)
        if key in panel or item.trial_id in seen or not item.trial_id:
            raise ValueError("Duplicate execution")
        if item.seated is not None and type(item.seated) is not bool:
            raise ValueError("Invalid execution verdict")
        panel[key] = item.seated
        seen.add(item.trial_id)
    if set(panel) != expected or any(mm not in COMMANDS for mm in choices.values()):
        raise ValueError("Missing or extra command")
    return dict(executions=len(panel),
                all_failed=[s for s in starts if all(panel[s, mm] is False for mm in COMMANDS)],
                unresolved=[s for s in starts if any(panel[s, mm] is None for mm in COMMANDS)])
