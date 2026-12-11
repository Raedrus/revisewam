"""Skill boundaries for Task 1. Indices always refer to the post-action frame."""
from itertools import groupby

SKILL_BY_PHASE = {
    "Start": "setup",
    "Approach": "pick", "Descend": "pick", "Grasp": "pick", "Lift": "pick",
    "Set carry height": "carry", "Cross divider": "carry",
    "Lower": "place", "Release": "place", "Retreat": "place", "Settle": "place",
}


def skill_segments(phases, result, clean):
    segments = []
    for skill, rows in groupby(phases, key=lambda p: SKILL_BY_PHASE[p["name"]]):
        parts = list(rows)
        outcome = {"setup": None, "pick": result["pick_success"], "carry": result["carry_success"],
                   "place": result["place_success"]}[skill]
        segments.append({"skill": skill, "first_frame": parts[0]["first_frame"],
                         "last_frame": parts[-1]["last_frame"], "phases": [p["name"] for p in parts],
                         "success": outcome, "use_for_behavior_cloning": bool(clean and outcome)})
    return segments
