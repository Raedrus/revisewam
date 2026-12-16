"""Historical 2.2.5B routing audit, stopped at the first PLACE selection.

No grading, reviewer, terminal image, trajectory endpoint or training input.
An observation is consumed only from the current RGB frame and previous writes.
The independent roster is used for integrity and post-replay grouping only.
"""
from collections import Counter, deque
import json

import cv2
import numpy as np

from training.revision_v2.contracts import ROOT, TICKS, check, digest, load, serial
from training.revision_v2.handoff import arrival
from training.revision_v2.sensors import tip_pose
from training.revision_v22.contracts import Observation22
from .route_effects import SKILLS, compare, from_forecasts, probabilities

REPORT = ROOT/"reports/revision-v225-20261215/matched"
STORE = ROOT/"outputs/revision-v225-20261215/v225-continuous"
MODEL = "fa716e2b47739f4a7a81f539f75282162f9d1698c34b891a9d2c4fd3e84746d0"
ROSTER = "34740226c0b3c305497468f5aea53049fd892d5cf11c91104aa07de5d8d196d2"
SEALS = "766a8e40deed1ad2d4f71c2711fcf6df8bb9093fbd8ef14c2f5c8b4f6f3d7ae9"
PARENT = "875c6728272bc05daaa4bb45ba0d827bcd4fd51f005f9f1d1a58dfecbe24620e"
# Mean of frozen router.floor[2] across 22501/22502/22503 in PARENT.
# No checkpoint memories or other episodes are loaded during route replay.
PLACE_FLOOR = 0.10175255686044693
ARMS = ("matched", "direct", "swapped", "parent")


class Frames:
    """Decode forward only. Verify the entire observation before using its wrist."""
    def __init__(self, folder):
        self.video = cv2.VideoCapture(str(folder/"sensors.mkv"), cv2.CAP_FFMPEG,
                                      [cv2.CAP_PROP_N_THREADS, 1])
        check(self.video.isOpened(), "Missing native sensor stream")
        self.pos = -1

    def admitted(self, index, tick, history, previous, observation):
        q = history[-1]
        # Necessary encoder predicates of the unchanged arrival instrument.
        if not (.018 <= float(q[7] + q[8]) <= .030 and abs(tip_pose(q)[0][2]-.09) <= .010):
            return False
        check(index > self.pos and len(history) == 5, "Missing causal exposure")
        while self.pos < index:
            check(self.video.grab(), "Missing RGB frame")
            self.pos += 1
        ok, bgr = self.video.retrieve()
        check(ok, "Undecodable RGB frame")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        o = Observation22(rgb[:960], rgb[960:], np.asarray(history, np.float32), previous,
                          tick, tick)
        check(o.key() == observation, "Wrong wrist frame or sensor prefix")
        return arrival(o.wrist, q) is True


def _decisions(stream):
    """Yield the decision before fetching its proposal, write, or any subsequent data."""
    head = MODEL
    expected, tick, previous, event = "decision", 0, None, None
    history = deque(maxlen=5)
    applied = None
    for seq, line in enumerate(stream):
        row = json.loads(line)
        check(row["prev"] == head and row["seq"] == seq and row["tick"] == tick
              and row["kind"] == expected, "Broken historical decision chain")
        head = digest(line.rstrip(b"\n"))
        data = row["data"]
        if expected == "decision":
            check(data["model"] == MODEL and data["tick"] == tick, "Unbound decision")
            yield data, previous, event, tuple(history), applied
            previous = data["skill"]
            decision = digest(serial(data))
            expected = "proposal"
        elif expected == "proposal":
            event = 2-int(np.argmax(data["raw"][64:67][::-1]))
            check(data["receipt"] == decision and not data["guard"]["veto"]
                  and event == data["guard"]["event"] and event in (0, 1),
                  "Invalid prior proposal or event")
            target = data["target"]
            expected = "applied"
        else:
            check(data["target"] == target, "Missing prior readback")
            applied = np.array(target, np.float32)
            history.append(np.array(data["q"], np.float32))
            expected = "decision"
            tick += 1


def _pair(carry, d):
    detail = d["details"]
    members = detail["route"]
    result = compare(from_forecasts(carry, detail["place"], members))
    error = max(float(np.abs(np.asarray(result["values"]) -
                        [r["value"][7:9] for r in members]).max()),
                float(np.abs(np.asarray(result["scores"]["full"]) - d["scores"][7:9]).max()))
    check(error <= 1e-6 and result["choices"]["full"] == d["skill"]
          and d["selected"] == 7 + SKILLS.index(d["skill"]), "Routing replay disagreement")
    return dict(tick=d["tick"], observation=d["observation"], error=error,
                choices=result["choices"], scores=result["scores"])


def _replay(folder):
    frames = Frames(folder)
    index, carry, issued = -1, None, 0
    counts, pairs = Counter(), []
    try:
        with (folder/"decisions.jsonl").open("rb") as stream:
            for d, previous, event, history, applied in _decisions(stream):
                tick = d["tick"]
                if d["fresh"]:
                    index += 1
                    usable = {0 if i < 7 else i-6 for i, v in enumerate(d["veto"]) if v is None}
                    counts["multi_skill_before_place"] += int(len(usable) > 1)
                if previous == "CARRY":
                    if not d["fresh"]:
                        check(event == 0 and d["skill"] == "CARRY" and d["resume"]
                              and d["veto"][7:] == [None, "stale_entry"], "Invalid cached continuation")
                        counts["cached_continuations"] += 1
                    else:
                        check(carry is not None and 0 < issued < TICKS[1], "Absent CARRY invocation")
                        route = d["details"]["route"]
                        preference = probabilities([r["preference"] for r in route], (3, 4))
                        sensor = frames.admitted(index, tick, history, applied, d["observation"])
                        place = ("sensor_entry" if not sensor else "outside_support"
                                 if preference[:, 2].mean() < PLACE_FLOOR else None)
                        carry_veto = "already_used" if event == 1 else None
                        check(d["veto"][7:] == [carry_veto, place] and
                              all(reason == "already_used" for reason in d["veto"][:7]),
                              "Reconstructed eligibility differs")
                        if event == 1:
                            check(place is None and d["skill"] == "PLACE" and not d["resume"],
                                  "Changed forced entry")
                            counts["finish_then_place"] += 1
                        elif place is None:
                            pairs.append(_pair(carry, d))
                            check(d["resume"] == (d["skill"] == "CARRY"), "Invocation substitution")
                            counts["warm_continue" if d["resume"] else "early_switch"] += 1
                        else:
                            check(d["skill"] == "CARRY" and d["resume"], "No lawful continuation")
                            counts[place] += 1
                if d["skill"] == "PLACE":
                    check(previous == "CARRY" and d["fresh"], "Unregistered PLACE entry")
                    break
                if d["skill"] == "CARRY":
                    if not d["resume"]:
                        check(previous == "GRASP" and event == 1 and d["fresh"] and carry is None,
                              "Unexpected cold or repeated CARRY entry")
                        carry = tuple(v["payoff"] for v in d["details"]["carry"])
                        probabilities(carry, (3,))
                    issued += 1
            else:
                raise ValueError("Missing PLACE entry")
    finally:
        frames.video.release()
    # Integrity check only, outside scoring. No suffix is parsed for model input.
    check(digest(folder/"decisions.jsonl") == load(folder/"seal.json")["decisions.jsonl"],
          "Altered journal")
    return counts, pairs


def _summary(trials):
    totals = sum((c for c, rows in trials), Counter())
    rows = [r for c, items in trials for r in items]
    check(rows, "No competing skills")
    methods = rows[0]["choices"]
    differences = {k: sum(r["choices"][k] != r["choices"]["full"] for r in rows)
                   for k in methods if k != "full"}
    # Later observed prefixes after a hypothetical switch cannot be treated as
    # a realized counterfactual trajectory. Count each affected attempt once.
    affected = {k: sum(any(r["choices"][k] != r["choices"]["full"] for r in items)
                       for _, items in trials) for k in differences}
    return dict(attempts=len(trials), competing=len(rows), **dict(totals),
                max_absolute_error=max(r["error"] for r in rows),
                changed_prefixes=differences, changed_attempts=affected,
                competing_attempts=sum(bool(items) for _, items in trials),
                pair_digest=digest(serial(rows)))


def audit():
    check(digest(REPORT/"bundle.json") == MODEL and digest(REPORT/"jobs.json") == ROSTER
          and digest(REPORT.parent/"release-bundle.json") == PARENT, "Historical model or roster drift")
    roster = load(REPORT/"jobs.json")["rows"]
    seals = {r["slot"]: digest(STORE/r["slot"]/"seal.json") for r in roster}
    check(len(seals) == len(roster) == 32 and digest(serial(seals)) == SEALS, "Historical seal drift")
    grouped = {arm: [] for arm in ARMS}
    early = []
    for r in roster:
        result = _replay(STORE/r["slot"])
        grouped[r["arm"]].append(result)
        for row in result[1]:
            if row["choices"]["full"] == "PLACE":
                early.append(dict(arm=r["arm"], draw=r["draw"], fixture=r["layout"], **row))
    check(all(len(v) == 8 for v in grouped.values()), "Missing historical controls")
    arms = {k: _summary(v) for k, v in grouped.items()}
    combined = _summary([t for trials in grouped.values() for t in trials])
    check((arms["matched"]["competing"], arms["matched"]["early_switch"]) == (26, 2)
          and (combined["competing"], combined["early_switch"]) == (117, 4),
          "Historical control regression")
    return dict(scope="Historical causal routing arithmetic only, ending at first PLACE selection",
                roster=ROSTER, model=MODEL, seals=SEALS, arms=arms, combined=combined,
                early=early, independent_cold_entries=0, interrupted_trials=0,
                attribution="Frozen predictions held fixed within a prefix. No unexecuted alternative outcomes.",
                metric="Changed local winners, with each affected attempt counted at most once per comparison",
                physical_benefit="unidentified", gate_only="preference_only",
                availability_only=["continue_until_finish", "switch_when_available"])


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))
