"""Repeat the grouped analyses after centering the expectation on a supported response."""

import numpy as np
from training.revision_v22.contracts import check, digest, load, publish, serial
from training.revision_v226_camera.readout import signed
from training.revision_v226_release.model import ARMS
from .protocol import REPORT
from . import score, before, bridge, stable, controls, events

FILE = REPORT / "corrected-reset-metrics.json"


def audit():
    decisions = before.verify_decisions()
    fixed = stable.scores(decisions)
    note = load(stable.FILE)
    check(digest(fixed.tobytes()) == note["corrected_sha"], "Numerical correction drift")
    decisions["menu"].update(scores=fixed.tolist(), actions=note["corrected_choices"])
    crossed = controls.recover()
    delta = 0.0
    for k, state in enumerate(decisions["q"]):
        _, hyp = bridge.predictions(k)
        q = before.scope_arrays(k, state)[0].prod(-1)
        p = hyp[..., :4]
        # All station substitutions share a single response law for each hold.
        for j in range(42):
            updated = stable.expected(p[None], q[:, :, j, None, None, None, :]).mean(1)
            delta = max(delta, float(abs(updated - crossed[k, 0, ..., j]).max()))
            crossed[k, 0, ..., j] = updated
    check(delta <= 1e-14, "Unexpected change in crossing")
    rows = signed(events.TRUTH)["route"]
    result = score.early(rows, decisions, crossed)
    for law, cases in result.items():
        for head, models in cases.items():
            for mode, s in models.items():
                if head in ("constant", "station"):
                    check(
                        s["choice"]["choices"] == [0] * 42
                        and s["repeats"]["common_station"]["ties"] == s["repeats"]["discordant"]
                        and s["across"]["common_station"]["ties"] == s["across"]["discordant"],
                        "A disconnected readout changed with the hand",
                    )
    return dict(
        original=digest(score.FILE),
        corrected=digest(stable.FILE),
        reset=result,
        max_crossed_error=delta,
    )


if __name__ == "__main__":
    out = audit()
    publish(FILE, out)
    print("Common-image controls retain exact ties", out["max_crossed_error"])
