"""Cross-check the primitive factors from the two independent sensor control journals."""

import numpy as np
from training.revision_v22.contracts import check, publish, digest
from training.revision_v226_camera.readout import signed
from training.revision_v226_transfer import dispatch as original
from . import study, replay, menus

FILE = study.REPORT / "factor-check.json"


def recorded(folder, scope, receipt, i):
    journal = original.check_complete(
        folder / f"{i:02d}.jsonl", scope["model"], receipt["heads"][i]
    )
    d = journal[0]["data"]
    check(
        len(journal) == 3 and journal[-1]["kind"] == "applied" and d["skill"] == "GRASP",
        "Unfinished mock",
    )
    check(
        d["observation"] == receipt["records"][i]["observation"]
        and d["scores"][:7] == receipt["records"][i]["scores"],
        "Wrong journal",
    )
    return d


def audit():
    new, prior = signed(replay.FILE), signed(original.RESULT)
    cfg, old = signed(replay.LOCK), signed(original.LOCK)
    prepared, previous = menus.verify()
    folds = [menus.fold(k, row, previous) for k, row in enumerate(prepared["responses"])]
    errors = dict(parent=0.0, nested=0.0, readout=0.0, score=0.0)

    def compare(name, left, right, threshold):
        delta = float(np.abs(left - right).max())
        check(np.isfinite(delta) and delta <= threshold, f"{name} error {delta}")
        errors[name] = max(errors[name], delta)

    for i in range(42):
        a = recorded(original.PATH, old, prior, i)
        b = recorded(replay.JOURNAL, cfg, new, i)
        check(
            a["observation"] == b["observation"]
            and a["goals"][:7] == b["goals"][:7]
            and len(set(b["goals"][:7])) == 7,
            "Different input or goal",
        )
        check(a["actor"] == b["actor"], "Changed actor")
        for j in range(7):
            values = []
            locked = b["estimates"][j]["forecast"]
            check(locked["endpoint"] == "release_only", "Endpoint drift")
            for k, (f, g, fold) in enumerate(
                zip(a["estimates"][j]["forecast"]["factors"], locked["factors"], folds, strict=True)
            ):
                p, r, q, _, mask, rate = fold
                m = np.asarray(g["mass"]).reshape(3, 4, 2)
                check(
                    f["survival"] == g["survival"] == rate
                    and (m >= 0).all()
                    and (m[:, ~mask] == 0).all(),
                    "Invalid mass",
                )
                base = np.asarray(f["mass"])
                compare("parent", m.sum(-1), base / base.sum(-1, keepdims=True), 1e-12)
                law = r[:, menus.ARMS.index("scene"), i, j]
                coarse = p[0, :, i, j]
                product = (coarse / coarse.sum(-1, keepdims=True))[..., None] * (
                    law / law.sum(-1, keepdims=True)
                )
                compare("nested", m, product, 1e-6)
                ow = np.asarray(g["ow"])
                check(
                    ow.shape == (8, 2)
                    and ((ow > 0) & (ow < 1)).all()
                    and g["ow"] == b["estimates"][0]["forecast"]["factors"][k]["ow"],
                    "Candidate entered readout",
                )
                payoff = ow.prod(-1).reshape(4, 2)
                compare("readout", payoff, q[0, :, i], 1e-6)
                values.extend((rate * (m * payoff).sum((1, 2))).tolist())
            check(len(values) == 12, "Missing members")
            compare("score", np.mean(values), b["scores"][j], 1e-14)
    return dict(
        parent=digest(original.RESULT),
        decisions=digest(replay.FILE),
        equal_goal_sets=42,
        scores=42 * 7,
        members=42 * 7 * 12,
        max_errors=errors,
    )


if __name__ == "__main__":
    result = audit()
    publish(FILE, result)
    print(result)
