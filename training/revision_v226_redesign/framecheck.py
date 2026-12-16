"""Logging diagnostic only, after evaluation. Never changes a sample or a result."""

from datetime import datetime
import hashlib
import numpy as np
from training.revision_v2.contracts import STRIDE
from training.revision_v22.contracts import check, load, digest
from training.revision_v226_camera.readout import signed
from . import registration as reg, evaluate, protocol as host, metrics, lineage

FILE = reg.REPORT / "render-health.json"


def schedule(frames, ticks, boundaries):
    expected = sorted(set(range(0, ticks + 1, STRIDE)) | set(boundaries.values()))
    return expected, expected == frames


def repeats(crops):
    # A joint crop hash detects a completely repeated observation even across a tick gap.
    seen = {}
    duplicate = []
    adjacent = [[] for _ in range(4)]
    for k, image in enumerate(crops):
        sig = hashlib.sha256(image).digest()
        if sig in seen:
            duplicate.append([seen[sig], k])
        seen[sig] = k
        if k:
            for j in range(4):
                if np.array_equal(crops[k - 1, j], image[j]):
                    adjacent[j].append(k)
    return duplicate, adjacent


def run(replay=False):
    scores = signed(metrics.FILE)
    check(scores["results"]["test"] == digest(evaluate.POST), "Only after evaluation")
    rows = load(reg.REG)["rows"]
    logs = sorted((reg.OUT / "logs").glob("acquire-*.log"))
    messages = [
        (log.name, line)
        for log in logs
        for line in log.read_text(errors="replace").splitlines()
        if "[Error]" in line
    ]
    warnings = []
    for log, line in messages:
        if "OgnSdOnNewFrame" in line and "discarded" in line:
            sec = int(datetime.fromisoformat(line.split()[0].replace("Z", "+00:00")).timestamp())
            warnings.append(dict(log=log, line=line, second=sec, affected=[]))
    notes = []
    census = load(reg.LOCK)["records"]
    for i, (row, proof) in enumerate(zip(rows, census, strict=True)):
        src = proof["source"]
        check(src["state"] == "complete" and src["slot"] == row["slot"], "Incomplete recording")
        folder = lineage.recorded(row)
        check(digest(folder / "seal.json") == src["payload"], "Broken motion lineage")
        seal = load(folder / "seal.json")
        for f in ("motion.npz", "images.npz", "timing.json", "outcome.json"):
            check(digest(folder / f) == seal[f], "Modified recording")
        with np.load(folder / "motion.npz", allow_pickle=False) as trace:
            frames = trace["frames"].tolist()
            ticks = len(trace["targets"])
        with np.load(folder / "images.npz", allow_pickle=False) as rgb:
            crops = rgb["crops"]
        info = load(folder / "outcome.json")
        timing = load(folder / "timing.json")
        expected, ok = schedule(frames, ticks, info["boundaries"])
        check(len(timing["ticks"]) == ticks, "Timing log changed")
        repeated, adjacent = repeats(crops)
        notes.append(
            dict(
                attempt=i + 1,
                slot=row["slot"],
                count=len(crops),
                expected=len(expected),
                cadence=ok and len(frames) == len(crops),
                repeated=repeated,
                adjacent=[len(v) for v in adjacent],
            )
        )
        for alarm in warnings:
            begin = alarm["second"] * 10**9
            end = begin + 10**9
            if not (src["begun"] < end and src["finished"] >= begin):
                continue
            # The wall-clock log has second precision. Anchor at the acquisition claim
            # and allow a full extra second each side. No assumption of sensor identity.
            offset = src["begun"] - timing["begun"]
            window = [
                k + 1
                for k, (a, b) in enumerate(timing["ticks"])
                if b + offset >= begin - 10**9 and a + offset <= end + 10**9
            ]
            alarm["affected"].append(
                dict(
                    attempt=i + 1,
                    window=[min(window), max(window)] if window else None,
                    camera_ticks=frames,
                    adjacent=[[frames[k] for k in group] for group in adjacent],
                    boundaries=info["boundaries"],
                    elapsed_ticks=ticks,
                )
            )
    report = dict(
        scope="Post-scoring camera diagnostic. An intact cadence and different crops cannot prove real exposure time. No exclusions.",
        study=digest(metrics.FILE),
        lineage=digest(reg.LOCK),
        stride=STRIDE,
        logs={p.name: digest(p) for p in logs},
        errors=[line for log, line in messages],
        alarms=warnings,
        records=notes,
        frames=sum(x["count"] for x in notes),
        mismatched=sum(not x["cadence"] for x in notes),
        duplicate=sum(len(x["repeated"]) for x in notes),
    )
    host.write(FILE, report, scores["stamp"], replay)
    print(
        "Observed camera events, schedule mismatches, repeated full packets",
        report["frames"],
        report["mismatched"],
        report["duplicate"],
    )


if __name__ == "__main__":
    run()
