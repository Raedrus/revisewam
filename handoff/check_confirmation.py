"""Check the committed tables and isolate the direct transport factor. Standard library only."""
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/revision-confirmation-20261213"
SCORES = ROOT / "handoff/confirmation_scores.csv"
SOURCE = "outputs/revision-confirmation-20261213-v1/evaluation/decisions.json"
COMMANDS = (-12, 12, 32)
SEEDS = range(3)
ARMS = ("v3", "support_retrieval")


def require(test, message):
    if not test:
        raise ValueError(message)


def extract(path):
    """Export start-only scores from an existing sealed run. No outcomes enter this function."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["scene", "seed", "command", "transport", *ARMS])
    scenes = json.loads(path.read_bytes())["scenes"]
    for sid, scene in sorted(scenes.items()):
        for seed in SEEDS:
            arms = scene["arms"][str(seed)]
            old, new = (arms[k] for k in ARMS)
            require(old["commands_mm"] == new["commands_mm"] == list(COMMANDS), "Order drift")
            require(old["transport"] == new["transport"], "Transport drift")
            for i, cmd in enumerate(COMMANDS):
                writer.writerow([sid, seed, cmd, old["transport"][i], old["seat"][i], new["seat"][i]])
    return buf.getvalue().encode()


def rows(path):
    with path.open(newline="", encoding="utf8") as f:
        yield from csv.DictReader(f)


def verify_files():
    count = 0
    for line in (REPORT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if name.startswith("outputs/") and (name != SOURCE or not path.exists()):
            continue
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, name)
        if name == SOURCE:
            require(extract(path) == SCORES.read_bytes(), "Export differs from sealed scores")
            print("Verified score export against the local decision seal.")
        else:
            count += 1
    print(f"Verified {count} Git-side source and report hashes.")


def main():
    verify_files()
    trials = {}
    for r in rows(REPORT / "attempts.csv"):
        key = (r["scene"], int(r["rep"]), int(r["command"]))
        require(key not in trials and r["seated"] in ("0", "1"), "Invalid attempt")
        trials[key] = int(r["seated"])
    scores = {}
    for r in rows(SCORES):
        key = (r["scene"], int(r["seed"]), int(r["command"]))
        require(key not in scores, "Duplicate score")
        scores[key] = {k: float(r[k]) for k in ("transport", *ARMS)}
        require(all(0 <= x <= 1 for x in scores[key].values()), "Invalid probability")
    require(len(trials) == len(scores) == 1944, "Missing rows")
    starts = list(rows(REPORT / "conditions.csv"))
    require(len(starts) == len({(r["scene"], r["seed"]) for r in starts}) == 648, "Start coverage")
    differences = {i: [] for i in range(1, 37)}
    for seed in SEEDS:
        group = [r for r in starts if int(r["seed"]) == seed]
        require(len(group) == 216, "Seed coverage")
        changes = dict.fromkeys(ARMS, 0)
        total = dict.fromkeys((*ARMS, "transport"), 0)
        opened = changed = 0
        for r in group:
            sid = r["scene"]
            inputs = {c: scores[sid, seed, c] for c in COMMANDS}
            def choose(field, weight=False):
                return max(COMMANDS, key=lambda c: inputs[c][field] * (inputs[c]["transport"] if weight else 1))
            picks = {k: choose(k, True) for k in ARMS}
            require([picks[k] for k in ARMS] == [int(r["before"]), int(r["chosen"])], "Rank drift")
            for k in ARMS:
                changes[k] += choose(k) != picks[k]
            changed += picks[ARMS[0]] != picks[ARMS[1]]
            opened += r["accepted"] == "True"
            require(r["accepted"] == "True" or picks[ARMS[0]] == picks[ARMS[1]], "Fallback drift")
            picks["transport"] = choose("transport")
            counts = {c: sum(trials[sid, rep, c] for rep in range(3)) for c in COMMANDS}
            for k, cmd in picks.items():
                total[k] += counts[cmd]
                if k in ARMS:
                    require(counts[cmd] == int(r[k]), "Actual seats differ")
            differences[int(r["draw"])].append(counts[picks[ARMS[1]]] - counts[picks[ARMS[0]]])
        print(f"Seed {seed} | retrieved {opened}/216 | new choices {changed}/216 | seats {total}")
        print(f"   Changes after dropping only the final transport factor, out of 216 each: {changes}")
    require(all(len(v) == 18 for v in differences.values()), "Draw groups")
    effects = [sum(v)/54 for v in differences.values()]
    delta = mean(effects)
    half = 2.0301079282503425 * stdev(effects) / 6
    print(f"Paired gain {delta:+.2%}, 95% interval [{delta-half:+.2%}, {delta+half:+.2%}] across 36 draws.")


if __name__ == "__main__":
    main()
