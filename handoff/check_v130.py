"""Audit the committed Phase 3C tables without loading weights or simulator outputs."""
import csv
import hashlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/revision-selective-20261213"
PROTECTED = {"IO_free", "OI_free", "IO_close", "IO_4"}
CORE = PROTECTED | {"IO_16", "OI_16"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(name):
    with (REPORT / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    verified = 0
    for line in (REPORT / "SHA256SUMS").read_text().splitlines():
        expected, path = line.split("  ", 1)
        if path.startswith("outputs/"):
            continue
        require(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected,
                f"Source or report changed: {path}")
        verified += 1
    print(f"Matched {verified} Git-side Phase 3C hashes. Raw output checks require the companion.")
    attempts = rows("attempts.csv")
    branch = {(a["scene"], a["rep"], int(a["command"])): int(a["seated"]) for a in attempts}
    require(len(branch) == len(attempts) == 504, "Missing or duplicate executed alternatives")
    routes = rows("routes.csv")
    require(len(routes) == len({(x["seed"], x["scene"]) for x in routes}) == 168,
            "Expected 56 starts per seed")
    for seed in ("0", "1", "2"):
        group = [x for x in routes if x["seed"] == seed]
        require(Counter((x["draw"], x["regime"]) for x in group) == Counter(
            (str(d), r) for d in range(1, 9) for r in CORE | {"IO_10"}), "Incomplete draw")
        counts = Counter()
        for x in group:
            require(x["accepted"] in ("True", "False"), "Invalid support flag")
            old, lookup = int(x["before"]), int(x["lookup"])
            selected = lookup if x["accepted"] == "True" else old
            scores = Counter()
            for repeat in ("0", "1", "2"):
                y = {c: branch[x["scene"], repeat, c] for c in (-12, 12, 32)}
                require(set(y.values()) <= {0, 1}, "Unknown grade")
                scores.update(v3=y[old], matched_knn=y[lookup], support_retrieval=y[selected])
                if x["regime"] in PROTECTED:
                    counts["protected"] += y[old]
                    counts["retained"] += y[old] * y[selected]
                if x["regime"] in CORE:
                    counts["possible"] += max(y.values())
            for arm, value in scores.items():
                require(value == int(x[arm]), f"Seat count mismatch for {arm}")
                counts[arm if x["regime"] in CORE else "extra_" + arm] += value
        print(f"Seed {seed} | v3 {counts['v3']}/144 | gated {counts['support_retrieval']}/144"
              f" | always retrieve {counts['matched_knn']}/144 | any winner {counts['possible']}/144"
              f" | protected {counts['retained']}/{counts['protected']}"
              f" | gated at 10 mm {counts['extra_support_retrieval']}/24")


if __name__ == "__main__":
    main()
