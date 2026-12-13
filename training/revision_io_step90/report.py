"""Join sealed readings to verified grades. Never fit or choose a cutoff."""
from collections import Counter
import csv
import io
import json

from training.revision_discovery.data import checked_save
from .study import Step90, OUT, REPORT, read, require, verify, digest, COMMANDS
from .endpoints import decide, STEP, LIMIT, HZ, N


def save_csv(path, data):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(data[0]))
    writer.writeheader()
    writer.writerows(data)
    checked_save(path, buf.getvalue().encode())


def join():
    st = Step90()
    st.choices(st.plan())
    verify(OUT, {"evaluated.sha256.json": read(OUT/"closed.json")["evaluation"]})
    verify(OUT, read(OUT/"evaluated.sha256.json"))
    verify(OUT, read(OUT/"measurement-lock.json"))
    issued = read(OUT/"issued.json")
    isolated = read(REPORT/"isolated.json")
    require(isolated["source_sha256"] == digest(OUT/"issued.json") and isolated["exact"]
            and isolated["starts"] == N, "Not independently replayed")
    signals = {r["trial"]: r for r in read(OUT/"before-grades.json")}
    jobs = sorted(read(OUT/"results/rows.json"), key=lambda j:j["reset"])
    attempts, primary, choices = [], [], []
    for j in jobs:
        sid = j["scene_id"]
        pred = issued[sid]
        require(pred["panel"] == j["seeds"], "Decision mismatch")
        wins = [c for c, status in zip(COMMANDS, j["status"], strict=True) if status == "seated"]
        for c, status, tr in zip(COMMANDS, j["status"], j["traces"], strict=True):
            tid = j["branches"][str(c)]
            r = signals.pop(tid)
            require(r["reset"] == j["reset"] and r["command"] == c and
                    r["steps"] == tr.get("total_commands", 0) and r["decision"] == tr.get("descent_commands")
                    and r["released"] == tr.get("released", False), "Sensor and grade rows differ")
            require(r["available"] == (r["decision"] is not None and r["decision"] >= STEP)
                    and (not r["available"] or (r["tick"] - r["arrival_tick"] == STEP and
                         r["warning"] == (r["xy_mm"] >= LIMIT))), "Sensor availability drift")
            attempts.append(dict(reset=j["reset"]+1, command=c, trial=tid, grade=status,
                                 released=r["released"], decision=r["decision"], steps=r["steps"],
                                 order=j["order"].index(c)+1))
            if c == 32:
                primary.append(dict(reset=r["reset"], trial=tid, available=r["available"],
                    xy_mm=r["xy_mm"], warning=r["warning"], decision=r["decision"], released=r["released"],
                    lead_seconds=(r["decision"]-STEP)/HZ if r["available"] and r["released"] else None,
                    grade=status, minus12=j["status"][0], plus12=j["status"][1],
                    winners=" ".join(map(str,wins)) or "none"))
        for seed in ("0", "1", "2"):
            for arm, group in (("incumbent", "panel"), ("aware", "forecasts")):
                pick = pred[group][seed][arm]["choices"]["weighted"]
                choices.append(dict(reset=j["reset"]+1, model=arm, seed=seed, pick=pick,
                                    seated=pick in wins, winner_available=bool(wins)))
    require(not signals and len(attempts) == N*3, "Unmatched branch")
    return primary, attempts, choices


def report():
    primary, attempts, choices = join()
    stats = decide(primary)
    eligible = [r for r in primary if r["available"] and r["released"]]
    stats.update(step=STEP, hz=HZ, warning_mm=LIMIT, total_commands=sum(r["steps"] for r in attempts),
                 replayed_places=sum(r["steps"] > 0 for r in attempts),
                 outcomes={c:dict(Counter(r["grade"] for r in attempts if r["command"] == c)) for c in COMMANDS},
                 patterns=dict(Counter(r["winners"] for r in primary)),
                 warned_alternative=sum(r["warning"] and r["grade"] != "seated" and r["winners"]!="none"
                                        for r in eligible),
                 lead_commands=dict(Counter(r["decision"]-STEP for r in eligible)),
                 measurement_lock=digest(OUT/"measurement-lock.json"),
                 evaluation=digest(OUT/"evaluated.sha256.json"))
    for name, is_miss in (("seat", False), ("miss", True)):
        values = [r["xy_mm"] for r in eligible if (r["grade"] != "seated") == is_miss]
        stats[name+"_range_mm"] = [min(values), max(values)] if values else None
    for arm in ("incumbent", "aware"):
        stats[arm] = []
        for s in ("0", "1", "2"):
            group = [r for r in choices if r["model"] == arm and r["seed"] == s]
            stats[arm].append(dict(seed=s, picks=dict(Counter(r["pick"] for r in group)),
                                   seats=sum(r["seated"] for r in group)))
    save_csv(REPORT/"primary.csv", [r | dict(reset=r["reset"]+1) for r in primary])
    save_csv(REPORT/"attempts.csv", attempts)
    save_csv(REPORT/"choices.csv", choices)
    checked_save(REPORT/"summary.json", (json.dumps(stats, indent=2, sort_keys=True,
                 allow_nan=False)+"\n").encode())
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    report()
