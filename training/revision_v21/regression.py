"""Read only spent development evidence. The historical rankings have no selection rights."""
from training.revision_v2.contracts import OUT, REPORT, load, digest, check
from training.revision_v2.replay import unpack
from .events import reduce_events


def read(slot, visual):
    f = OUT/"slots"/slot
    seal = load(f/"seal.json")
    for k in ("motion.npz", "outcome.json"):
        check(digest(f/k) == seal[k], "Invalid parent")
    return reduce_events(unpack(f/"motion.npz"), load(f/"outcome.json"), visual)


def run():
    result = {}
    for name, expected in zip(("actor_valid-0-4", "actor_valid-4-8", "actor_qualify-0-6"),
                              ((9,6,6), (7,7,7), (13,10,9))):
        data = load(REPORT/(name+".json"))["rows"]
        ev = [read(r["slot"], r["visual"]) for r in data]
        counts = (sum(r.visual == "s" for r in ev), sum(r.Y.value is True for r in ev),
                  sum(r.Y.value is True and r.H.value is True for r in ev))
        check(counts == expected, str((name,counts)))
        result[name] = list(counts)
    rows = load(OUT/"cohorts/k0_choice/schedule.json")["rows"]
    trials = [read(r["slot"], "u") for r in rows]
    result["requests_confirmations_conflicts"] = [sum(x.D.value is True for x in trials),
        sum(x.O.value is True for x in trials), sum(x.D.value is True and x.O.value is None for x in trials)]
    check(result["requests_confirmations_conflicts"] == [19,18,1], str(result))
    return result


if __name__ == "__main__":
    print(run())
