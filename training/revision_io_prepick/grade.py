"""Read only the per-start seated menu for evaluation. No timing data."""
import csv
from io import StringIO
import numpy as np
from training.revision_study.receipts import publish
from .sensors import OUT, REPORT, ROOT, BANKS, verify, read, write, digest, require
from .metrics import GEOMETRY, MODELS, VIEWS, compare, auc


def cohort(bank, n):
    k = "results/summary.json"
    verify(bank, {k:read(bank/"evaluated.sha256.json")[k]})
    rows = sorted(read(bank/k)["starts"], key=lambda r:r["reset"])
    require([r["reset"] for r in rows] == list(range(len(rows))) and len(rows) >= n, "Incomplete bank")
    return [(r["scene_id"], r["seated"]) for r in rows[:n]]


def project(bank, packet):
    ids = packet["ids"]
    rows, positions = [], []
    for i, (sid, wins) in enumerate(bank, 1):
        obs = packet["records"][sid]
        row = dict(reset=i, scene=sid, seated=" ".join(map(str,wins)) or "none", **obs["scalars"])
        for key, details in obs["choices"].items():
            for s in range(3):
                row[f"{key}_margin_{s}"] = details["margins"][s]
                row[f"{key}_pick_{s}"] = details["picks"][s]
        rows.append(row)
        if wins in ([12], [32]):
            positions.append(ids.index(sid))
    selected = [r for r in rows if r["seated"] in ("12","32")]
    y = np.array([r["seated"]=="12" for r in selected])
    scalars = {k:np.array([r[k] for r in selected]) for k in GEOMETRY+MODELS}
    stats = {}
    for k in MODELS:
        stats[k] = []
        for s in range(3):
            picks = [r[f"{k}_pick_{s}"] for r in rows]
            margin = np.array([r[f"{k}_margin_{s}"] for r in selected])
            stats[k].append(dict(seed=s, picks=picks,
                full=sum(p in wins for p, (_,wins) in zip(picks,bank,strict=True)),
                sole=sum(r[f"{k}_pick_{s}"] == int(r["seated"]) for r in selected),
                margin_auc=float(auc(margin, y[None])[0])))
    return rows, positions, y, scalars, stats


def matrix(packet, left, right):
    return {k:np.asarray(packet["distances"][k])[np.ix_(left,right)] for k in VIEWS}


def save_csv(name, rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    writer.writerows(rows)
    return name, stream.getvalue().encode()


def run():
    lock = read(OUT/"sensor-lock.json")
    require(set(lock)=={"sensors.json","protocol.json"}, "Incomplete observation lock")
    verify(OUT,lock)
    verify(ROOT,read(OUT/"protocol.json"))
    packet = read(OUT/"sensors.json")
    new, ix, y, scalars, stats = project(cohort(BANKS["current"], 24),packet)
    old, jx, z, other, previous = project(cohort(BANKS["earlier"], 12),packet)
    require((len(ix),sum(y),len(jx),sum(z)) == (11,4,8,3) and not set(ix)&set(jx), "Cohort drift")
    cross = matrix(packet, ix, jx)
    current = compare(matrix(packet,ix,ix), scalars, y, (cross,z))
    earlier = compare(matrix(packet,jx,jx), other, z)
    results = dict(current=current, earlier=earlier, current_models=stats, earlier_models=previous,
                   passed=[r for r in current if r["adjusted"] <= .05],
                   sensor_lock=digest(OUT/"sensor-lock.json"))
    files = [save_csv("current.csv",new), save_csv("earlier.csv",old),
             save_csv("comparisons.csv",[dict(cohort=name,**r) for name,items in
                      (("current",current),("earlier",earlier)) for r in items])]
    path = REPORT/"summary.json"
    if (OUT/"results-lock.json").exists():
        verify(ROOT,read(OUT/"results-lock.json"))
        require(all((REPORT/k).read_bytes()==b for k,b in files) and read(path)==results, "Report drift")
    else:
        for k, data in files:
            publish(REPORT/k,data)
        write(path,results)
        paths = [path, OUT/"sensor-lock.json", *[REPORT/k for k,_ in files]]
        write(OUT/"results-lock.json", {str(p.relative_to(ROOT)):digest(p) for p in paths})
    print("Sealed",len(current),"current and",len(earlier),"earlier comparisons")
    for r in current:
        print(r["feature"],r["metric"],*(round(r[k],4) for k in ("value","p","adjusted")))


if __name__ == "__main__":
    run()
