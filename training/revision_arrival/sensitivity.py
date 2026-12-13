"""Post-hoc leverage check and agreement with independently filmed starts."""
import csv
import numpy as np
from .audit import table, REPORT, ROOT, STUDIES, _arrival, require, distance, assess


def main():
    with (REPORT/"arrivals.csv").open() as f:
        records = list(csv.DictReader(f))
    with (ROOT/"reports/revision-clearance-20261212/descent-comparison.csv").open() as f:
        refs = [r for r in csv.DictReader(f) if r["descent_tick"]=="0"]
    require(len(refs)==4,"Missing historical replay")
    for r in refs:
        x, = [v for v in records if v["trial"]==r["trial_id"]]
        require(x["pitch_deg"]==r["pitch_deg"] and x["dx_mm"]==r["tab_dx_mm"],"Pose mismatch")
    stats=[]
    for body,cmd in [("104","12"),("142","32")]:
        rows=[v for v in records if v["body"]==body and v["command"]==cmd and v["released"]=="True"]
        inputs=[_arrival(STUDIES[v["study"]].out/"trials"/v["trial"]).wrist.numpy() for v in rows]
        features={"wrist":inputs}
        for s in range(3):
            features[f"R_{s}"]=[[float(v[f"R{s}_{k}"]) for k in range(4)] for v in rows]
        for key,vals in features.items():
            d=distance(vals)
            for target in ("pitch_deg","dx_mm"):
                for i,r in enumerate(rows):
                    keep=np.arange(len(rows))!=i
                    others=[x for j,x in enumerate(rows) if j!=i]
                    metrics,_=assess(d[keep][:,keep],[x["study"] for x in others],
                              [float(x[target]) for x in others],"other_study")
                    stats.append(dict(body=body,command=cmd,feature=key,target=target,omitted=r["trial"],**metrics))
    table("sensitivity.csv",stats)


if __name__=="__main__":
    main()
