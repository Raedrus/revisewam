"""Supplement only. Remove even gap stratification from the diagnostic donor search."""
import numpy as np
from .audit import rows
from .protocol import OUT,read,require,verify
from .measure import table


def nearest(x,blocks):
    # No gap, support label, pitch value or outcome can influence neighbor selection.
    neighbors=[]
    for i,v in enumerate(x):
        eligible=np.flatnonzero(blocks!=blocks[i])
        d=np.linalg.norm(x[eligible]-v,axis=1)
        neighbors.append(eligible[d==d.min()])
    return neighbors


def main():
    verify(OUT,read(OUT/"issued.sha256.json"))
    data=rows("starts.csv")
    require([r["scene"] for r in data]==read(OUT/"issued.json")["ids"],"Bank mismatch")
    with np.load(OUT/"start-features.npz") as z:
        values={key:z[key].astype(float) for key in z.files}
    for s in range(3):
        values[f"code{s}"]=np.array([[float(r[f"code{s}_{k}"]) for k in range(4)] for r in data])
    blocks=np.array([int(r["block"]) for r in data])
    primary=np.array([r["mode"] in ("flat2","raised") for r in data])
    out=[]
    for name,x in values.items():
        p=nearest(x[primary],blocks[primary])
        full=nearest(x,blocks)
        modes=np.array([r["mode"] for r in data])[primary]
        score=np.array([np.mean(modes[i]==modes[ix]) for i,ix in enumerate(p)])
        y=np.array([float(r["pitch_deg"]) for r in data])
        base=np.mean([abs(y[i]-y[blocks!=blocks[i]].mean()) for i in range(len(y))])
        err=np.mean([abs(y[i]-y[ix].mean()) for i,ix in enumerate(full)])
        out.append(dict(view=name,matches_16=score.sum(),raised_8=score[modes=="raised"].sum(),
                        flat2_8=score[modes=="flat2"].sum(),pitch_reference_48=base,
                        pitch_mae_48=err,pitch_gain_48=1-err/base))
    table("blind.csv",out)


if __name__=="__main__":
    main()
