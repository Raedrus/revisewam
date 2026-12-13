"""Post hoc consistency check. Hold issued forecasts fixed and swap only scoring targets."""
import numpy as np
from .audit import rows
from .protocol import OUT,read,verify,require
from .measure import table


def main():
    verify(OUT,read(OUT/"issued.sha256.json"))
    starts=rows("starts.csv")
    require([r["scene"] for r in starts]==read(OUT/"issued.json")["ids"],"Start alignment")
    out=[]
    with np.load(OUT/"start-features.npz") as z:
        for s in range(3):
            pred=z[f"pred{s}"].astype(float)
            obs=np.array([[float(r[f"code{s}_{k}"]) for k in range(4)] for r in starts])
            for b in range(1,5):
                for g in (4,16):
                    ix=[]
                    for mode in ("raised","flat2"):
                        i,=[i for i,r in enumerate(starts) if (int(r["block"]),int(r["gap"]),r["mode"])==(b,g,mode)]
                        ix.append(i)
                    p,y=pred[ix],obs[ix]
                    own=np.mean((p-y)**2)
                    swap=np.mean((p-y[::-1])**2)
                    dp,dy=p[0]-p[1],y[0]-y[1]
                    require(np.isclose(swap-own,np.dot(dp,dy)/4),"Pair identity")
                    out.append(dict(seed=s,block=b,gap=g,own_mse=own,swapped_mse=swap,
                        own_closer=int(own<swap),predicted_distance=np.linalg.norm(dp),
                        observed_distance=np.linalg.norm(dy),ratio=np.linalg.norm(dp)/np.linalg.norm(dy)))
    table("pairing.csv",out)


if __name__=="__main__":
    main()
