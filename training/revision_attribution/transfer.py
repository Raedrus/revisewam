"""Supplementary check of the fixed +12 hold effect under the 2D rack setup."""
import numpy as np
from training.revision_isolation.measure import pose
from .protocol import OUT,ROOT,REPORT,read,verify,COMMANDS,checked
from .sensors import table,store
from .results import read_csv


def main():
    spec=checked()
    verify(ROOT,read(OUT/"measurements.json"))
    ranks=read(OUT/"decisions.json")["scenes"]
    swaps=read(OUT/"substitutions.json")
    cells={}
    radii=[]
    individual=[]
    recs=read_csv("sensors.csv")
    for j in spec["scenes"]:
        sid=j["scene_id"]
        rec=[r for r in recs if r["scene"]==sid and int(r["command"])==12]
        samples=[]
        for r in rec:
            a=dict(trial=r["trial"],scene=sid,arrived=bool(int(r["place_steps"])))
            pose(OUT/"trials"/r["trial"],a)
            samples.append(a)
            individual.append(a)
        cells[j["block"]+1,j["stop_gap_mm"],j["support"]]=(sid,samples,rec[0])
    contrasts=[]
    for b in range(1,5):
        for g in (4,16):
            (sid,a,x),(fid,d,y)=[cells[b,g,m] for m in ("raised","flat2")]
            row=dict(block=b,gap=g,heading_deg=float(x["used_tab_yaw"])-float(y["used_tab_yaw"]),
                     valid=all(h[k] for h in a+d for k in ("lift_valid","valid","strict_valid")))
            if row["valid"]:
                for k in ("lift_pitch_deg","pitch_deg","strict_pitch_deg","yaw_deg","depth_mm","longitudinal_mm"):
                    row[k]=float(np.median([h[k] for h in a])-np.median([h[k] for h in d]))
                row["depth_matched"]=abs(row["depth_mm"])<=.5
                row["separated"]=max(h["pitch_deg"] for h in a)<min(h["pitch_deg"] for h in d)
            contrasts.append(row)
            if None in swaps[sid]+swaps[fid]:
                continue
            for k in ("0","1","2"):
                for i,c in enumerate(COMMANDS):
                    def code(s):
                        pred=np.asarray(ranks[s]["details"][k]["code"][i])
                        measured=np.median([r[k]["code"][i] for r in swaps[s]],axis=0)
                        return pred,measured
                    p,u=code(sid)
                    q,v=code(fid)
                    pred=np.linalg.norm(p-q)
                    obs=np.linalg.norm(u-v)
                    radii.append(dict(block=b,gap=g,command=c,seed=k,pred_delta=pred,
                                      observed_delta=obs,ratio=pred/obs if obs>1e-10 else None))
    table("wrist12.csv",individual)
    table("transfer.csv",contrasts)
    if radii:
        table("distances.csv",radii)
    valid=[r for r in contrasts if r["valid"]]
    result=dict(valid=len(valid),matched_depth=sum(x["depth_matched"] for x in valid),
                separated=sum(x["separated"] for x in valid),
                medians={k:float(np.median([x[k] for x in valid])) for k in
                        ("pitch_deg","depth_mm","yaw_deg","heading_deg","longitudinal_mm")} if valid else {})
    store(REPORT/"transfer.json",result)
    print(result)


if __name__=="__main__":
    main()
