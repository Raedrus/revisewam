"""After scoring, compare same-finish recaptures with changed-finish captures at equal geometry."""
from itertools import combinations,product
import numpy as np
from training.revision_sliding.audit import camera,no_files
from .protocol import OUT,CMD,GAPS,checked,verify,read,ROOT,REPORT
from .integrity import start_packet,store
from .motor import original
from .measure import table


def main():
    m=checked()
    verify(ROOT,read(OUT/"measured.json")["files"])
    motor=original()
    def target(views,q):
        with no_files():
            xyz,d=motor.table_tab_pose(*views,q)
        return xyz[:2]*1000+CMD*d/np.linalg.norm(d)
    data=[]
    for b in m["blocks"]:
        for g in GAPS:
            views={}
            for j in b["starts"]:
                if j["gap"]!=g or j["mode"] not in ("center","color"):
                    continue
                packet,q=start_packet(j)
                xy=[target(packet,q)]
                for a in b["trials"]:
                    if a["scene"]!=j["scene"]:
                        continue
                    path=OUT/"trials"/a["trial"]
                    verify(path,read(path/"receipt.json"))
                    xy.append(target([camera(path/f"live-{k}.png") for k in ("workspace","wrist")],q))
                views[j["mode"]]=xy
            green,blue=views["center"],views["color"]
            distance=lambda x,y:float(np.linalg.norm(x-y))
            same=[distance(x,y) for bank in (green,blue) for x,y in combinations(bank,2)]
            cross=[distance(x,y) for x,y in product(green,blue)]
            data.append(dict(block=b["index"]+1,gap=g,executed_delta_mm=distance(green[0],blue[0]),
                        same_median_mm=np.median(same),changed_median_mm=np.median(cross),
                        same_max_mm=max(same),changed_max_mm=max(cross)))
    table("localization.csv",data)
    stats={k:float(np.median([r[k] for r in data])) for k in list(data[0])[2:]}
    store(REPORT/"localization.json",stats)
    print(stats)


if __name__=="__main__":
    main()
