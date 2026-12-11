"""Run one trained controller per unique held-out layout with the same seed across modes."""
import argparse,json,subprocess,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .rerender_pilot import DATA,ROOT
from .round2 import RUN

def panel(mode,fold):
    trials=json.loads((DATA/"plan.json").read_text())
    if fold=="confirmation":
        from .confirmation_layouts import confirmation_layouts
        trials=confirmation_layouts()
    layouts=list(dict.fromkeys(t["layout_id"] for t in trials if t["split"]==fold))
    out=RUN/mode/fold
    out.mkdir(exist_ok=True,parents=True)
    def work(pair):
        i,layout=pair
        result=out/layout/"result.json"
        for _ in range(2):
            if result.exists():break
            with (out/(layout+".log")).open("a") as log:
                try: subprocess.run([sys.executable,"-u","-m","training.eval_round2",layout,fold,mode,"--seed",str(101+i)],
                                    cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=360)
                except subprocess.TimeoutExpired:pass
        r=json.loads(result.read_text())
        assert r["layout"]==layout and r["ticks"]==600 and r["mode"]==mode
        print(layout,r["result"],flush=True)
        return r
    with ThreadPoolExecutor(max_workers=2) as pool: rows=list(pool.map(work,enumerate(layouts)))
    summary={k:sum(int(r["result"][k]) for r in rows) for k in ("picked","carried_across","placed","success","cube_wall","gripper_wall")}
    summary.update(layouts=len(rows),mode=mode,split=fold,individual=rows)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode");p.add_argument("split",choices=("validation","test","confirmation"))
    a=p.parse_args();panel(a.mode,a.split)
