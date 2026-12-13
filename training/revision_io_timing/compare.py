"""Join sealed measurements with binary grades and enumerate balanced label assignments."""
import csv
import io
from itertools import combinations
import numpy as np
from scipy.stats import rankdata
from .sensors import OUT,ROOT,REPORT,PRIOR,HZ,store,checked_save,read,verify,require,digest


def table(name,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    checked_save(REPORT/(name+".csv"),buf.getvalue().encode())


def labels(rows):
    path=PRIOR/"executions.csv"
    source={line.split("  ")[1]:line[:64] for line in (REPORT/"parent-v1.15.sha256").read_text().splitlines()}
    require(digest(path)==source[str(path.relative_to(ROOT))],"Grade source changed")
    with path.open() as f:
        grades=[r for r in csv.DictReader(f) if r["cohort"]=="broad" and r["command"]=="32"]
    by={r["trial"]:r for r in grades}
    require(len(grades)==len(by)==len(rows)==12,"Trial count")
    y=[]
    for r in rows:
        g=by[r["trial"]]
        require(int(g["reset"])==r["reset"] and g["scene"]==r["scene"] and
                g["arrived"]==g["released"]=="True" and g["status"] in ("seated","failed")
                and g["stop"]==r["stop"] and int(g["steps"])==r["steps"],"Bad join")
        y.append(int(g["status"]=="seated"))
    require(sum(y)==6,"Expected six seats")
    return np.array(y)


def collect(rows):
    cols={}
    for stage in ("start","reset_view","lift","arrival"):
        for name in rows[0][stage]:
            cols[stage,0,name]=[r[stage][name] for r in rows]
    names=list(rows[0]["series"][0])
    initial=np.array([[r["series"][0][k] for k in names] for r in rows])
    def snapshot(stage,tick,indices):
        values=np.array([[r["series"][i][k] for k in names] for i,r in zip(indices,rows,strict=True)])
        for k,name in enumerate(names):
            cols[stage,tick,name]=values[:,k]
            if stage!="arrival":
                cols[stage,tick,"delta_"+name]=values[:,k]-initial[:,k]
    ends=np.array([r["decision"] for r in rows])
    for t in range(int(min(ends))+1):
        snapshot("arrival" if t==0 else "descent",t,[t]*len(rows))
    for t in range(33):
        snapshot("decision" if t==0 else "opening" if t<=22 else "withdrawal",t,ends+t)
    x=np.array(list(cols.values()),dtype=float).T
    require(np.isfinite(x).all(),"Missing observation")
    return list(cols),x


def test_statistics(x,y):
    """Twice centered Wilcoxon U, in exact integer units, including ties."""
    n=len(y)
    m=int(y.sum())
    require(n==2*m and m>=2 and set(y)=={0,1} and x.shape[0]==n,"Expected balanced labels")
    centered=np.rint(2*rankdata(x,axis=0,method="average")-(n+1)).astype(np.int32)
    assignments=np.zeros((len(list(combinations(range(n),m))),n),dtype=np.int32)
    for i,a in enumerate(combinations(range(n),m)):
        assignments[i,list(a)]=1
    values=np.abs(assignments@centered)
    u=y@centered
    raw=(values>=np.abs(u)).mean(0)
    max_stat=values.max(1)
    adjusted=(max_stat[:,None]>=np.abs(u)).mean(0)
    return .5+u/(2*m*m),raw,adjusted,len(assignments)


def direction(x,y):
    a=x[y==1]
    b=x[y==0]
    return float(((a[:,None]>b).astype(float)+.5*(a[:,None]==b)).mean())


def describe(keys,x,y):
    auc,p,adj,n=test_statistics(x,y)
    out=[]
    for i,(stage,t,name) in enumerate(keys):
        a=x[y==1,i]
        b=x[y==0,i]
        out.append(dict(stage=stage,tick=t,signal=name,auc=float(auc[i]),p=float(p[i]),adjusted=float(adj[i]),
            seat_median=float(np.median(a)),miss_median=float(np.median(b)),
            seat_min=float(a.min()),seat_max=float(a.max()),miss_min=float(b.min()),miss_max=float(b.max())))
    return out,n


def summarize(out,x,y,n):
    def best(rows):
        return min(rows,key=lambda i:(out[i]["adjusted"],out[i]["p"]))
    def details(i):
        loo=[]
        for j in range(len(y)):
            keep=np.arange(len(y))!=j
            loo.append(direction(x[keep,i],y[keep]))
        return dict(out[i],omit_one_min=min(loo),omit_one_max=max(loo))
    stages=list(dict.fromkeys(r["stage"] for r in out))
    peaks=[details(best(i for i,r in enumerate(out) if r["stage"]==stage)) for stage in stages]
    significant=[i for i,r in enumerate(out) if r["adjusted"]<=.05]
    flags={(out[i]["stage"],out[i]["signal"],out[i]["tick"]):out[i]["auc"]>.5 for i in significant}
    sustained=[i for i in significant if all(flags.get((out[i]["stage"],out[i]["signal"],out[i]["tick"]+k))
                                            ==(out[i]["auc"]>.5) for k in (1,2))]
    return dict(columns=len(out),assignments=n,significant=len(significant),first=details(significant[0]) if significant else None,
                sustained=details(sustained[0]) if sustained else None,peak=details(best(range(len(out)))),stages=peaks)


def run():
    verify(ROOT,read(OUT/"lock.json")["sources"])
    rows=read(OUT/"features.json")
    keys,x=collect(rows)
    y=labels(rows)
    out,n=describe(keys,x,y)
    summary=summarize(out,x,y,n)
    summary.update(commands=sum(r["steps"] for r in rows),rate=HZ,
                   common_ticks=min(r["decision"] for r in rows),latest_decision=max(r["decision"] for r in rows))
    store(REPORT/"summary.json",summary)
    table("screen",out)
    table("stages",summary["stages"])
    table("records",[dict(reset=r["reset"],trial=r["trial"],seat=int(y[i]),decision_tick=r["decision"],
          stop=r["stop"],steps=r["steps"],**{f"{s}_{k}":x[i,j] for j,(s,t,k) in enumerate(keys)
                                            if s in ("start","reset_view","lift","arrival","decision")})
          for i,r in enumerate(rows)])
    print({k:v for k,v in summary.items() if k!="stages"})


if __name__=="__main__":
    run()
