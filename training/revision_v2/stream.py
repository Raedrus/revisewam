"""Write-once repair transactions. The last complete journal entry is the active pointer."""
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import os
from pathlib import Path
from .contracts import check,digest,serial,publish,load,verify
from .cohorts import receipt
from .compatibility import Version,compare_versions
from .repairs import choose,compare,Limits,Attempt


def store_snapshot(root,parts,width):
    files={}
    for name,src in parts.items():
        data=src if isinstance(src,bytes) else Path(src).read_bytes()
        sha=digest(data)
        p=root/"objects"/sha
        if not p.exists():
            publish(p,data)
        check(digest(p)==sha,"Corrupt object")
        files[name]=sha
    version=Version(files,width)
    receipt(root/"snapshots"/(version.id+".json"),asdict(version))
    return version


def restore_snapshot(root,identity):
    v=Version(**load(root/"snapshots"/(identity+".json")))
    check(v.id==identity,"Invalid version")
    verify(root/"objects",{sha:sha for sha in v.files.values()})
    return v


def validate_trials(attempts,groups):
    check(all(isinstance(a,Attempt) and {x.group for x in a.rows}==set(groups) for a in attempts),
          "Evidence outside assigned groups")


class Stream:
    def __init__(self,root):
        self.root=Path(root)
        self.log=self.root/"journal"
        self.log.mkdir(exist_ok=True,parents=True)

    @contextmanager
    def locked(self):
        with (self.root/"write.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock,fcntl.LOCK_UN)

    def read(self,required=True):
        prev="0"*64
        state=None
        events=sorted(self.log.glob("[0-9]*.json"))
        for i,path in enumerate(events):
            rec=load(path)
            check(path.name==f"{i:06d}.json" and rec["index"]==i and rec["previous"]==prev,
                  "Broken experiment ledger")
            state=rec["state"]
            prev=digest(path)
        check(not required or state is not None,"No snapshot")
        if state:
            restore_snapshot(self.root,state["active"])
        return state,len(events),prev

    def _write(self,before,new,event,evidence):
        _,i,prev=before
        restore_snapshot(self.root,new["active"])
        target=self.log/f"{i:06d}.json"
        publish(target,dict(previous=prev,index=i,event=event,state=new,evidence=evidence))
        fd=os.open(self.log,os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        return new

    def create(self,version,execution,limit,maximum,rounds):
        with self.locked():
            cur=self.read(required=False)
            check(cur[0] is None and maximum>0 and rounds>0 and type(execution) is bool,"Invalid start")
            s=dict(active=version.id,execution=execution,limits=asdict(limit),phase="MONITOR",round=0,
                   cap=rounds,cost=0,maximum=maximum,spent=[],used=[],candidates={},chosen=None)
            return self._write(cur,s,"CREATE",{})

    def _spend(self,s,groups,cost):
        groups=sorted(groups)
        check(bool(groups) and len(set(groups))==len(groups) and not set(s["spent"])&set(groups),
              "Duplicate or reused evidence")
        check(type(cost) is int and cost>=0 and s["cost"]+cost<=s["maximum"],"Experiment budget")
        return s|dict(spent=s["spent"]+groups,cost=s["cost"]+cost,used=groups)

    def reserve(self,phase,groups,cost):
        with self.locked():
            before=self.read()
            s=before[0]
            check(phase in ("MONITOR","FIT","SELECT","VERIFY") and s["phase"]==phase,"Wrong phase")
            t=self._spend(s,groups,cost)|dict(phase=phase+"_OPEN")
            return self._write(before,t,"RESERVE_"+phase,{})

    def alarm(self,signals):
        from .monitor import CHANNELS
        with self.locked():
            before=self.read()
            s=before[0]
            check(s["phase"]=="MONITOR_OPEN" and set(signals)==set(CHANNELS),"Missing traces")
            active=any(r["alarm"] is True for r in signals.values()) and s["round"]<s["cap"]
            new=s|dict(phase="FIT" if active else "MONITOR",round=s["round"]+int(active),
                        candidates={},chosen=None,used=[])
            return self._write(before,new,"FORK" if active else "KEEP",signals)

    def seal(self,options):
        """Each option is (kind, version, refresh, correction_groups, refresh_groups)."""
        with self.locked():
            before=self.read()
            s=before[0]
            check(s["phase"]=="FIT_OPEN","No writable fork")
            incumbent=restore_snapshot(self.root,s["active"])
            docket={}
            for kind,v,refresh,correction,allowed in options:
                check((set(correction)|set(allowed))<=set(s["used"]),"Outside fit groups")
                check(v.id not in docket and kind!="KEEP","Duplicate candidate")
                restored=restore_snapshot(self.root,v.id)
                changed=compare_versions(incumbent,restored,kind,execution=s["execution"],
                           refresh=refresh,correction_groups=set(correction),allowed_refresh=set(allowed),
                           held=set(s["spent"])-set(s["used"]))
                docket[v.id]=dict(kind=kind,changed=changed,refresh=refresh.evidence if refresh else None)
            new=s|dict(phase="SELECT" if docket else "MONITOR",candidates=docket,used=[])
            return self._write(before,new,"SEAL" if docket else "INSUFFICIENT",{})

    def select(self,base,options):
        with self.locked():
            before=self.read()
            s=before[0]
            check(s["phase"]=="SELECT_OPEN" and base.parent==s["active"],"Wrong selection parent")
            validate_trials([base,*options],s["used"])
            check({k:v["kind"] for k,v in s["candidates"].items()}=={a.version:a.kind for a in options},
                  "Changed comparison")
            picked,stats=choose(base,options,Limits(**s["limits"]),s["execution"])
            keep=picked.version==s["active"]
            new=s|dict(phase="MONITOR" if keep else "VERIFY",chosen=None if keep else picked.version,used=[])
            evidence=dict(comparisons=stats,inputs=digest(serial([asdict(a) for a in (base,*options)])))
            return self._write(before,new,"KEEP" if keep else "SELECT",evidence)

    def verify(self,base,candidate):
        with self.locked():
            before=self.read()
            s=before[0]
            check(s["phase"]=="VERIFY_OPEN" and s["active"]==base.version and s["chosen"]==candidate.version
                  and candidate.kind==s["candidates"][s["chosen"]]["kind"],"Runner-up or stale parent")
            validate_trials([base,candidate],s["used"])
            stats=compare(base,candidate,Limits(**s["limits"]))
            active=candidate.version if stats["pass_gate"] else base.version
            new=s|dict(phase="MONITOR",active=active,chosen=None,used=[],candidates={})
            stats["inputs"]=digest(serial([asdict(a) for a in (base,candidate)]))
            return self._write(before,new,"COMMIT" if stats["pass_gate"] else "RESTORE",stats)

    def abandon(self,reason):
        # A power loss can leave reserved work open. Closing spends it permanently.
        with self.locked():
            previous=self.read()
            s=previous[0]
            check(s["phase"].endswith("_OPEN") and bool(reason),"No interrupted phase")
            return self._write(previous,s|dict(phase="MONITOR",used=[],chosen=None,candidates={}),
                               "ABANDON",dict(reason=reason))

    def freeze(self):
        with self.locked():
            previous=self.read()
            check(previous[0]["phase"]=="MONITOR","Open round")
            return self._write(previous,previous[0]|{"phase":"FROZEN"},"FREEZE",{})
