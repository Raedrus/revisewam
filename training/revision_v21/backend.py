"""Storage for complete model forks. No simulation, label generation or deployment.

The caller owns the sensor-side FIT recipes and the physical execution service.
This layer can restore verified bytes from a frozen fork. Only a new immutable
head changes the active model. Closing a failed round still consumes its draws.
"""
from contextlib import contextmanager
import fcntl
from pathlib import Path
from training.revision_v2.contracts import check,digest,load,serial
from .compatibility import Snapshot,FIELDS,validate,STUDIES
from .forks import Round,durable,Score,paired
from .admission import Admission,assess


def identifier(name):
    check(type(name) is str and len(name)==64 and all(c in "0123456789abcdef" for c in name),
          "Malformed content identifier")
    return name


class Bundles:
    """Opaque, immutable component bytes. No unpickling during integrity checks."""
    def __init__(self,root):
        self.path=Path(root)

    def put(self,parts):
        check(set(parts)==FIELDS and all(type(v) is bytes and v for v in parts.values()),
              "Incomplete snapshot")
        entries={}
        for key,value in parts.items():
            signature=digest(value)
            path=self.path/"objects"/signature
            if not path.exists():
                durable(path,value)
            check(digest(path)==signature,"Object conflict")
            entries[key]=signature
        snap=Snapshot(tuple(sorted(entries.items())))
        index=self.path/"bundles"/snap.identity
        if not index.exists():
            durable(index,entries)
        return self.verify(snap.identity)

    def verify(self,key):
        table=load(self.path/"bundles"/identifier(key))
        snap=Snapshot(tuple(sorted(table.items())))
        check(snap.identity==key,"Bundle identity changed")
        for h in table.values():
            p=self.path/"objects"/identifier(h)
            check(p.is_file() and not p.is_symlink() and digest(p)==h,"Missing or changed component")
        return snap

    def materialize(self,key,directory):
        snap=self.verify(key)
        path=Path(directory)
        path.mkdir(parents=True,exist_ok=False)
        for name,code in snap.entries:
            data=(self.path/"objects"/code).read_bytes()
            check(digest(data)==code,"Changed model bytes")
            durable(path/name,data)
        durable(path/"READY.json",dict(snapshot=key,components=dict(snap.entries)))


def replay(case,parent,store):
    """Recompute every published outcome before accepting a commit or rollback."""
    record=case.path/"parent.json"
    data=load(record)
    check(not data["storage_test_only"] and data["parent"]==parent and
          data["order"]==list(STUDIES[data["study"]]) and
          set(data["order"])==set(data["candidates"]),"Unbound repair or comparator")
    original=store.verify(parent)
    for k,identity in data["candidates"].items():
        child=store.verify(identity)
        check(dict(child.entries)==data["bundles"][k],"Changed fork")
        validate(data["study"],k,original,child,data["dependencies"][k])
    groups=set(data["excluded"])
    slots=set()
    decision=None
    out={}
    authority=None
    for role in ("SELECT","VERIFY"):
        charge=case.path/(role+"-charged.json")
        result=case.path/(role+"-result.json")
        if not charge.exists():
            check(not result.exists(),"Result without allocation")
            continue
        models=data["candidates"]
        if role=="VERIFY":
            check(decision not in (None,"KEEP"),"Unauthorized second panel")
            models={a:models[a] for a in ("KEEP",decision)}
        c=load(charge)
        check(c["parent"]==digest(record) and c["models"]==models,"Panel drift")
        rows=[Score(**x) for x in c["rows"]]
        paired(rows,role,models,*data["budgets"][role])
        if authority is None:
            authority=rows[0].authority
        check(all(s.sensor_y is None and s.authority==authority and s.group not in groups and
                  s.slot not in slots for s in rows),"Reused evidence or mismatched authority")
        groups.update(s.group for s in rows)
        slots.update(s.slot for s in rows)
        out[role]=dict(charge=digest(charge),attempts=len(rows))
        if not result.exists():
            continue
        r=load(result)
        values=[Score(**x) for x in r["rows"]]
        check(r["cost"]==digest(charge) and [dict(x,sensor_y=None) for x in r["rows"]]==c["rows"],
              "Graded identities changed")
        stats=paired(values,role,models,*data["budgets"][role])
        decision,bounds=assess(values,data,role)
        check((stats,decision,bounds)==(r["statistics"],r["decision"],r["bounds"]),
              "Decision does not reproduce")
        out[role]["result"]=digest(result)
    commit,abort=case.path/"committed.json",case.path/"rollback.json"
    check(commit.exists()!=abort.exists(),"Pending or conflicting disposition")
    if commit.exists():
        check(decision not in ("KEEP",None) and "result" in out["VERIFY"] and
              case.current()==data["candidates"][decision],"Incomplete commit")
    else:
        decision="KEEP"
    return dict(base=parent,active=case.current(),winner=decision,manifest=digest(record),
                disposition=digest(commit if commit.exists() else abort),cost=out,
                excluded=sorted(groups),slots=sorted(slots))


class AllocatedRound(Round):
    """Check global slot history and equal authority before issuing a lease."""
    def __init__(self,path,prior):
        super().__init__(path)
        self.spent=frozenset(prior)

    def reserve(self,role,slots):
        check(all(s.slot not in self.spent and s.authority and s.group and s.match
                  and s.slot for s in slots),"Spent or anonymous lease")
        if role=="VERIFY":
            control=load(self.path/"SELECT-charged.json")["rows"][0]["authority"]
            check(all(s.authority==control for s in slots),"Changed comparison permission")
        super().reserve(role,slots)


class Registry:
    """One writer and one linear sequence of alarm rounds. No reset or panel reuse."""
    def __init__(self,path):
        self.path=Path(path)
        self.store=Bundles(self.path)

    @contextmanager
    def lock(self):
        with (self.path/"writer.lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            yield

    def initialize(self,parts,excluded,rounds,attempts):
        check(type(rounds) is int and rounds>0 and type(attempts) is int and attempts>0 and
              len(set(excluded))==len(excluded),"Unknown revision allowance")
        self.path.mkdir(exist_ok=False,parents=True)
        snap=self.store.put(parts)
        durable(self.path/"origin.json",dict(active=snap.identity,excluded=sorted(excluded),
                max_rounds=rounds,budget=attempts,slots=[],alarms=[]))
        return snap

    def state(self):
        f=self.path/"origin.json"
        last=load(f)
        self.store.verify(last["active"])
        for n in range(last["max_rounds"]):
            folder=self.path/str(n)
            if not folder.exists():
                return last,f,folder
            charge=load(folder/"alarm.json")
            check(charge["previous"]==digest(f) and charge["alarm"] not in last["alarms"],
                  "Detached revision")
            if not (folder/"sealed.json").exists():
                return last,f,folder
            f=folder/"sealed.json"
            closed=load(f)
            case=Round(folder/"case")
            proof=replay(case,last["active"],self.store)
            check(closed==self._next(last,charge,proof),"Ledger changed")
            last=closed
        return last,f,None

    @staticmethod
    def _next(last,charge,proof):
        check(not set(last["slots"])&set(proof["slots"]) and
              set(charge["excluded"])<=set(proof["excluded"]),"Consumed panel")
        remaining=last["budget"]-charge["practice"]-len(proof["slots"])
        check(remaining>=0,"Unbudgeted attempts")
        return dict(active=proof["active"],proof=proof,max_rounds=last["max_rounds"],
              excluded=proof["excluded"],slots=sorted(last["slots"]+proof["slots"]),
              alarms=last["alarms"]+[charge["alarm"]],budget=remaining,charge=digest(serial(charge)))

    def begin(self,alarm,study,models,proofs,fit_groups,practice,threshold,budgets,admission):
        with self.lock():
            state,previous,folder=self.state()
            check(folder is not None and not folder.exists() and alarm and alarm not in state["alarms"]
                  and type(admission) is Admission,"No available round")
            check(type(practice) is int and practice>=len(fit_groups)==len(set(fit_groups)) and
                  not set(fit_groups)&set(state["excluded"]),"Unregistered practice")
            check(all(type(x) is int and x>0 for b in budgets.values() for x in b) and
                  practice+sum(budgets["SELECT"])*len(STUDIES[study])+2*sum(budgets["VERIFY"])
                  <=state["budget"],"Insufficient remaining allowance")
            base=self.store.verify(state["active"])
            children={k:self.store.verify(m.identity) for k,m in models.items()}
            excluded=sorted(state["excluded"]+list(fit_groups))
            case=AllocatedRound(folder/"case",state["slots"])
            case.start(study,base,children,proofs,excluded,threshold,budgets,admission=admission)
            durable(folder/"alarm.json",dict(alarm=alarm,previous=digest(previous),practice=practice,
                    excluded=excluded,manifest=digest(case.path/"parent.json")))
            return case

    def seal(self):
        with self.lock():
            state,_,folder=self.state()
            check(folder is not None and folder.exists(),"No pending alarm")
            charge=load(folder/"alarm.json")
            case=Round(folder/"case")
            with case.lock():
                check(charge["manifest"]==digest(case.path/"parent.json"),"Changed round")
                proof=replay(case,state["active"],self.store)
                head=self._next(state,charge,proof)
                durable(folder/"sealed.json",head)
            return head
