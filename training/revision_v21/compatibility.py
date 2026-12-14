"""Frozen fork scopes. Dependency changes cannot reuse old artifacts."""
from dataclasses import dataclass
from training.revision_v2.contracts import check,digest,serial

PERMISSIONS={
  "KEEP":frozenset(),
  "SCORE":{"score"},
  "FIXTURE":{"fixture","score"},
  "FORECAST":{"forecast"},
  "EXTEND":{"extra","response","forecast_extra"},
  "DYNAMICS":{"dynamics"},
  "ROUTER":{"router"},
  "POLICY":{"policy"}}
STUDIES={"C1":tuple(PERMISSIONS)[:6],"C2":tuple(PERMISSIONS)}
DEPENDENCIES={
    "core":{"old_codes","forecast","memory","calibration"},
    "extra":{"extra_codes","forecast_extra","memory_extra","calibration"},
    "fixture":{"slots","entry","calibration"},
    "score":{"calibration"},"response":{"calibration"},
    "forecast":{"memory","calibration"},"forecast_extra":{"memory_extra","calibration"},
    "router":{"visitation","monitor_refs","calibration"},
    "policy":{"dynamics","reachable","capability","monitor_refs","calibration"},
    "dynamics":{"summary","entry","calibration","monitor_refs"},
    "entry":{"calibration"},"summary":{"calibration"}}
FIELDS=frozenset({"core","preprocess","actor_config","normalization","rng","optimizer","references",
        "candidate_authority","judge","handoff",*DEPENDENCIES,*set().union(*DEPENDENCIES.values())})


def affected(keys):
    out=set(keys)
    while True:
        updated=out|set().union(*(DEPENDENCIES.get(k,set()) for k in out))
        if out==updated:
            return out
        out=updated


@dataclass(frozen=True,slots=True)
class Snapshot:
    entries: tuple

    def __post_init__(self):
        data=dict(self.entries)
        check(set(data)==FIELDS and len(data)==len(self.entries) and all(len(v)==64 and
              all(x in "0123456789abcdef" for x in v) for v in data.values()),"Missing bundle component")

    @property
    def identity(self):
        return digest(serial(dict(self.entries)))


def validate(study,arm,parent,child,rebuilt):
    check(arm in STUDIES[study] and type(parent) is Snapshot and type(child) is Snapshot,"Forbidden fork")
    base,updated=dict(parent.entries),dict(child.entries)
    changed={k for k in base if base[k]!=updated[k]}
    allowed=affected(PERMISSIONS[arm])
    if arm=="KEEP":
        check(not changed and not rebuilt,"KEEP cannot write")
    else:
        # Common protocol, calibration labels and immutable evidence are never writable.
        check(changed<=allowed|{"rng","optimizer"} and PERMISSIONS[arm]<=changed,"Wrong write set")
        check(allowed-PERMISSIONS[arm]<=set(rebuilt)<=allowed,"Incomplete dependency rebuild")
        for k,v in rebuilt.items():
            check(v["key"]==updated[k] and v["parent"]==parent.identity and
                  v["inputs"]=={x:updated[x] for x in sorted(allowed) if k in DEPENDENCIES.get(x,set())},
                  "Stale materialization")
    return changed
