"""Component-level compatibility for independent repair candidates."""
from dataclasses import dataclass
from .contracts import digest,serial,check

ACTORS=("grasp","carry","place")
TASKS=("DG","DC","DP","FG","FC","FP","R","V","Q","G","memory","initializer","normalizer","calibration",
       "targets","support","optimizer","rng","history","transforms","actor_limits")
REQUIRED=frozenset((*ACTORS,*TASKS))
AUXILIARY={"optimizer","rng","history"}
DEPENDENCIES={
    "grasp":{"DG","FG","FC","G","memory","normalizer","calibration","support"},
    "carry":{"DC","FG","FC","G","memory","normalizer","calibration","support"},
    "place":{"DP","FP","initializer","Q","calibration","support"},
    "R":{"Q","initializer","targets","G","memory","normalizer","support","calibration"},
    "V":{"Q","initializer","FP","calibration"},
    "DG":{"FG","FC","G","memory","calibration"},
    "DC":{"FC","G","memory","calibration"},
    "DP":{"FP","Q","calibration"},
    "FG":{"FC","G","memory","calibration"},
    "FC":{"G","memory","calibration"},
    "FP":{"Q","calibration"},
    "G":{"memory","calibration"},
    "Q":{"calibration"},
}
WRITABLE={
    "KEEP":set(),"SCORE":{"Q","calibration"},
    "FIXTURE":{"V","Q","initializer","FP","calibration"},
    "FORECAST":{"G","memory","normalizer","calibration"},
    "EXTEND":{"R","Q","initializer","FP","G","memory","normalizer","targets","support","calibration"},
    "DYNAMICS":{"DG","DC","DP","FG","FC","FP","G","memory","initializer","Q","normalizer","support","calibration"},
    "POLICY":set(ACTORS)|set().union(*(DEPENDENCIES[k] for k in ACTORS))
}


@dataclass(frozen=True,slots=True)
class Version:
    files: dict
    width: int

    def __post_init__(self):
        check(set(self.files)==REQUIRED and self.width in (4,8),"Incomplete bundle")
        for v in self.files.values():
            check(type(v) is str and len(v)==64 and all(x in "0123456789abcdef" for x in v),"Component digest")

    @property
    def id(self):
        return digest(serial(dict(components=self.files,width=self.width)))


@dataclass(frozen=True,slots=True)
class Refresh:
    before: str
    after: str
    groups: frozenset
    validated: frozenset
    evidence: str


def compare_versions(parent,candidate,kind,*,execution,refresh=None,correction_groups=frozenset(),
                     allowed_refresh=frozenset(),held=frozenset()):
    check(type(parent) is Version and type(candidate) is Version,"Wrong snapshot type")
    check(kind in WRITABLE and (execution or kind!="POLICY"),"Unauthorized branch")
    changed={k for k in REQUIRED if parent.files[k]!=candidate.files[k]}
    if kind=="KEEP":
        check(candidate.id==parent.id,"KEEP mutated state")
        return []
    check(changed-AUXILIARY and changed<=WRITABLE[kind]|AUXILIARY,"Out-of-scope repair")
    if kind=="EXTEND":
        check((parent.width,candidate.width)==(4,8) and {"R","targets","G","Q","memory"}<=changed,
              "Widening without archived relabeling")
    else:
        check(candidate.width==parent.width,"Undeclared expansion")
    if kind=="POLICY":
        actors=changed.intersection(ACTORS)
        check(len(actors)==1 and correction_groups and not correction_groups&held,"One legal motor correction")
        check(changed-actors-AUXILIARY<=DEPENDENCIES[next(iter(actors))],"Wrong actor refresh")
    if kind=="DYNAMICS":
        check(changed&{"DG","DC","DP","FG","FC","FP"},"No dynamics repair")
    if kind=="FORECAST":
        check(changed&{"G","memory"},"No forecast repair")
    if kind=="SCORE":
        check("Q" in changed,"No score repair")
    if kind=="FIXTURE":
        check("V" in changed,"No fixture repair")
    need=set().union(*(DEPENDENCIES.get(k,set()) for k in changed))
    unchanged=need-changed
    if unchanged or kind=="POLICY":
        check(type(refresh) is Refresh and refresh.before==parent.id and refresh.after==candidate.id,
              "Stale dependency or missing compatibility audit")
        check(bool(refresh.groups) and refresh.groups<=allowed_refresh and
              not refresh.groups&(correction_groups|held),"Unsafe refresh cohort")
        check(unchanged<=refresh.validated and bool(refresh.evidence),"Missing dependency verification")
    return sorted(changed)
