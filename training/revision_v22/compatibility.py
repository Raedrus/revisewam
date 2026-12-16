"""Transitive invalidation and isolated write sets for the two autonomous studies."""
from dataclasses import dataclass
from training.revision_v21.compatibility import STUDIES,PERMISSIONS
from .contracts import check,serial,digest
from .registry import sha

FIXED=frozenset(('core','backbone','preprocess','belief','guards','task','reviewer','handoff',
                 'actor_config','candidates','raw_archive','normalization','old_dictionary','references'))
ACTORS=('grasp','carry','place')
GRAPH={
    'grasp':{'reachable','dynamics','capability','archive_compatibility'},
    'carry':{'reachable','dynamics','capability','archive_compatibility'},
    'place':{'reachable','dynamics','capability','archive_compatibility'},
    'reachable':{'capability','entry','qualification'},
    'archive_compatibility':{'old_codes','extra_codes','qualification'},
    'dynamics':{'summary','entry','monitor_refs'},
    'summary':{'response_inputs','forecast_inputs','decision_inputs'},
    'response_inputs':{'score_calibration','response_calibration'},
    'forecast_inputs':{'forecast_calibration','memory','memory_extra'},
    'decision_inputs':{'support','calibration'},
    'extra':{'extra_codes','response_calibration'},
    'old_codes':{'forecast','memory'},
    'extra_codes':{'paired_dictionary','forecast_extra','memory_extra'},
    'paired_dictionary':{'forecast_extra','response_calibration'},
    'forecast_extra':{'memory_extra','forecast_calibration'},
    'forecast':{'memory','forecast_calibration'},
    'memory':{'forecast_calibration'},'memory_extra':{'forecast_calibration'},
    'response':{'response_calibration'},
    'score':{'score_calibration'},'fixture':{'slots','entry','score_calibration'},
    'slots':{'decision_inputs','response_inputs'},
    'entry':{'support','calibration'},'router':{'visitation','decision_inputs'},
    'visitation':{'capability','monitor_refs'},'capability':{'support'},
    'support':{'calibration'},'score_calibration':{'calibration'},
    'response_calibration':{'calibration'},'forecast_calibration':{'calibration'},
    'calibration':{'monitor_refs','qualification'}
}
STATE=frozenset(('optimizer','rng','buffers'))
FIELDS=FIXED|STATE|set(GRAPH)|set().union(*GRAPH.values())


def roots(study,name,policy=None):
    check(study in STUDIES and name in STUDIES[study],'Unauthorized study')
    if name=='POLICY':
        check(policy in ACTORS,'Choose exactly one learned policy before fit')
        return {policy}
    check(policy is None,'No motor edit permitted')
    return set(PERMISSIONS[name])


def closure(keys):
    found=set(keys)
    check(found<=FIELDS,'Unknown component')
    todo=list(found)
    while todo:
        node=todo.pop()
        for child in GRAPH.get(node,()):
            if child not in found:
                todo.append(child)
                found.add(child)
    return found


@dataclass(frozen=True,slots=True)
class Snapshot:
    entries:tuple

    def __post_init__(self):
        d=dict(self.entries)
        check(set(d)==FIELDS and len(d)==len(self.entries) and all(map(sha,d.values())),
              'Incomplete model closure')

    @property
    def identity(self):
        return digest(serial(dict(self.entries)))


def validate(study,name,before,after,proof,policy=None):
    check(type(before) is type(after) is Snapshot,'Not a frozen model')
    a,b=dict(before.entries),dict(after.entries)
    writes=roots(study,name,policy)
    changed={k for k,v in b.items() if v!=a[k]}
    affected=closure(writes)
    if not writes:
        check(not proof and not changed,'KEEP must be identical')
        return changed
    check(writes<=changed<=affected|STATE and not changed&FIXED,'Unauthorized weight change')
    check(set(proof)==affected,'Missing rebuild evidence')
    for k,row in proof.items():
        inputs={source:b[source] for source in GRAPH if k in GRAPH[source]}
        check(set(row)=={'parent','target','inputs','receipt'} and
              row['parent']==before.identity and row['target']==b[k] and row['inputs']==inputs
              and sha(row['receipt']),'Stale dependency or unbound rebuild')
    return changed
