"""Development-only evidence gates. No simulator verdicts or cross-family pooling."""
from collections import Counter,defaultdict
from dataclasses import dataclass
import math
import numpy as np
from scipy.stats import spearmanr
from .contracts import ROOT,PANEL,load,check
from .events import Outcome,SKILLS
from .registry import sha

ACQUISITION=ROOT/'plans/revision-v2-acquisition.json'
CONTROLS=ROOT/'plans/revision-v2-policy-controls.json'


@dataclass(frozen=True,slots=True)
class BlindPair:
    slot:str
    parent:str
    family:str
    origin:str
    answer:str
    reference:str
    ready:bool

    def __post_init__(self):
        check(sha(self.slot) and sha(self.parent) and self.family and self.origin in ('isolated','execution')
              and self.answer in ('s','u','m') and self.reference in ('s','u','m') and
              type(self.ready) is bool,'Unregistered reference')


def visual(rows):
    check(rows and all(type(r) is BlindPair for r in rows) and
          len({(r.family,r.origin) for r in rows})==1 and len({r.slot for r in rows})==len(rows),
          'Missing, duplicate or pooled reviewer challenges')
    eligible=[r for r in rows if r.ready]
    parents=len({r.parent for r in eligible})
    known=[r for r in eligible if 'u' not in (r.answer,r.reference)]
    reference=Counter(r.reference for r in known)
    agreement=sum(r.answer==r.reference for r in known)
    false=sum(r.reference=='m' and r.answer=='s' for r in known)
    passed=parents>=16 and min(reference['s'],reference['m'])>=3 and len(known)>=.8*len(eligible) and \
           agreement>=.9*len(known) and not false
    return dict(family=rows[0].family,origin=rows[0].origin,assigned=len(rows),eligible=len(eligible),
                parents=parents,known=len(known),agreement=agreement,seats=reference['s'],
                misses=reference['m'],false_seats=false,passed=bool(passed))


@dataclass(frozen=True,slots=True)
class Competence:
    slot:str
    parent:str
    family:str
    policy:str
    layout:str
    goal:tuple
    events:Outcome
    termination:str
    contact_mm:float|None
    early:bool
    unsafe:int
    assistance:int
    max_ns:int
    verified:bool

    def __post_init__(self):
        check(all(map(sha,(self.slot,self.parent,self.policy))) and self.family and self.layout and
              self.goal in {(p.x,p.z) for p in PANEL} and type(self.events) is Outcome and
              self.events.scope.required==SKILLS and self.termination in
              ('withdrawn','abort','abstain','expired','missing','stop') and
              (self.contact_mm is None or math.isfinite(self.contact_mm)) and
              type(self.early) is type(self.verified) is bool and
              all(type(i) is int and i>=0 for i in (self.unsafe,self.assistance,self.max_ns)),
              'Bad competency receipt')


def summarize(rows,response):
    check(rows and all(type(r) is Competence for r in rows) and
          len({(r.family,r.layout,r.policy) for r in rows})==1 and
          len({r.slot for r in rows})==len(rows),'Single compatible family, layout and actor required')
    cfg=load(ACQUISITION)['qualification']
    controls=load(CONTROLS)['individual']
    groups=defaultdict(list)
    for r in rows:groups[r.parent].append(r)
    required={(p.x,p.z) for p in PANEL}
    rates=[]
    contacts=[]
    for values in groups.values():
        check(len(values)==len(required) and {r.goal for r in values}==required,'Incomplete panel')
        visible=[r for r in values if r.contact_mm is not None]
        if len(visible)>=5 and len({r.goal[0] for r in visible})>=3:
            a=spearmanr([r.goal[0] for r in visible],[r.contact_mm for r in visible]).statistic
            if math.isfinite(a):contacts.append(float(a))
        rates.append(sum(r.events.Y.value is True for r in values)/len(values))
    wins=sum(r.events.Y.value is True for r in rows)
    unknown=sum(r.events.Y.value is None for r in rows)
    n=len(rows)
    lift=sum(r.events.L.value is True for r in rows)
    hand=sum(all(getattr(r.events,k).value is True for k in 'LCA') for r in rows)
    # Preserve unsuccessful outcomes and separately count measured withdrawals.
    placed=sum(r.termination=='withdrawn' for r in rows)
    known=sum(r.termination=='withdrawn' and r.events.visual!='u' for r in rows)
    openings=[r for r in rows if r.events.O.value is True]
    withdrew=sum(r.events.W.value is True for r in openings)
    judged=sum(r.events.S.value is not None for r in openings)
    aborted=sum(r.termination in ('abort','expired','missing') for r in rows)
    gates=dict(
        parents=len(groups)>=cfg['min_complete_draws'],lift=lift>=n*cfg['min_lift_rate'],
        handoff=lift>0 and hand>=lift*cfg['min_arrival_given_lift'],placed=placed>=cfg['min_placements'],
        coverage=placed>0 and known>=placed*cfg['min_complete_visual_coverage'],
        goal=sum(a>=cfg['min_spearman_contact'] for a in contacts)>=cfg['min_control_effect_draws'],
        seats=wins>=n*cfg['min_visual_seat_rate_per_start'],aborts=aborted<=n*cfg['max_abort_rate'],
        isolated=all(r.verified and not r.assistance for r in rows),
        arrivals=hand>=max(controls['min_handoffs'],controls['min_prepared_arrivals_per_layout']),
        release=len(openings)>=controls['min_opening_events'],
        withdrawal=hand>0 and withdrew>=hand*controls['min_withdrawal_rate_given_arrival'],
        precision=judged>0 and wins>=judged*controls['min_release_precision_known'],
        early=sum(r.early for r in rows)<=controls['max_early_opening_during_transport'],
        unsafe=sum(r.unsafe for r in rows)<=controls['max_unsafe_accepted_commands'],
        latency=all(0<r.max_ns<=controls['max_inference_ns'] for r in rows),
        interruption=not controls['abort_on_interruption'] or all(r.termination!='missing' for r in rows),
        responsive=set(response)==set(SKILLS) and all(math.isfinite(v) and
              v>=controls['min_closed_loop_command_response'] for v in response.values()))
    resample=np.random.default_rng(614).choice(rates,size=(10000,len(rates)))
    return dict(n=n,parents=len(groups),lifts=lift,arrivals=hand,withdrawn=placed,opened=len(openings),
                clear=withdrew,reviewable=known,seated=wins,unknown=unknown,aborted=aborted,
                refused=sum(r.termination=='abstain' for r in rows),
                confirmed=wins/n,bounds=[wins/n,(wins+unknown)/n],contact_ranks=contacts,
                bootstrap=np.quantile(resample.mean(1),[.025,.975]).tolist(),
                checks=gates,screened=all(gates.values()),promotion=False)
