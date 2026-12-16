"""Development headroom, measured only after the complete outcome lock.

The achieved rate of a fixed action is observable. The hindsight envelope
is an analysis statistic and is never a training label or a live choice.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from itertools import combinations
from .contracts import PANEL,check
from .registry import sha

FOUR=tuple((x,13) for x in (-12,0,12,32))
SEVEN=tuple((p.x,p.z) for p in PANEL)


@dataclass(frozen=True,slots=True)
class Trial:
    slot:str
    parent:str
    condition:str
    match:str
    repeat:int
    action:tuple
    completed:bool|None
    clear_miss:bool
    eligible:bool
    matched:bool

    def __post_init__(self):
        check(all(map(sha,(self.slot,self.parent,self.match))) and self.condition and
              type(self.repeat) is int and self.repeat>=0 and type(self.completed) in (bool,type(None))
              and all(type(x) is bool for x in (self.clear_miss,self.eligible,self.matched)),
              'Typed assay only')
        check((not self.clear_miss or self.completed is False) and
              (self.eligible or self.completed is not True),'Impossible outcome')


def screen(assigned,rows,actions,*,routing=False,repeats=2):
    check(len(assigned)==len(set(assigned))==len(rows)>0 and
          set(assigned)=={r.slot for r in rows} and all(type(r) is Trial for r in rows),
          'Missing, substituted or uncharged starts')
    check(repeats>=2 and len(actions)==len(set(actions)) and
          (actions in (FOUR,SEVEN) if not routing else
           len({a[0] for a in actions})==len(actions)>=2 and
           all(a[0] in ('GRASP','CARRY','PLACE') for a in actions)),'Different options required')
    menus=defaultdict(dict)
    for r in rows:
        key=(r.parent,r.condition,r.match)
        index=(r.action,r.repeat)
        check(index not in menus[key],'Repeated attempt')
        menus[key][index]=r
    required={(a,i) for a in actions for i in range(repeats)}
    check(all(set(v)==required for v in menus.values()),'All repeats and alternatives required')
    fixed={}
    for action in actions:
        answers=[r.completed for r in rows if r.action==action]
        fixed[str(action)]=dict(n=len(answers),confirmed=answers.count(True),
                unknown=answers.count(None),certain_failures=answers.count(False))
    supported=unanimous_failure=uncertain=upper=repeatable=control=0
    direction=defaultdict(set)
    for (parent,condition,_),attempts in menus.items():
        yes={a:tuple(attempts[a,i].completed for i in range(repeats)) for a in actions}
        supported_here=[a for a in actions if all(attempts[a,i].eligible and attempts[a,i].matched
                                                   for i in range(repeats))]
        count=len(supported_here)
        supported+=count>=2
        control+=count==1
        unanimous_failure+=all(r.completed is False for r in attempts.values())
        uncertain+=any(r.completed is None for r in attempts.values())
        upper+=max(z.count(True) for z in yes.values())
        repeatable+=max(z.count(True) for z in yes.values())==repeats
        for a,b in combinations(supported_here,2):
            if yes[a].count(True)==repeats and yes[b].count(False)==repeats:
                direction[(a,b,condition)].add(parent)
            if yes[b].count(True)==repeats and yes[a].count(False)==repeats:
                direction[(b,a,condition)].add(parent)
    reciprocal=[(str(a),str(b),c,d) for (a,b,c),parents in direction.items() if len(parents)>=2
                for (i,j,d),others in direction.items() if i==b and j==a and d!=c and len(others)>=2]
    ceiling=max(v['confirmed'] for v in fixed.values())
    worst_fixed=max(v['confirmed']+v['unknown'] for v in fixed.values())
    denominator=len(menus)*repeats
    return dict(assigned=len(rows),parents=len({r.parent for r in rows}),menus=len(menus),
        fixed=fixed,best_fixed=ceiling/denominator,envelope=upper/denominator,
        adverse_headroom=(upper-worst_fixed)/denominator,all_failed=unanimous_failure,
        unknown_menus=uncertain,repeatable=repeatable,clear_geometric_misses=sum(r.clear_miss for r in rows),
        competition=supported/len(menus),only_one=control/len(menus),reciprocal=reciprocal,
        has_opportunity=bool(reciprocal and upper>worst_fixed and (not routing or supported>=.4*len(menus))),
        validates_routing=False,confirms_transfer=False)
