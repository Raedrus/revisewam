"""Transactional C1/C2 gate with irreversible allocations and independent verification.

A successful software receipt alone conveys no authority to execute a physical task.
The experiment registry supplies disjoint roles and a fixed cumulative error budget.
"""
from dataclasses import asdict,replace
from pathlib import Path
from training.revision_v21.admission import Admission,assess
from training.revision_v21.forks import Round,Score,paired,durable
from .contracts import check,digest,load
from .registry import sha
from .compatibility import STUDIES,validate
from .backend import Store


class Competition:
    """The public active model is the final validated commit, otherwise the original parent."""
    def __init__(self,path,store):
        check(type(store) is Store,'Content store required')
        self.store=store
        self.path=Path(path)
        self.round=Round(self.path)

    def start(self,*,alarm,study,parent,children,proofs,policy,prior_slots,excluded,budgets,
              threshold,admission,practice,max_interactions,authority):
        check(sha(alarm) and sha(authority) and study in STUDIES and type(admission) is Admission
              and set(children)==set(proofs)==set(STUDIES[study]),'Incomplete comparison')
        check((study=='C2')==(policy is not None),'Invalid policy permission')
        check(len(prior_slots)==len(set(prior_slots)) and len(excluded)==len(set(excluded))
              and set(budgets)=={'SELECT','VERIFY'} and
              all(len(pair)==2 and all(type(n) is int and n>0 for n in pair) for pair in budgets.values())
              and 0<=threshold<1 and type(practice) is int and practice>=0,'Unregistered costs')
        order=STUDIES[study]
        admission.validate(order)
        n=practice+len(order)*sum(budgets['SELECT'])+2*sum(budgets['VERIFY'])
        check(type(max_interactions) is int and n<=max_interactions,'Insufficient budget')
        old=self.store.verify(parent)
        for name in order:
            child=self.store.verify(children[name])
            validate(study,name,old,child,proofs[name],policy if name=='POLICY' else None)
            self.store.validate_evidence(name,proofs[name])
        self.path.mkdir(exist_ok=False,parents=True)
        durable(self.path/'parent.json',dict(study=study,alarm=alarm,parent=parent,candidates=children,
                dependencies=proofs,order=list(order),threshold=threshold,budgets=budgets,practice=practice,
                max_interactions=max_interactions,excluded=sorted(excluded),prior_slots=sorted(prior_slots),
                authority=authority,policy=policy,admission=asdict(admission),storage_test_only=False))
        return digest(self.path/'parent.json')

    def manifest(self,root):
        path=self.path/'parent.json'
        check(digest(path)==root,'Registration changed')
        return load(path)

    def reserve(self,root,role,slots):
        m=self.manifest(root)
        check(role in ('SELECT','VERIFY') and all(type(x) is Score and x.slot not in m['prior_slots']
              and x.authority==m['authority'] and all(map(sha,(x.group,x.match,x.slot))) for x in slots),
              'Prior exposure or unequal authority')
        if role=='VERIFY':
            self.replay(m,'SELECT')
        self.round.reserve(role,slots)
        return digest(self.path/(role+'-charged.json'))

    def replay(self,m,role):
        proof=load(self.path/(role+'-result.json'))
        lease=self.path/(role+'-charged.json')
        frozen=load(lease)
        check(proof['cost']==digest(lease) and frozen['parent']==digest(self.path/'parent.json')
              and frozen['rows']==[dict(r,sensor_y=None) for r in proof['rows']],'Broken comparison')
        rows=[Score(**r) for r in proof['rows']]
        models=m['candidates']
        if role=='VERIFY':
            chosen=self.replay(m,'SELECT')
            check(chosen!='KEEP','No verification after KEEP')
            models={k:models[k] for k in ('KEEP',chosen)}
            first=load(self.path/'SELECT-charged.json')['rows']
            check(not {r['group'] for r in first}&{r.group for r in rows} and
                  not {r['slot'] for r in first}&{r.slot for r in rows},'Repeated verification')
        check(all(r.authority==m['authority'] and r.group not in m['excluded'] and
                  r.slot not in m['prior_slots'] for r in rows),'Unauthorized assessment')
        expected=paired(rows,role,models,*m['budgets'][role])
        choice,bounds=assess(rows,m,role)
        check(frozen['models']==models and proof['decision']==choice and proof['statistics']==expected
              and proof['bounds']==bounds,'Selection failed independent replay')
        return choice

    def submit(self,root,role,allocation,rows):
        m=self.manifest(root)
        check(role in ('SELECT','VERIFY') and digest(self.path/(role+'-charged.json'))==allocation,
              'No pre-motion charge')
        for arm,key in load(self.path/(role+'-charged.json'))['models'].items():
            self.store.verify(key)
            self.store.validate_evidence(arm,m['dependencies'][arm])
        if role=='VERIFY':self.replay(m,'SELECT')
        decision=self.round.close(role,rows)
        check(self.replay(m,role)==decision,'Inconsistent choice')
        return decision

    def active(self,root):
        m=self.manifest(root)
        parent=self.store.verify(m['parent'])
        if (self.path/'rollback.json').exists() or not (self.path/'committed.json').exists():
            return parent.identity
        try:
            arm=self.replay(m,'VERIFY')
            key=self.round.current()
            check(key==m['candidates'][arm] and arm!='KEEP','Unverified switch')
            self.store.verify(key)
            self.store.validate_evidence(arm,m['dependencies'][arm])
            return key
        except (ValueError,KeyError,TypeError,OSError,IndexError):
            # Quarantine is sticky. Restoring a file cannot reactivate this child.
            with self.round.lock():
                flag=self.path/'rollback.json'
                if not flag.exists():durable(flag,dict(reason='corrupt_child_or_receipt',root=root))
            return parent.identity

    def charges(self,root):
        m=self.manifest(root)
        return m['practice']+sum(len(load(f)['rows']) for f in self.path.glob('*-charged.json'))

    def interrupt(self,root):
        self.manifest(root)
        self.round.interrupt()
