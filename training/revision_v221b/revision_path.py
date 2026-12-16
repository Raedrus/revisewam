"""A sealed A archive and consequence ranker for offline, fixed-skill experiments.

No live dispatcher, simulator, actor fit or role assignment lives here. A proposal
is valid for its declared continuation only. It carries no motor authority.
"""
from dataclasses import dataclass,fields
import torch
from training.revision_v21.pools import Hand,PickupPrefix,allow_fit,verify_split
from training.revision_v21.relabel import fingerprint
from training.revision_v22 import archive,retrospect,revision,placement,decision
from training.revision_v22.contracts import check,digest,serial,PANEL
from training.revision_v22.discovery import Fit


def contents(packet):
    return archive.signature(*(getattr(packet,f.name) for f in fields(packet)))


@dataclass(frozen=True)
class SealedHands:
    records:tuple
    hands:Hand
    old:torch.Tensor
    reader:str
    seal:str

    def key(self):
        return digest(serial([retrospect.identity(self.records),contents(self.hands),
                              archive.signature(self.old),self.reader]))

    def verify(self):
        allow_fit(self.records,'A_fit')
        check(self.seal==self.key() and not self.old.requires_grad,'Archive changed after K=0 seal')

    @classmethod
    @torch.no_grad()
    def store(cls,core,records,hands):
        allow_fit(records,'A_fit')
        check(type(core) is Fit and core.arm=='OLD' and type(hands) is Hand
              and len(hands.image)==len(records),'Incompatible old reader or hands')
        core.verify()
        verify_split([*core.sources,*records])
        packet=Hand(*(x.detach().clone() for x in hands.triple()))
        code=core.head.reader(*packet.triple()).detach()
        args=(tuple(records),packet,code,fingerprint(core.head.reader))
        return cls(*args,cls(*args,'').key())

    def reread(self,export):
        self.verify()
        check(fingerprint(export.core)==self.reader,'Old hand coordinates changed')
        yes=torch.ones(len(self.records),dtype=torch.bool,device=self.old.device)
        outcome,ledger=archive.read_again(export,fingerprint(export),self.records,self.hands,yes,self.old)
        check(torch.equal(outcome[:,:4],self.old),'Nested old target changed')
        self.verify()
        return outcome,ledger


@dataclass(frozen=True)
class BoundRevision:
    fit:object
    reader:str
    export:str
    key:str

    def verify(self,model):
        model.verify()
        check(self.reader==model.seal and self.export==fingerprint(model.export())
              and self.fit.key==self.fit.identity()
              and self.key==digest(serial([self.reader,self.export,self.fit.key])),'Revision dependency drift')


def reset_only(prefix):
    """This exercise has no authenticated imagined summaries. Forbid future hand evidence."""
    check(type(prefix) is PickupPrefix,'Bad reset schema')
    PickupPrefix(*(getattr(prefix,f.name) for f in fields(prefix)))
    check(not prefix.lift_summary.any() and not prefix.carry_summary.any(),
          'Unverified future evidence in reset forecast')


def fit_revisions(core,reader,dictionary,practice,prefix,*,steps,lr,folds):
    """Export only R, re-read both frozen A partitions, and train matched controls."""
    check(type(reader) is Fit and reader.arm=='EXTEND' and type(prefix) is PickupPrefix,
          'Not a hand-only retrospective path')
    reset_only(prefix)
    dictionary.verify()
    practice.verify()
    verify_split([*dictionary.records,*practice.records,*reader.sources,*core.sources])
    check(dictionary.reader==practice.reader==fingerprint(core.head.reader)
          and reader.head.base is not core.head and fingerprint(reader.head.base)==core.seal,
          'Different parent or shared mutable state')
    export=reader.export()
    updated_dictionary,book_log=dictionary.reread(export)
    targets,fit_log=practice.reread(export)
    records=dictionary.records
    old=archive.seal_coarse(records,dictionary.old)
    opts={}
    seed=torch.initial_seed()
    for name in ('scene','restricted','shuffled'):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            opts[name]=retrospect.fit(old,records,updated_dictionary,practice.records,prefix,targets,
                         point='reset',variant=name,steps=steps,lr=lr,folds=folds)
    check(len({u.dictionary.seal for u in opts.values()})==1 and
          len({fingerprint(u.prior) for u in opts.values()})==1,'Unmatched dictionary or prior')
    opts={k:BoundRevision(v,reader.seal,fingerprint(export),digest(serial([reader.seal,fingerprint(export),v.key])))
          for k,v in opts.items()}
    return opts,dict(core=dictionary.reader,export=fingerprint(export),before=[dictionary.seal,practice.seal],
            dictionary=old.seal,after=opts['scene'].fit.dictionary.seal,book=book_log,fit=fit_log)


@dataclass(frozen=True)
class FutureMenu:
    prefix:PickupPrefix
    coarse:torch.Tensor
    survival:torch.Tensor
    support:torch.Tensor
    local:torch.Tensor
    context:torch.Tensor
    imagined_place:torch.Tensor

    def __post_init__(self):
        n=len(PANEL)
        check(type(self.prefix) is PickupPrefix and len(self.prefix.pickup_key)==n
              and self.coarse.shape==(n,4) and self.support.shape==(n,) and self.support.dtype==torch.bool
              and self.survival.shape==(n,) and self.local.shape==(1,3,128,192)
              and self.context.shape==(1,16,24,384) and self.imagined_place.shape==(n,64),
              'Bad candidate schema')
        for x in (self.coarse,self.survival,self.local,self.context,self.imagined_place):
            check(torch.isfinite(x).all() and not x.requires_grad,'Invalid or differentiable menu')
        reset_only(self.prefix)
        revision.distribution(self.coarse)
        revision.probability(self.survival)
        goal=self.prefix.localized_intent
        for i,point in enumerate(PANEL):
            check(torch.equal(goal[i,-2:],goal.new_tensor(point.normalized())),'Intent ordering')
        for x in (self.prefix.pickup_key,self.prefix.destination,goal[:,:4]):
            check(torch.equal(x,x[:1].expand_as(x)),'Candidates do not share the same observation')


@torch.no_grad()
def rank(reader,bound,menu):
    """Pure comparison of alternative forecasts at one reset, with identical continuation."""
    check(type(bound) is BoundRevision,'Missing reader binding')
    bound.verify(reader)
    update=bound.fit
    check(type(menu) is FutureMenu and type(reader) is Fit and reader.arm=='EXTEND'
          and update.point=='reset' and update.key==update.identity(),'Mutable or incompatible ranker')
    menu.__post_init__()  # tensors can change even when the dataclass is frozen
    reader.verify()
    if not bool(menu.support.any()):return dict(choice=None,reason='outside_support')
    prior=update.prior(menu.prefix)
    response=update.residual(menu.prefix,prior)
    after=torch.where(menu.support[:,None,None],response,prior)
    v=reader.head.base.encode_fixture(menu.local,menu.context)
    fixture=tuple(x.expand(len(PANEL),*x.shape[1:]) for x in v)
    payoff=placement.integrate(reader.head,update.dictionary,fixture,menu.imagined_place,reader.evidence)
    basis=digest(serial([reader.seal,update.dictionary.seal,contents(menu.prefix),
                        archive.signature(menu.local,menu.context,menu.imagined_place)]))
    def factors(r):return revision.Factors(menu.survival,menu.coarse,r,payoff,basis)
    delta=revision.explain(factors(prior),factors(after),menu.support)
    def select(x):
        flags=[None if v else 'unsupported' for v in menu.support.tolist()]
        values=[float(z) if ok else None for z,ok in zip(x,menu.support,strict=True)]
        return decision.choose(tuple(decision.Option('GRASP',a) for a in PANEL),values,flags)[0]
    chosen=select(delta['after'])
    old=select(delta['before'])
    if chosen is not None:
        check(chosen==int(delta['winner']) and old==int(delta['incumbent']),'Different winner')
    return dict(choice=chosen,incumbent=old,certified=bool(delta['certified']),basis=basis,
           **{k:delta[k].tolist() for k in ('before','after','coarse','within','radius')})
