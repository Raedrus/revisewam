"""Precommitted simultaneous one-sided bounds on independent paired draws.

Three one-sided statements per challenger at each of SELECT and VERIFY.
Unknown outcomes take their least favorable values. Arm independence is never
assumed. Independent identically distributed parent draws within a partition
are required for the binomial intervals. A new round needs fresh error budget.
"""
from dataclasses import dataclass
from scipy.stats import beta
from training.revision_v2.contracts import check


@dataclass(frozen=True,slots=True)
class Admission:
    error: float
    min_joint_coverage: float
    max_lost_fraction: float
    max_cost: int
    # arm -> [changed parameters, charged candidate-specific cost]
    accounting: dict

    def validate(self,candidates):
        check(0<self.error<1 and 0<self.min_joint_coverage<=1 and 0<=self.max_lost_fraction<1,
              "Invalid comparison permissions")
        check(type(self.max_cost) is int and self.max_cost>=0 and set(self.accounting)==set(candidates)
            and all(len(row)==2 and all(type(n) is int and n>=0 for n in row) for row in self.accounting.values()),
            "Incomplete competing costs")


def exact(k,n,tail,upper):
    check(0<=k<=n and 0<tail<1,"Invalid endpoint")
    if upper:
        return 1. if k==n else float(beta.isf(tail,k+1,n-k))
    return 0. if k==0 else float(beta.ppf(tail,k,n-k+1))


def robust(observations):
    # Complete a missing parent as a success whenever that could lose a win.
    # On protected rows a missing parent followed by a certain success cannot
    # count as an extra prior win in the denominator.
    n=len(observations)
    check(n>0 and all(type(x) in (bool,type(None)) for pair in observations for x in pair),
          "No protected evidence")
    gains=observations.count((False,True))
    losses=observations.count((True,False))
    adverse=sum(a is not False and b is not True for a,b in observations)
    possible=sum(a is not True and b is not False for a,b in observations)
    certain_kept=observations.count((True,True))
    return dict(n=n,gains=gains,losses=losses,adverse=adverse,kept=certain_kept,
       coverage=sum(None not in r for r in observations)/n,
       lower=(gains-adverse)/n,upper=(possible-losses)/n)


def assess(rows,manifest,stage):
    arm_order=list(manifest["order"])
    rule=Admission(**manifest["admission"])
    rule.validate(arm_order)
    check(stage in ("SELECT","VERIFY") and "KEEP" in arm_order and len(arm_order)==len(set(arm_order)),
          "No selection authority")
    # Half for SELECT over all rivals and half for the one independent test.
    tail=rule.error/(6*(len(arm_order)-1 if stage=="SELECT" else 1))
    references={(s.group,s.match,s.partition):s.sensor_y for s in rows if s.arm=="KEEP"}
    def summarize(arm,kind):
        return robust([(references[r.group,r.match,r.partition],r.sensor_y)
                    for r in rows if r.arm==arm and r.partition==kind])
    scores={}
    for k in {s.arm for s in rows}-{"KEEP"}:
        new,old=summarize(k,"new"),summarize(k,"protected")
        gain=exact(new["gains"],new["n"],tail,False)-exact(new["adverse"],new["n"],tail,True)
        risk=exact(old["adverse"],old["adverse"]+old["kept"],tail,True)
        changes,cost=rule.accounting[k]
        ok=(gain>manifest["threshold"] and risk<=rule.max_lost_fraction and cost<=rule.max_cost and
            min(new["coverage"],old["coverage"])>=rule.min_joint_coverage)
        scores[k]=dict(new=new,protected=old,gain_lower=gain,loss_upper=risk,
            parameters=changes,cost=cost,eligible=ok)
    eligible=[k for k in scores if scores[k]["eligible"]]
    def rank(k):
        s=scores[k]
        return (-s["gain_lower"],s["parameters"],s["cost"],arm_order.index(k))
    return (min(eligible,key=rank) if eligible else "KEEP"),dict(one_sided_error=tail,arms=scores)
