"""Versioned declaration of the live experiment, fixed before fitting or opening held roles."""
import time
from .common import *
from . import live,fit,packets,port


def register():
    check(not any(p.exists() for p in (packets.CHECKPOINT,live.PROTOCOL,fit.MODEL,live.RECORDS,ROSTER)),
          'The live design must precede the close of practice')
    cfg=dict(cycle=live.CYCLE2,parents=4,attempts=64,seed=225657,arms=list(live.ARMS),
       practice=digest(AUTH),fit=digest(packets.FIT_AUTH),architecture=digest(DESIGN),
       stage='Old-task M3 release and sensor-to-motor integration only',
       family='Free pickup. Two familiar Candidate B center-obstruction fixtures. 4 new disjoint setups at the same wider bounds as practice. All eight methods on both. No scheduled action or skill. Reinitialize from distinct fresh sensor captures. Keep order fixed by seed.',
       gate='Keep every issued start and report both overall and matched counts. Match pair against world within 2 mm, 2 degrees and max joint 0.0001. Report whether at least 6/8 world attempts open and withdraw clearly with at least one per fixture. Only describe a positive incremental screen if all pairs match, at least one decision changes with the predicted holds exchanged, and wins exceed losses against direct, empirical fixed, retrieval, endpoint and swapped individually. No population claim. Do not promote.',
       comparison='World uses the mean of the three signed models. Rank seven actions by A-side transport times expectation of B-side confirmed opening and withdrawal over the predicted hold distribution. Use the learned option support on all arms. Direct uses reset views and normalized command. Retrieval uses nearest same-command route experience. Fixed uses training mean with deterministic first tie. Swapped rotates the hold distribution, holding scene, transport and option support fixed. Endpoint substitutes the direct endpoint in forecast inputs without refitting and retains auxiliary features. It is a substitution check. Center is the historical zero offset. Cold clears all policy and task memory at each completed nonterminal handoff, withholding the previous skill and task clock. The runner can veto a repeated attempt.',
       evidence='A registered decision must precede the corresponding actuator proposal. Recreate native camera frames and all decisions, policy proposals, generic bounded targets and simulator writes. The clock and achieved events are recorded. A learned score cannot be called a routing advance unless at least 4 of 8 world starts offered multiple motor skills and a separately registered intervention shows benefit. Raw optical outcomes and independent physical scoring follow sensor decisions. Keep every unscored or refused start in the denominator.',
       video='Use the first scheduled parent on both layouts for world and cold. Report any ordinary failure and abstention with a pointer to the earliest recording of each. No replacements.',
       resources='Serial Isaac Sim. Require at least 14000 MiB available host and 12000 MiB GPU and 20 GB free disk before startup. Require 5000 MiB and 15 GB before each lease. Reacquire only unused signed slots after a reserve pause. No reissues after reset. Keep incomplete slots charged and disclose technical failures.',
       roles='Every slot is intervention_test. External snapshots stay outside model and fit directories. Freeze raw reviewer, reduction, joints, models and comparisons before scoring.',
       retrain=False,qualification=False,promotion=False,confirmation=False)
    files=[HERE/(n+'.py') for n in ('common','register','models','port','inference','sensors','live','audit',
            'practice','ledger','score','external','fit','packets','routing','learn','tests/test_control')]
    files.extend([ROOT/'training/revision_v2/rgb.py',ROOT/'training/revision_v22/journal.py',
                  ROOT/'training/revision_v22/controller.py',packets.FIT_PLAN,packets.FIT_AUTH,DESIGN])
    publish(live.PROTOCOL,cfg)
    roster=live.roster()
    publish(REPORT/'live-design.json',dict(plan=digest(live.PROTOCOL),created=time.time_ns(),
            sources=hashes(files),rows=digest(serial(roster)),qualified=False))
    print('Reserved',len(roster),'executions under disjoint parents')


if __name__=='__main__':register()
