"""Recreate the two recorded decisions in the demo. No simulator launch or arm connection."""
import argparse
from training.revision_v22 import reviewer
from training.revision_v225 import live
from .common import *
from . import port,readout

def replay(sides):
    plan=load(SCHEDULE)['rows']
    frozen=load(LOCK)
    proof=load(readout.PROOF)
    check(proof['lock']==digest(LOCK) and frozen['authority']==digest(REGISTER),'Unbound recordings')
    verify(ROOT,load(REGISTER)['sources'])
    verify(ROOT,load(AUTH)['sources'])
    records={x['slot']:x for x in proof['records']}
    demos=[x for x in plan if x['arm']=='matched' and x['draw']==0 and x['layout'] in sides]
    check(len(demos)==len(sides),'Missing demonstration')
    with port.client() as agent,reviewer.clean() as judge:
        for job in demos:
            # The replay runner opens the saved sensor stream. No inspector or robot API is used.
            actual=readout.verify_trial(job,agent,judge)
            check(serial(actual)==serial(records[job['slot']]),'Different command, prediction or receipt')
            print('Fixture',job['layout'],'  offset and height in mm',actual['choice'],flush=True)
            print('Predicted release and withdrawal',*[round(v,3) for v in actual['predictions']['matched']])
            print('Learned invocations',[(n,live.SKILLS[j]) for n,j,_ in actual['entries']])
            print('Active targets confirmed',actual['active'],'  RGB reviewer',actual['rgb'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture',choices=('IO','OI','both'),default='both')
    args=parser.parse_args()
    replay(('IO','OI') if args.fixture=='both' else (args.fixture,))
