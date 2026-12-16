"""Partial readout for one charged fixed-control start only. Replay every other start unchanged."""
from unittest.mock import patch
import sys
from . import audit,recovery as fix,live as t
from .common import *

original=audit.audit


def one(row,model,judge):
    if row['slot']!=fix.KEY:return original(row,model,judge)
    fix.verify_recovery()
    d,head=fix.interrupted()
    return dict(slot=fix.KEY,draw=row['draw'],layout=row['layout'],arm=row['arm'],status='interrupted',
          first=d,choice=d['intent'],predictions=None,entries=[[0,0,d['goal']]],cuts=[],
          seal=digest(t.RECORDS/fix.KEY/'seal.json'),head=head,blind=digest(t.BLIND/(fix.KEY+'.json')),
          rgb='u',calls=1,active=1,writes=1,frames=1,fresh=0,ambiguous=0,switch=0,reset=None,
          events=None,release=False,sensor=False,hold=0,fully_replayed=False)


if __name__=='__main__':
    fix.verify_recovery()
    with patch.object(audit,'audit',one):audit.run('--full' in sys.argv)
