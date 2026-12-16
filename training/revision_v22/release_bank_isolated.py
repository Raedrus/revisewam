"""Run the same offline proof with a model-only namespace package in the worker."""
from contextlib import contextmanager
from unittest.mock import patch
import time
import sys
from . import release_bank_check as proof
from .contracts import ROOT,REPORT,OUT,HERE,load,check,verify,digest,publish

AUTH=proof.valid.REPORT/'candidate-bank-isolation.json'
LOG=OUT/'logs/optical-bank-replay.log'
OMIT=ROOT/'training/world_model/__init__.py'


def selected():
    return [f for f in proof.modules() if f!=OMIT]


def register():
    old=load(proof.AUTH)
    verify(ROOT,old['sources'])
    check(not proof.RESULT.exists() and not AUTH.exists() and OMIT in proof.modules()
          and "No module named 'training.world_model.dataset'" in LOG.read_text(),'Wrong failure')
    files=dict(old['sources'])
    files.update({str(f.relative_to(ROOT)):digest(f) for f in (proof.AUTH,HERE/'release_bank_isolated.py',LOG)})
    publish(AUTH,dict(old,sources=files,parent=digest(proof.AUTH),created_ns=time.time_ns(),
          diagnosis='Before the first motor call, the package initializer attempted to import the unavailable dataset.',
          change='Omit world_model/__init__.py. Load the same model definitions as a namespace package. No data module.',
          training=False,confirmation=False,live=False))


@contextmanager
def amended():
    files=selected()
    with patch.object(proof,'AUTH',AUTH),patch.object(proof,'modules',lambda:files):
        yield


if __name__=='__main__':
    if sys.argv[1:]==['register']:
        register()
    elif sys.argv[1:]==['audit']:
        with amended():
            proof.audit()
    else:
        check(sys.argv[1:]==['startup'],'Unknown action')
        with amended(),proof.worker() as (call,key):
            print('Isolated startup',key)
