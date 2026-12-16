"""Version 2 of the packaging manifest. Restore the optical foreground dependency."""
from contextlib import contextmanager
from unittest.mock import patch
import sys
import time
from . import carry_port as port
from .contracts import ROOT,HERE,OUT,load,check,hashes,verify,digest,publish

MISSING=ROOT/'training/revision_v21/handoff.py'
FAILURE=port.REPORT/'startup-failure.txt'
AUTH=port.REPORT/'package-v2.json'
RESULT=port.REPORT/'preflight-v2.json'
original=port.runtime_files


def runtime_files():
    return [*original(),MISSING]


def register():
    verify(ROOT,load(port.AUTH)['sources'])
    log=(OUT/'carry-range/logs/port.log').read_bytes()
    check(b"ModuleNotFoundError: No module named 'training.revision_v21.handoff'" in log
          and not port.RESULT.exists() and MISSING not in original(),'Wrong repair')
    publish(FAILURE,log)
    publish(AUTH,dict(sources=hashes([*runtime_files(),port.AUTH,HERE/'carry_port_package.py',FAILURE]),
          created=time.time_ns(),prior=digest(port.AUTH),addition=str(MISSING.relative_to(ROOT)),
          policy_changes=False,live=False,training=False,confirmation=False))


@contextmanager
def packaged():
    verify(ROOT,load(AUTH)['sources'])
    verify(ROOT,load(port.AUTH)['sources'])
    check(load(AUTH)['prior']==digest(port.AUTH) and set(runtime_files())-set(original())=={MISSING},
          'Unexpected dependency')
    with patch.object(port,'runtime_files',runtime_files):
        yield


@contextmanager
def isolated():
    with packaged(),port.isolated() as worker:yield worker


def run():
    with packaged():return dict(port.preflight(),package=digest(AUTH))


if __name__=='__main__':
    if sys.argv[1:]==['register']:register()
    elif sys.argv[1:]==['preflight']:publish(RESULT,run())
    elif sys.argv[1:]==['verify']:check(load(RESULT)==run(),'Different isolated requests')
    else:raise ValueError('Wrong operation')
