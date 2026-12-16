"""Pathlib binding and independent missing-global check on the sealed replay module."""
import builtins
import os
from pathlib import Path
import symtable
import sys
import traceback
from . import lip_audit as replay
from .contracts import HERE,REPORT,OUT,check,digest,load,publish

LOCK=REPORT/'lip-check-launch.json'
LOG=OUT/'logs/lip-IO-original.log'


def missing(module):
    path=Path(module.__file__)
    def visit(t):
        for x in t.get_symbols():
            if x.is_global() and x.is_referenced():yield x.get_name()
        for c in t.get_children():yield from visit(c)
    return set(visit(symtable.symtable(path.read_text(),str(path),'exec')))-set(vars(builtins))-set(vars(module))


def check_launch():
    replay.Path=Path
    check(not missing(replay),'Unbound launch names')
    replay.rows()
    check(load(LOCK)['launch']==digest(HERE/'lip_launch.py') and
          load(LOCK)['auth']==digest(replay.AUTH) and load(LOCK)['log']==digest(LOG),'Different authority')


if __name__=='__main__':
    if sys.argv[1:]==['bind']:
        check(not replay.BASE.exists() and "NameError: name 'Path' is not defined" in LOG.read_text()
              and missing(replay)=={'Path'},'Wrong pre-lease failure')
        publish(LOCK,dict(launch=digest(HERE/'lip_launch.py'),auth=digest(replay.AUTH),
                     log=digest(LOG),charges=0,change='Import pathlib.Path for host preflight. No experiment changes.'))
        check_launch()
    else:
        try:
            check_launch()
            replay.run(*sys.argv[1:])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
