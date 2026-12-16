"""Bind the missing pathlib import before opening the original demonstration worker."""
from pathlib import Path
import os
import sys
import traceback
from . import demo_support as study
from .contracts import OUT,HERE,REPORT,digest,publish,load,check

PATCH=REPORT/'teacher-support-launch.json'
ERROR=OUT/'logs/demo-IO.log'


def bind():
    check(not study.BASE.exists() and "NameError: name 'Path' is not defined" in ERROR.read_text(),
          'Only a pre-lease import failure')
    study.jobs()
    publish(PATCH,dict(authorization=digest(study.AUTH),cause=digest(ERROR),launcher=digest(HERE/'demo_launch.py'),
            consumed_before_fix=0,change='Provide pathlib.Path for the host memory preflight. No model or schedule change.'))


def repaired(layout):
    cfg=load(PATCH)
    check(cfg['authorization']==digest(study.AUTH) and cfg['launcher']==digest(HERE/'demo_launch.py')
          and cfg['cause']==digest(ERROR),'Changed launcher')
    study.Path=Path
    study.worker(layout)


if __name__=='__main__':
    if sys.argv[1:]==['bind']:bind()
    else:
        try:repaired(sys.argv[1])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
