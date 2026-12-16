from pathlib import Path
from training.revision_v225.common import ROOT,DESIGN,PANEL,serial,digest,check,hashes,load,verify,publish
from training.revision_v225.common import BASE as PRIOR,REPORT as LEGACY

BASE=PRIOR/'matched'
HERE=Path(__file__).resolve().parent
REPORT=LEGACY/'matched'
PLAN=ROOT/'plans/revision-v225b.json'
CYCLE='v225-continuous'
AUTH=REPORT/'design.json'
BUNDLE=REPORT/'bundle.json'
MEMORY=BASE/'memory.pt'
REGISTER=REPORT/'authority.json'
SCHEDULE=REPORT/'jobs.json'
STORE=PRIOR/CYCLE
LOCK=REPORT/'closure.json'
RESULT=REPORT/'sensor.json'
SCORE=REPORT/'independent.json'
BLIND=BASE/'blind'
SINK=BASE/'external-only'
