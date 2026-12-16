from pathlib import Path
from training.revision_v22.contracts import ROOT,DESIGN,check,load,verify,digest,hashes,publish,serial,PANEL

BASE=ROOT/'outputs/revision-v225-20261215'
REPORT=ROOT/'reports/revision-v225-20261215'
HERE=Path(__file__).resolve().parent
PLAN=ROOT/'plans/revision-v225-practice.json'
AUTH=REPORT/'practice-authority.json'
CYCLE='v225-practice'
SCHEDULE=REPORT/'practice.json'
STORE=BASE/'practice'
ROSTER=REPORT/'practice-lock.json'
