"""M2 development-only runner. No task grading, promotion or confirmation launch."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
REPORT=ROOT/'reports/revision-v22-release-20261215'
OUT=ROOT/'outputs/revision-v22-20261215'


def read(path):
    return json.loads(path.read_bytes())


def run(name,*args):
    subprocess.run([sys.executable,'-B','-u','-m','training.revision_v22.'+name,*args],
                   cwd=ROOT,check=True)


def status():
    def record(stem):
        path=REPORT/(stem+'.json')
        return read(path) if path.exists() else {}
    def signed(cycle):
        return len(list((OUT/'signed-sources'/cycle).glob('*.json')))
    branch=record('actor-valid-result')
    motor=record('place-qualification-sensor')
    bank=record('candidate-bank-replay')
    return dict(phase='B',milestone='M2',exploratory_assigned=112,
        exploratory_sealed=len(list((OUT/'clearance-demo/reviews').glob('*.json'))),
        exploratory_replays=len(list((OUT/'clearance-demo/upstream-replay').glob('*.json'))),
        signed_starts={k:signed(k) for k in ('place-demo','place-practice','place-validation',
                                            'place-qualification','matched-place')},
        development_candidate=branch.get('candidate'),sensor_screen=motor.get('sensor_screen'),
        lost_wins={k:v['paired']['losses'] for k,v in motor.get('stats',{}).items()},
        bank_replayed=sum(bank.get('commands',{}).values()),numerical_pass=bank.get('numerical_pass'),
        actor_qualified=False,autonomous_routing=False,promotion=False,confirmation=False)


def stage(name,args,receipt):
    if not (REPORT/receipt).exists():run(name,*args)
    if not (REPORT/receipt).exists():raise RuntimeError('Missing receipt '+receipt)
    return read(REPORT/receipt)


def clone():
    if not all((REPORT/k).exists() for k in ('clearance-demo-result.json','upstream-replay.json',
                                              'decoder-parity.json')):
        raise RuntimeError('Await complete demonstration and replay evidence')
    probe=stage('signed_demo',['probe'],'signed-pose-probe.json')
    if probe['context'] is None:
        print('No eligible teacher and context. Retain all failures. No model fit.')
        return
    stage('release_fit',['register'],'clone-authority.json')
    rec=stage('release_fit',['fit'],'clone-fit.json')
    print('Learner-state prerequisite',rec['rollin_prerequisite'])


def rollins():
    if read(REPORT/'clone-fit.json')['rollin_prerequisite'] is not True:
        raise RuntimeError('Clone ineligible for learner practice')
    stage('release_rollin',['register'],'rollin-authority.json')
    stage('release_replay',['register'],'rollin-replay-authority.json')
    stage('release_refit',['register'],'correction-authority.json')
    for layout in ('IO','OI'):run('release_rollin',layout)
    stage('release_rollin',['close'],'place-practice-sources.json')
    stage('release_replay',['run'],'rollin-replay.json')
    evidence=stage('release_refit',['audit'],'correction-support.json')
    if not evidence['eligible']:
        print('Missing correction evidence. No fit.')
        return
    rec=stage('release_refit',['refit'],'correction-fit.json')
    print('Eligible for separately registered development comparison',rec['prerequisites'])


if __name__=='__main__':
    if sys.argv[1:]==['status']:print(json.dumps(status(),indent=2))
    elif sys.argv[1:]==['clone']:clone()
    elif sys.argv[1:]==['practice']:rollins()
    else:raise SystemExit('Use status, clone or practice')
