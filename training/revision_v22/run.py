"""Read-only status, offline verification, tests and resumption of registered M2 work.

The first wiring lease has no re-entry path. No new panel can be enrolled by
this command. The entry workers also enforce their own lease and authority.
"""
from pathlib import Path
from collections import Counter
import argparse
import json
import sys
import subprocess

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/revision-v22-20261215'
REPORT=ROOT/'reports/revision-v22-20261215'


def load(f):return json.loads(f.read_bytes())


def counts_for(name,base):
    schedule=load(REPORT/(name+'-assignments.json'))['rows']
    progress={}
    for layout in ('IO','OI'):
        counts=Counter()
        for row in schedule:
            if row['layout']!=layout:continue
            f=base/row['slot']
            counts['assigned']+=1
            if (f/'seal.json').exists():counts['sealed']+=1
            elif f.exists():counts['charged_open']+=1
            else:counts['unused']+=1
        progress[layout]=dict(counts)
    return progress


def status():
    progress=counts_for('entry',OUT/'entry')
    verdict=REPORT/'entry-verdict.json'
    joint=REPORT/'supported-motor-authority.json'
    assessment=REPORT/'supported-motor-sensor.json'
    return dict(phase='B',milestone='M2',wiring_remaining=0,physical=progress,
       predictions_locked=(REPORT/'entry-predictions.json').is_file(),
       independent_reference_locked=(REPORT/'entry-optical-reference.json').is_file(),
       combined_handoff_screen=load(verdict)['eligible_for_motor_qualification'] if verdict.exists() else None,
       supported_motor=counts_for('supported-motor',OUT/'supported-motor'/'slots') if joint.exists() else None,
       supported_blind_lock=(REPORT/'supported-motor-lock.json').is_file(),
       supported_motor_screen=load(assessment)['sensor_screen'] if assessment.exists() else None,
       actor_qualified=False,autonomous_routing_validated=False,revision_validated=False,
       confirmation_authorized=False)


def resume():
    # Reevaluate after each step. Separate interpreters for each simulator
    # and inference phase. Never run a reference reader before the prediction lock.
    for layout in ('IO','OI'):
        screen=status()['physical'][layout]
        if screen.get('unused'):
            run(['-m','training.revision_v22.entry',layout])
        screen=status()['physical'][layout]
        if screen.get('charged_open') or screen.get('unused'):
            raise RuntimeError('Unsealed charged start. Preserve the lease and investigate.')
    for stage,receipt in (('predict','entry-predictions'),('reference','entry-optical-reference'),
                          ('score','entry-verdict')):
        if not (REPORT/(receipt+'.json')).exists():
            run(['-m','training.revision_v22.entry_audit',stage])
    if not (REPORT/'entry-film.json').exists():
        run(['-m','training.revision_v22.entry_film','render'])
    run(['handoff/check_v22.py','--full','--complete'])


def supported():
    """Run only an already allocated flat2 assessment. Grading remains a separate executable."""
    if not (REPORT/'supported-motor-authority.json').exists():
        raise RuntimeError('No active one-family assessment')
    for layout in ('IO','OI'):
        counts=status()['supported_motor'][layout]
        if counts.get('charged_open'):
            raise RuntimeError('Charged partial start. No automatic replacement.')
        if counts.get('unused'):
            run(['-m','training.revision_v22.joint',layout])
    if not status()['supported_blind_lock']:
        run(['-m','training.revision_v22.joint_audit','lock'])
    if status()['supported_motor_screen'] is None:
        for job in ('replay','summary'):
            run(['-m','training.revision_v22.joint_audit',job])


def run(args):
    subprocess.run([sys.executable,'-B','-u',*args],cwd=ROOT,check=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('profile',choices=('inspect','offline','tests','development','supported'))
    cmd=cli.parse_args().profile
    if cmd=='inspect':print(json.dumps(status(),indent=2))
    if cmd=='offline':run(['handoff/check_v22.py','--full'])
    if cmd=='tests':run(['-m','pytest','-q','--tb=short','--import-mode=importlib',str(HERE/'tests'),
                         'training/revision_v2/tests','training/revision_v21/tests',
                         'training/revision_v21_closure','training/revision_v21_repair'])
    if cmd=='development':resume()
    if cmd=='supported':supported()
