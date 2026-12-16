"""Freeze the one-family comparison. A programmatic check refuses a broad claim."""
from pathlib import Path
import os
import sys
import time
import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from training.revision_v21 import instrument,executor,roles
from training.revision_v21.contracts import OUT as OLD,REPORT as PREVIOUS
from . import joint,entry,entry_audit,entry_replay,qualification,reviewer
from .contracts import OUT,ROOT,HERE,DESIGN,REPORT,load,check,verify,digest,serial,hashes,publish
from .registry import Allocation,Registry,envelope

KEY=OUT/'supported-allocator.key'


def allocations(rows,actor):
    return tuple(Allocation(r['slot'],r['group'],r['role'],'actor','22-motor-screen',
                actor,digest(serial(r['jitter']))) for r in rows)


def probe():
    row=next(r for r in roles.schedule(roles.ROLES[1]) if r['arm']=='P1')
    folder=OLD/'slots'/row['slot']
    screen=load(PREVIOUS/'place-screen.json')
    record=instrument.read(row,screen['authority'])
    original=np.fromfile(folder/'motor.bin',executor.LOG)
    with joint.workers() as (actors,optical,judge):
        steps=0
        for p,pixel,applied in instrument.packets(folder,*record):
            if p.stage!=2:continue
            raw,signature=actors.predict(p,pixel,'P1')
            ref=original[p.tick]['raw']
            check(np.array_equal(raw,ref),'P1 cold invocation drift')
            steps+=1
        check(steps>0 and actors.transit.identity==load(entry.AUTH)['actors']['arrival'],'No trained motor')
        return dict(n=steps,identity=actors.identity,seal=digest(folder/'seal.json'),
                    place=actors.place.identity,transit=actors.transit.identity)


def register():
    plan=load(joint.PLAN)
    check(not joint.STORE.exists() and not joint.AUTH.exists() and not joint.SCHEDULE.exists()
          and not joint.AUDIT.exists() and not any(plan[k] for k in ('confirmation','training','promotion'))
          and digest(DESIGN)==plan['design'] and plan['workers']==1,'Registration denied')
    eligible=joint.eligible()
    entry.verified()
    judge=reviewer.verify_reviewer()
    for role in ('face_live','face_stage'):
        result=load(PREVIOUS/(role+'-sensor.json'))
        check(result['passed'] and result['forecasts']==digest(PREVIOUS/(role+'-predictions.json')),
              'Clean ordinary reviewer prerequisite')
    control=probe()
    files=[DESIGN,joint.PLAN,entry.AUTH,entry.SCHEDULE,entry_audit.PRED,entry_audit.REF,entry_audit.RESULT,
           entry_replay.RESULT,joint.WEIGHTS,joint.calibrate.RESULT,qualification.CONTROLS,qualification.ACQUISITION,
           entry_audit.MATCH,REPORT/'motor-training-audit.json',REPORT/'bank-replay.json',
           REPORT/'review-replay.json',reviewer.FREEZE,PREVIOUS/'face_stage-sensor.json',
           PREVIOUS/'face_live-sensor.json',PREVIOUS/'place-screen.json',OLD/'actors/bundle.json']
    for package,names in {
        'training/revision_v22':'joint joint_register joint_audit joint_external qualification events registry entry entry_audit entry_replay response carry_client motor reviewer instrument_worker instruments identified handoff tests/test_joint',
        'training/revision_v21':'executor events actors invocation route_actor record contrast_collect instrument face face_isolation inspector_rgb',
        'training/revision_v2':'evaluate actuator control_data contracts sensors policy features collect',
        'training/fixture_seat_evaluation':'terminal',
        'sim':'revisewam_v22/readback revisewam_v2/preparation revisewam_v2/scene scene rack_scene cameras'
    }.items():
        files.extend(ROOT/package/(name+'.py') for name in names.split())
    registry=hashes(files)
    rows=joint.allocate(plan)
    actor=control['identity']
    now=time.time_ns()
    private=Ed25519PrivateKey.generate()
    pk=private.public_key().public_bytes_raw()
    alloc=allocations(rows,actor)
    parent='0'*64
    plan_hash=digest(joint.PLAN)
    signature=private.sign(envelope('allocation',plan_hash,parent,now,alloc))
    book=Registry(pk,plan_hash,parent,now,alloc,signature)
    with os.fdopen(os.open(KEY,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as f:
        f.write(private.private_bytes_raw())
        f.flush()
        os.fsync(f.fileno())
    publish(joint.SCHEDULE,dict(rows=rows,created_ns=now,plan=plan_hash,public=pk.hex(),
                signature=signature.hex(),root=book.root))
    registry.update(hashes([joint.SCHEDULE]))
    verify(ROOT,registry)
    publish(joint.AUTH,dict(scope='flat2',checks=eligible,combined_screen=False,actor=actor,
          reviewer=judge,probe=control,sources=registry,confirmation=False,promotion=False,training=False,
          assigned=168,registered_ns=time.time_ns()))
    print('Locked',book.root,control,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['probe']:print(probe(),flush=True)
    elif sys.argv[1:]==['register']:register()
    else:raise SystemExit('Specify probe or register')
