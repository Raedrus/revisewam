"""Audit training lineage without opening audit scores or evaluation targets."""
from collections import Counter
from pathlib import Path

import numpy as np
from training.revision_v2.contracts import ROOT, OUT as OLD, HERE as BASE, PickupV2, check, digest, load, serial, verify
from training.revision_v2.registry import MANIFEST, scheduled
from training.revision_v2.replay import camera
from training.revision_v2.sensors import pickup_frame
from training.revision_v2.features import DINO_SHA
from .contracts import PANEL, FIT_PLAN, DESIGN

ACTOR = OLD / 'actors/bc05'
ARCHIVE = OLD / 'cohorts/archive/schedule.json'
INDEX = OLD / 'index/archive.json'


def lineage():
    cfg = load(FIT_PLAN)
    check(digest(DESIGN) == cfg['design'] and digest(ACTOR/'bundle.json') == cfg['actor']
          and cfg['panel'] == [[x.x, x.z] for x in PANEL], "Version changed")
    # BC05 only refit PLACE. Trace the actual GRASP file back through every BC04 demo.
    origin = OLD/'actors/bc04'
    for b in origin, ACTOR:
        verify(b, load(b/'bundle.json'))
        verify(BASE, load(b/'fit.json')['sources'])
    demos = load(origin/'fit.json')
    check(load(ACTOR/'fit.json')['parent'] == digest(origin/'bundle.json')
          and digest(origin/'grasp.pt') == digest(ACTOR/'grasp.pt')
          and demos['registry'] == digest(MANIFEST), "Unverified actor parent")
    rows = [r for r in scheduled() if r['role'] == 'demo_fit']
    check(len(rows) == len(demos['inputs']) == 140, "Wrong demonstration cohort")
    code = [digest(BASE/f) for f in ('precompute.py','features.py','control_data.py','sensors.py')]
    for row in rows:
        key = row['slot']
        meta = OLD/'imitation'/(key+'.json')
        folder = OLD/'slots'/key
        record = load(meta)
        check(digest(meta) == demos['inputs'][key] and digest(meta.with_suffix('.npz')) == record['npz']
              and record['lineage'] == digest(serial([digest(folder/'seal.json'), DINO_SHA]+code)),
              "Unbound training packet")
        files = load(folder/'seal.json')
        verify(folder, {k:files[k] for k in ('command.json','motion.npz','start-workspace.png','start-wrist.png')})
        command = load(folder/'command.json')
        with np.load(folder/'motion.npz', allow_pickle=False) as motion:
            j = motion['initial'][-1]
        xyz, axis = pickup_frame(camera(folder/'start-workspace.png'), camera(folder/'start-wrist.png'), j)
        check(command['source']=='teacher' and command['goal']==row['goal'] and
              np.allclose(xyz, command['local']['tab_xyz'], atol=1.e-8, rtol=0) and
              np.allclose(axis, command['local']['tab_axis'], atol=1.e-8, rtol=0), "Nonvisual demo goal")
    return dict(grasp=digest(origin/'grasp.pt'), demonstrations=len(rows),
                source=digest(origin/'fit.json'), inputs=digest(serial(demos['inputs'])), dino=DINO_SHA)


def fit_sources():
    cfg = load(FIT_PLAN)
    check(digest(ARCHIVE) == cfg['archive'] == ARCHIVE.with_suffix('.sha256').read_text()
          and digest(INDEX) == 'df5455dfaa475180a2e989e02bca2c0b3b1b70bf72628fb8ec976a29da55087b',
          "Changed training enrollment")
    idx = {r['slot']:r for r in load(INDEX)['entries']}
    roles = {}
    rows = []
    for r in load(ARCHIVE)['rows']:
        check(roles.setdefault(r['group'],r['role'])==r['role'], "Parent crosses roles")
        if r['role'] != 'A_fit' or r['draw'] not in range(8):
            continue
        key = r['slot']
        folder = OLD/'slots'/key
        check(all(idx[key][k]==r[k] for k in ('role','group')) and idx[key]['seal']==digest(folder/'seal.json'),
              "Wrong role or unsealed episode")
        files = load(folder/'seal.json')
        verify(folder, {k:files[k] for k in ('command.json','motion.npz','start-workspace.png',
                                           'start-wrist.png','outcome.json','started.json')})
        cmd = load(folder/'command.json')
        start = load(folder/'started.json')
        info = load(folder/'outcome.json')
        check(start['cohort']==cfg['archive'] and start['row']==digest(serial(r)) and
              cmd['goal']==r['goal'] and info['source']==cmd['source']=='actor'
              and not info['assistance'] and info['actor']==cfg['actor'], "Missing actor or action provenance")
        rows.append((folder, r['group'], PickupV2(*cmd['goal']), idx[key]['seal']))
    counts = Counter((g,a) for _,g,a,_ in rows)
    check(len(rows)==len(set(r[0] for r in rows))==cfg['n']==112 and len(counts)==56 and
          {a for _,a in counts}==set(PANEL) and set(counts.values())=={2} and
          len(set(g for g,_ in counts))==8, "Incomplete matched panels")
    return rows
