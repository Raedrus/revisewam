"""Retrospective paired fixture-crop substitution. Requires the archived A inputs.
Call after replay.py with the resulting directory, from the checkout root.
Uses forecasts, never terminal outcomes, to select the maximizing command.
Each cross-crop query is diagnostic only. No new physical trial is run.
"""
import csv, json, sys
from pathlib import Path
from collections import Counter
import torch, cv2, numpy as np
from training.breakaway_hold_repair_v3 import pickup_policy as a
from training.fixture_b_zeroshot.diagnose_archived import SEEDS, COMMANDS, DEVICE, read, verify
from training.world_model.dataset import _load_rgb

@torch.inference_mode()
def run(directory):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    manifest=a.checked_receipts()
    scenes={(r['reset'],r['pickup_condition'],r['setting']):r for r in manifest['scenes']}
    scores=list(csv.DictReader((directory/'branches.csv').open()))
    index={(r['scene'],int(r['seed']),r['model'],int(r['offset_mm'])):r for r in scores if r['fixture']=='A'}
    crops={}
    for key,scene in scenes.items():
        path=a.DEST/'starts'/scene['scene_id']
        verify(path,read(path/'receipt.json'))
        crops[key]=torch.tensor(_load_rgb(path/'prepickup-nest-crop.png')).unsqueeze(0)
    rows=[]
    for seed in SEEDS:
        _,models=a.load_models(seed,DEVICE)
        for model in ('original','rvq-v2','vq-v3-frozen-r','rvq-v3'):
            head=models[model][0].eval()
            for key,s in sorted(scenes.items()):
                block,pick,setting=key
                source=s['scene_id']
                # Keep all forecasts and transport weights for this source exactly fixed.
                branches=[index[source,seed,model,k] for k in COMMANDS]
                grip=torch.tensor([json.loads(b['forecast_grip']) for b in branches])
                tp=np.array([float(b['transport']) for b in branches])
                choices={}
                for kind,dest in [('own',key),('opposite',(block,pick,'OI' if setting=='IO' else 'IO')),
                                  ('sham',((block+1)%4,pick,setting))]:
                    seat=np.array([float(head(g[None],crops[dest]).sigmoid()) for g in grip])
                    if kind=='own':
                        np.testing.assert_allclose(seat,[float(b['seat']) for b in branches],atol=2e-6,rtol=0)
                    choices[kind]=COMMANDS[int(np.argmax(tp*seat))]
                    if kind=='own':
                        assert str(choices[kind])==next(b['offset_mm'] for b in branches if b['selected']=='1')
                other=scenes[block,pick,'OI' if setting=='IO' else 'IO']['scene_id']
                good=[k for k in COMMANDS if index[other,seed,model,k]['status']=='seated']
                rows.append(dict(seed=seed,model=model,reset=block,pickup=pick,setting=setting,source=source,
                    opposite_scene=other,**choices,changes=int(choices['own']!=choices['opposite']),
                    sham_changes=int(choices['own']!=choices['sham']),
                    agrees_with_seated_opposite=int(choices['opposite'] in good),
                    own_agrees_with_seated_opposite=int(choices['own'] in good)))
    with (directory/'nest_swap.csv').open('x',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for model in ('original','rvq-v2','vq-v3-frozen-r','rvq-v3'):
        for seed in SEEDS:
            r=[d for d in rows if d['seed']==seed and d['model']==model]
            print(model,seed,len(r),{k:sum(d[k] for d in r) for k in
                 ('changes','sham_changes','agrees_with_seated_opposite','own_agrees_with_seated_opposite')})
if __name__=='__main__':
    run(Path(sys.argv[1]))

