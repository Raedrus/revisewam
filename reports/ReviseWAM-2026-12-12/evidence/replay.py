"""Offline CPU audit for ReviseWAM 87b841c. Read only under training/ and outputs/.
Run at the checkout root with the restored reference handoff and PYTHONPATH=. .
Supply a new, empty destination for the CSVs. No simulator, optimizer or tuning.
The frozen-reader v3 control on B and C is retrospective and was not a sealed arm.
"""
import argparse, csv, json, sys
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
import torch
from training.fixture_b_zeroshot import score as b
from training.fixture_c_milestone2 import score as c
from training.fixture_b_zeroshot.diagnose_archived import (
    read, verify, verify_archives, load_models, start_batch, arrival_batch, COMMANDS, SEEDS, DEVICE, digest,
)
from training.fixture_b_zeroshot.scene_runner import seat_from_b_bounds
from training.fixture_b_zeroshot.decide import rgb_rules
from training.fixture_seat_evaluation.terminal import score_terminal, SeatGeometry
from training.rack_skills import tip_pose, finger_gap_m
from training.breakaway_hold_repair_v3 import pickup_policy as a

def checked_data():
    verify_archives()
    audit = read(Path('outputs/fixture-a-terminal-gt-audit/summary.json'))['branches']
    for t in audit:
        v = score_terminal(t['root_link_state_w'], SeatGeometry(**t['seat_geometry']),
                           tip_z_m=t['tip_z_m'], finger_gap_m=t['finger_gap_m'])
        assert all(v[k] == t[k] for k in v)
    assert len(audit)==18
    print('A separate terminal audit', Counter(t['status'] for t in audit))
    am, ad = a.checked_receipts(), read(a.DEST/'decisions.json')
    verify(a.DEST/'scoring', read(a.DEST/'scoring/blind-review-input.json'))
    A=[]
    for scene in am['scenes']:
        ident=scene['scene_id']
        s=a.DEST/'starts'/ident
        verify(s,read(s/'receipt.json'))
        statuses=[read(a.DEST/'trials'/scene['branches'][str(k)]/'labels.json')['visual_seat'] for k in COMMANDS]
        assert set(statuses)<={'missed','seated'}
        A.append(scene|dict(status=statuses,carry_goal_pose=a.GOAL, seeds=ad[ident]['seeds']))
    B=b.observed_rows(b.verify_precommit())
    for row in B:
        for key in row['branches'].values():
            gt=read(b.OUT/'audit/trials'/key/'ground-truth.json')
            seat=seat_from_b_bounds(gt['usd_prim_bounds'])
            q=np.asarray(gt['terminal_joints'],dtype=np.float32)
            v=score_terminal(gt['verdict']['root_link_state_w'],seat,tip_z_m=float(tip_pose(q)[0][2]),finger_gap_m=finger_gap_m(q))
            assert v==gt['verdict']
    cm=c.verify_precommit()
    seal,dec=c.verify_decisions(cm)
    C=c.physical_rows(cm,dec,seal)
    assert [len(t) for t in [A,B,C]]==[24,32,18]
    return [('A',a.DEST,A),('B',b.OUT,B),('C',c.OUT,C)]

def output(target,records):
    with target.open('x',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

@torch.inference_mode()
def main(dest):
    if not __debug__:
        raise RuntimeError("Run without the -O option to keep the verification checks enabled.")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    data=checked_data()
    dest.mkdir(parents=True,exist_ok=True)
    models={}
    for seed in SEEDS:
        bundle, arms=load_models(seed)
        _,arms_a=a.load_models(seed,DEVICE)
        arms[a.CONTROL]=arms_a[a.CONTROL]
        for name,(head,reader,adapter) in arms.items():
            head.eval()
            reader.eval()
            adapter.eval()
        models[seed]=(bundle['base_model'],arms)
    scores=[]; selected=[]; matched=0; deltas=Counter()
    for fx,folder,rows in data:
        print('Checking',fx,flush=True)
        for r in sorted(rows,key=lambda r:(r['reset'],r['scene_id'])):
            scene=r['scene_id']
            directory=folder/'starts'/scene
            x=start_batch(directory,r['carry_goal_pose'])
            if fx!='A':
                assert rgb_rules(directory)==r['references']
            wrist,fingers=arrival_batch([folder/'trials'/r['branches'][str(k)] for k in COMMANDS])
            w,t,q,tip,cmd,goal,nest=(x[k] for k in ('ws_pickup','wr_start','q_start','tip_start','grasp_cmd','carry_goal','nest_crop'))
            good={k for k,s in zip(COMMANDS,r['status']) if s=='seated'}
            for seed,(base,arms) in models.items():
                # Use the original per-command shape on A, three-row batches on B and C.
                parts=[slice(i,i+1) for i in range(3)] if fx=='A' else [slice(None)]
                zs=[base.encode_start(w[h],t[h],q[h],tip[h]) for h in parts]
                rolls=[base.rollout(z,cmd[h],goal[h]) for h,z in zip(parts,zs)]
                tr=torch.cat([rr['logit_lift'].sigmoid().flatten()*rr['logit_arr'].sigmoid().flatten() for rr in rolls])
                saved=r['seeds'][str(seed)]
                meta=dict(fixture=fx,scene=scene,reset=r['reset'],side=r.get('side','right'),
                          setting=r.get('setting',r.get('lip')),pickup=r['pickup_condition'],seed=seed)
                for name,(head,reader,adapter) in arms.items():
                    pred=torch.cat([adapter.rollout(w[h],t[h],q[h],z,rr['z_lift'],cmd[h],goal[h])['c_arr_hat']
                                    for h,z,rr in zip(parts,zs,rolls)])
                    obs=torch.cat([reader(wrist[h],fingers[h]) for h in parts])
                    p=torch.cat([head(pred[h],nest[h]).sigmoid() for h in parts])
                    po=torch.cat([head(obs[h],nest[h]).sigmoid() for h in parts])
                    weighted=tr*p
                    act=COMMANDS[int(weighted.argmax())]
                    observed=COMMANDS[int((tr*po).argmax())]
                    sealed=fx=='A' or name!=a.CONTROL
                    if fx=='A':
                        assert act==int(saved['choices']['weighted'][name])
                        for i,k in enumerate(COMMANDS):
                            old=saved['branches'][str(k)]
                            # A used an auto-selected device and a Python product. Record every discrepancy.
                            deltas[name]=max(deltas[name],abs(float(weighted[i])-old['weighted'][name]))
                    elif sealed:
                        item=saved['forecast'][name]
                        assert act==item['choices']['weighted']
                        np.testing.assert_allclose(weighted.numpy(),item['weighted'],rtol=0,atol=1e-6)
                        np.testing.assert_allclose(p.numpy(),item['seat'],rtol=0,atol=1e-6)
                    matched+=int(name=='rvq-v3')
                    chosen=COMMANDS.index(act)
                    selected.append(meta|dict(model=name,precommitted_choice=int(sealed),choice_mm=act,
                       seated=int(act in good),observed_choice_mm=observed,observed_seated=int(observed in good),
                       oracle=int(bool(good)),selected_seat=float(p[chosen]),selected_weighted=float(weighted[chosen]),
                       gap_rule_mm=r.get('references',{}).get('gap_aware',''),fixed12_seated=int(12 in good),
                       seated_offsets='|'.join(str(h) for h in sorted(good))))
                    for i,k in enumerate(COMMANDS):
                        scores.append(meta|dict(model=name,precommitted_choice=int(sealed),offset_mm=k,
                           sealed_weighted=(saved['branches'][str(k)]['weighted'][name] if fx=='A' else saved['forecast'][name]['weighted'][i] if sealed else ''),
                           trial_id=r['branches'][str(k)],status=r['status'][i],selected=int(k==act),
                           transport=float(tr[i]),seat=float(p[i]),weighted=float(weighted[i]),observed_seat=float(po[i]),
                           forecast_grip=json.dumps(pred[i].tolist()),observed_grip=json.dumps(obs[i].tolist())))
        for name in arms:
            for seed in SEEDS:
                u=[s for s in selected if s['fixture']==fx and s['model']==name and s['seed']==seed]
                y=[s for s in scores if s['fixture']==fx and s['model']==name and s['seed']==seed]
                err=np.mean([(s['weighted']-int(s['status']=='seated'))**2 for s in y])
                print(fx,name,seed,'forecast',sum(s['seated'] for s in u),'observed',sum(s['observed_seated'] for s in u),'Brier',round(err,5))
    assert matched==222
    print('A max absolute weighted-score deviations by arm',dict(deltas))
    output(dest/'choices.csv',selected)
    output(dest/'branches.csv',scores)
    print('Matched all',matched,'primary choices. B/C frozen-reader results are retrospective.')
    print('torch',torch.__version__,'numpy',np.__version__,'cv2',cv2.__version__)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('new_directory',type=Path)
    main(parser.parse_args().new_directory)

