"""Verify the pre-action lock and blind review before applying the saved decisions."""
from collections import Counter
from functools import lru_cache
import hashlib
import itertools
import json

import numpy as np
import torch
from protocol import OUT, SEEDS, OFFSETS, read, sha, check_decisions, check_lock
from training.world_model import dataset
from training.world_model.eval_transfer import (METHODS, load_bundle, score_sealed_choices,
                                               run_three_point_diagnostic, run_causal_grip_swap)
from training.world_model.metrics import unknown_bounds
from torch.utils.data import DataLoader


@torch.inference_mode()
def matched_swaps(bundle,root,scenes,labels):
    """Change the forecast grip alone across the same reset, lip, side and command."""
    states={}
    base=bundle['base_model']
    groups={j['group']:(j['reset'],j['side'],j['lip'],j['condition']) for j in scenes}
    for b in DataLoader(dataset.EndToEndEvalDataset(root,include_outcomes=True),batch_size=24):
        z=base.encode_start(b['ws_pickup'],b['wr_start'],b['q_start'],b['tip_start'])
        roll=base.rollout(z,b['grasp_cmd'],b['carry_goal'])
        c=bundle['adapter'].rollout(b['ws_pickup'],b['wr_start'],b['q_start'],z,roll['z_lift'],b['grasp_cmd'],b['carry_goal'])['c_arr_hat']
        v=bundle['fixture_enc'](b['nest_crop'])
        tr=(roll['logit_lift'].sigmoid()*roll['logit_arr'].sigmoid()).flatten()
        for i,group in enumerate(b['scene_group']):
            states[(*groups[group],int(b['grasp_offset_mm'][i]))]=(c[i:i+1],v[i:i+1],roll['z_arr'][i:i+1],tr[i],b['trial_id'][i])
    out={}
    for partner in ('close','far'):
        shifts=[]; before=[]; after=[]
        for reset,side,lip in sorted({k[:3] for k in states if k[3]==partner}):
            for first,second in [('free',partner),(partner,'free')]:
                orig=[]; swapped=[]; tids=[]
                for a in OFFSETS:
                    c,v,z,t,tid=states[reset,side,lip,first,a]
                    other=states[reset,side,lip,second,a][0]
                    p=bundle['scorer'](c,v,z).sigmoid().item()
                    q=bundle['scorer'](other,v,z).sigmoid().item()
                    shifts.append(abs(p-q))
                    orig.append(p*t.item());swapped.append(q*t.item());tids.append(tid)
                before.append(labels[tids[int(np.argmax(orig))]])
                after.append(labels[tids[int(np.argmax(swapped))]])
        out[partner]=dict(mean_absolute_seat_probability_shift=float(np.mean(shifts)),
                          original=unknown_bounds(before),swapped=unknown_bounds(after))
    return out


def score(fx):
    root=OUT/fx
    scenes=read(root/'manifest.json')['scenes']
    refs=read(root/'reference-choices.json')
    inputs=read(root/'common-inputs.json')
    settings=read(root/'audit'/'fixture_settings.json')
    labels={}
    audit=[]
    for j in scenes:
        for cmd,tid in j['trials'].items():
            d=root/'trials'/tid
            for f in ('start-workspace.png','start-wrist.png','prepickup-nest-crop.png'):
                assert sha(d/f)==inputs[f"{j['group']}/{f}"]
            with np.load(d/'encoders.npz') as ep:
                assert hashlib.sha256(ep['q_start'].tobytes()+ep['tip_start'].tobytes()).hexdigest()==inputs[f"{j['group']}/encoders"]
            labels[tid]=read(d/'labels.json')['visual_seat']
            audit.append(read(root/'audit'/f'{tid}.json'))
    def score_choices(choices):
        return unknown_bounds([labels[j['trials'][str(choices[j['group']])]] for j in scenes])
    out=dict(attempts=len(labels), scenes=len(scenes), physical_labels=dict(Counter(labels.values())),
             lifted=sum(x['lifted'] for x in audit), arrived=sum(x['arrived'] for x in audit),
             no_winning_branch=sum(all(labels[tid]=='missed' for tid in j['trials'].values()) for j in scenes),
             resets={k:max((x[k] for x in audit if k in x),default=None) for k in
                     ('start_tab_rgb_delta_mm','max_start_joint_delta','workspace_start_mean_abs_rgb_delta','wrist_start_mean_abs_rgb_delta')})
    out['references']={k:score_choices({g:r[k] for g,r in refs.items()}) for k in ('rigid','gap_aware')}
    for a in OFFSETS:
        out['references'][f'constant_{a}']=score_choices({j['group']:a for j in scenes})
    out['seeds']={}
    for seed in SEEDS:
        d=root/f'seed_{seed}'
        bundle=load_bundle(OUT.parent/'wm-full-v1'/f'seed_{seed}'/'bundle.pt',torch.device('cpu'))
        sealed=read(d/'sealed_choices.json')
        assert seed==sealed['seed']
        report=score_sealed_choices(d/'sealed_choices.json',root,d/'transfer_report.json')
        diag=run_three_point_diagnostic(bundle,root,torch.device('cpu'))
        swaps=run_causal_grip_swap(bundle,root,torch.device('cpu'),fixture_settings=settings)
        choices={g:s['choices']['world_model_revision']['chosen_grasp_mm'] for g,s in sealed['scenes'].items()}
        pairs={}
        for factor in ('lip','side','condition'):
            counts=Counter()
            for x,y in itertools.combinations(scenes,2):
                if x[factor]==y[factor] or any(x[k]!=y[k] for k in ('lip','side','condition','reset') if k!=factor): continue
                if factor=='condition' and 'close' not in (x[factor],y[factor]):continue
                a,b=choices[x['group']],choices[y['group']]
                win_x={int(c) for c,t in x['trials'].items() if labels[t]=='seated'}
                win_y={int(c) for c,t in y['trials'].items() if labels[t]=='seated'}
                counts['pairs']+=1
                counts['choice_changes']+=int(a!=b)
                counts['both_chosen_seat']+=int(a in win_x and b in win_y)
                counts['disjoint_nonempty_winners']+=int(bool(win_x and win_y) and not bool(win_x&win_y))
            pairs[factor]=dict(counts)
        stop_swaps=matched_swaps(bundle,root,scenes,labels)
        full=dict(transfer=report,three_point_diagnostic=diag,causal_grip_swap=swaps,matched_scene_pairs=pairs,
                  reset_matched_stop_swaps=stop_swaps)
        (d/'full_eval_report.json').write_text(json.dumps(full,indent=2)+'\n')
        out['seeds'][seed]=dict(seated={m:report['methods'][m]['seated'] for m in METHODS},
                                 upper_bound=report['empirical_upper_bound'],three_point=diag,matched_scene_pairs=pairs,
                                 swap=swaps, reset_matched_stop_swaps=stop_swaps)
    (root/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    return out

if __name__=='__main__':
    torch.set_num_threads(1)
    dataset._load_rgb=lru_cache(maxsize=720)(dataset._load_rgb)
    check_lock()
    check_decisions()
    for fx in ('B','C'):
        out=score(fx)
        print(fx,out['physical_labels'],[(seed,row['seated']) for seed,row in out['seeds'].items()],flush=True)
