"""Read-only validation probes of sensor sensitivity and action-conditioned latent forecasts."""
import hashlib
import json

import numpy as np
import torch

from .round2 import CACHE, DATA, RUN, Replay, make, pack

def common_encode(model, inp, seed=2026):
    torch.manual_seed(seed)
    return model.encode(inp,None)

def latent_mse(a,b):
    return (a-b).square().mean(-1)

def batch_obs(val, idx, ep_start):
    hist=torch.maximum(ep_start[:,None],idx[:,None]+val.past)
    return pack(val.frames[hist].flatten(1,2),val.q[idx])

def sample_probes(model,val,rows,offsets):
    # Fixed windows and common encoder draws for input-swap comparisons.
    generator=np.random.default_rng(31)
    sampled={}
    for name in ('uniform','grasp_onset','release_onset'):
        panels=[]
        if name=='uniform':
            for _ in range(12):
                draw=generator.integers(val.ends[-1],size=64)
                eps=val.ends.searchsorted(draw,side='right')
                local=draw-np.r_[0,val.ends[:-1]][eps]
                panels.append((eps.tolist(),local.tolist()))
        else:
            tag={'grasp_onset':'Grasp','release_onset':'Release'}[name]
            marks=[(i,p['first_frame']-1) for i,row in enumerate(rows) for p in row['phases'] if p['name']==tag]
            panels.append(tuple(zip(*marks)))
        records=[]
        for pi,(eps,local) in enumerate(panels):
            starts=torch.tensor([offsets[e] for e in eps],device='cuda')
            idx=starts+torch.tensor(local,device='cuda')
            obs,actions,*_=val.batch(starts,idx)
            seed=1024+pi
            z=common_encode(model,obs[0],seed)
            # Target augmentation independent, as in the training evaluation.
            goal=common_encode(model,obs[3],seed+100)
            image_swap=obs[0].clone()
            image_swap[:,:-9]=image_swap[:,:-9].roll(1,0)
            q_swap=obs[0].clone()
            q_swap[:,-9:]=q_swap[:,-9:].roll(1,0)
            outputs={
                'image_swap_latent_mse':latent_mse(common_encode(model,image_swap,seed),z),
                'q_swap_latent_mse':latent_mse(common_encode(model,q_swap,seed),z),
                'persistence_mse':latent_mse(z,goal)
            }
            for kind in ('real','arm_shuffle','grip_shuffle','grip_flip','full_shuffle','arm_zero'):
                zz=z
                for a in actions:
                    other=a.roll(1,0)
                    u=a.clone()
                    if kind=='arm_shuffle':u[:,:7]=other[:,:7]
                    if kind=='grip_shuffle':u[:,7]=other[:,7]
                    if kind=='grip_flip':u[:,7]=-a[:,7]
                    if kind=='arm_zero':u[:,:7]=0
                    if kind=='full_shuffle':u=other
                    zz=model.next(zz,u,None)
                outputs[kind+'_mse']=latent_mse(zz,goal)
            outputs['true_better_than_grip_flip']=(outputs['real_mse']<outputs['grip_flip_mse']).float()
            records.append({k:v.cpu().numpy() for k,v in outputs.items()})
        sampled[name]={'windows':sum(len(r['real_mse']) for r in records),
                       **{k:float(np.concatenate([r[k] for r in records]).mean()) for k in records[0]}}
    return sampled

def reset_sensitivity(model,val,rows,offsets):
    seen=set(); found=[]
    for i,row in enumerate(rows):
        layout=row['trial']['layout_id']
        if layout not in seen:
            found.append(i);seen.add(layout)
    indices=torch.tensor([offsets[i] for i in found],device='cuda')
    inp=batch_obs(val,indices,indices)
    # Hold q fixed. Each layout receives exactly the same cohort of stochastic image shifts.
    input_q_range=(inp[:,-9:].max(0).values-inp[:,-9:].min(0).values).abs().max().item()
    inp[:,-9:]=inp[0:1,-9:].clone()
    zs=[common_encode(model,row[None].expand(196,-1),123) for row in inp]
    z=torch.stack(zs)
    across=torch.stack([latent_mse(z[i],z[j]).mean() for i in range(len(z)) for j in range(i)])
    within=torch.stack([latent_mse(x,x.roll(1,0)).mean() for x in z])
    pixels=val.frames[indices].cpu().numpy().astype(int)
    r,g,b=pixels[:,0],pixels[:,1],pixels[:,2]
    cube_like=((r>g+25)&(g>b+18)).sum((1,2))
    # Exchange the pixels covering the orange cube between otherwise unchanged reset
    # images. Using the two masks' union removes the old cube and inserts the new one.
    views=val.frames[indices].reshape(-1,2,3,64,64).float()
    r,g,b=views.unbind(2)
    orange=(r>g+25)&(g>b+18)
    near=torch.nn.functional.max_pool2d(orange.float(),5,stride=1,padding=2).bool()
    cube_only=[]; context_only=[]; full=[]
    for i in range(len(z)):
        for j in range(len(z)):
            if i==j:continue
            mask=(near[i]|near[j])[:,None]
            ref=common_encode(model,inp[i:i+1].expand(32,-1),123)
            for bucket,view in ((cube_only,torch.where(mask,views[j],views[i])),
                                (context_only,torch.where(mask,views[i],views[j])), (full,views[j])):
                mixed=inp[i:i+1].clone()
                mixed[:,:-9]=view.flatten().repeat(3)
                latent=common_encode(model,mixed.expand(32,-1),123)
                bucket.append(float(latent_mse(ref,latent).mean()))
    patch_sensitivity=dict(ordered_pairs=len(full),augmentation_draws_per_pair=32,
                           cube_neighborhood_swap=float(np.mean(cube_only)),
                           complement_swap=float(np.mean(context_only)),
                           full_image_swap=float(np.mean(full)))
    return dict(layouts=len(z),draws_per_layout=196,normalized_reset_q_max_spread=input_q_range,
                shared_shift_different_reset_images_mean_latent_mse=across.mean().item(),
                different_shift_same_reset_image_mean_latent_mse=within.mean().item(),workspace_cube_color_pixels=cube_like.tolist(), wrist_cube_color_pixels=orange[:,1].sum((1,2)).tolist(),
                cube_patch_sensitivity=patch_sensitivity)

def branches(model,val,rows,offsets):
    pairs={}
    for i,row in enumerate(rows):
        trial=row['trial']
        if trial['layout_id']=='probe_03':
            pairs.setdefault(trial['grasp_offset_y_m'],[]).append(i)
    out=[]
    for grip,eps in pairs.items():
        high,low=sorted(eps,key=lambda i:rows[i]['trial']['carry_height_m'],reverse=True)
        s=torch.tensor([offsets[high],offsets[low]],device='cuda')
        n=min(rows[i]['frames'] for i in (high,low))
        indices=s[:,None]+torch.arange(n,device='cuda')
        aa=val.commands[indices]
        first=(aa[0]!=aa[1]).any(-1).nonzero()[0].item()
        anchor=s+first-1
        initial=batch_obs(val,anchor,s)
        # Pixel frames from separate renders can differ even at the same robot pose.
        initial_image_mae=(initial[0,:-9]-initial[1,:-9]).abs().mean().item()
        iqerr=(val.q[anchor][0]-val.q[anchor][1]).abs().max().item()
        result={}
        for h in (3,10,30,60):
            effects=[]
            for seed in range(8):
                z=common_encode(model,initial[0:1],seed+101).repeat(2,1)
                for t in range(1,h+1):
                    z=model.next(z,val.commands[anchor+t],None)
                final=batch_obs(val,anchor+h,s)
                goal=torch.cat([common_encode(model,ii[None],seed+301) for ii in final])
                correct=latent_mse(z,goal).mean()
                swapped=latent_mse(z,goal.flip([0])).mean()
                actual=goal[0]-goal[1]
                pred=z[0]-z[1]
                effects.append([correct.item(),swapped.item(),float(swapped>correct),
                               torch.nn.functional.cosine_similarity(actual,pred,dim=0).item(),float(actual.square().mean()),float(pred.square().mean())])
            result[h]=dict(zip(('paired_mse','wrong_branch_mse','correct_assignment_fraction_over_shifts','delta_cosine','actual_branch_separation_mse','forecast_branch_separation_mse'),np.mean(effects,axis=0).tolist()))
        out.append(dict(high=rows[high]['trial']['episode_id'],low=rows[low]['trial']['episode_id'],
                        start_frame=first-1,start_q_max_abs_diff=iqerr,rendered_start_pixel_mean_abs_diff_0_to_255=initial_image_mae,
                        high_success=rows[high]['result']['success'],low_success=rows[low]['result']['success'],horizons=result))
    return out

@torch.inference_mode()
def main():
    run=json.loads((RUN/'selected.json').read_text())
    weights=RUN/run['checkpoint']
    assert hashlib.sha256(weights.read_bytes()).hexdigest()==run['sha256']
    val=Replay('validation',64,31)
    agent=make(val.meta,256);agent.load(str(weights));model=agent.model.eval()
    episodes=[e for e in val.meta['episodes'] if e['split']=='validation']
    rows=[json.loads((DATA/'episodes'/e['episode_id']/'episode.json').read_text()) for e in episodes]
    offsets=val.frame_start.cpu().tolist()
    report=dict(sha256=run['sha256'],validation_episodes=len(rows),sensor_and_dynamics=sample_probes(model,val,rows,offsets),
                reset=reset_sensitivity(model,val,rows,offsets),matched_carry_branches=branches(model,val,rows,offsets))
    output=RUN/'native_diagnosis'/'dynamics.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))

if __name__=='__main__':
    main()
