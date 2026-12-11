"""Score common start observations, then lock every learned and reference choice."""
import hashlib
import cv2
import numpy as np
import torch
from protocol import OUT, OFFSETS, SEEDS, read, save, sha, check_lock
from training.world_model.eval_transfer import load_bundle, seal_prepickup_choices
from training.rack_skills import workspace_camera

def footprint(path,hue,z):
    im=cv2.imread(str(path))
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,hue[0],hue[1])
    camera=workspace_camera(im.shape[1],im.shape[0])
    ys,xs=np.nonzero(mask)
    rays=(np.column_stack((xs,ys,np.ones(len(xs))))@np.linalg.inv(camera.K).T)@camera.R.T
    xy=(camera.eye+rays*((z-camera.eye[2])/rays[:,2])[:,None])[:,:2]
    return xy[(xy[:,0]>.34)&(xy[:,0]<.57)&(xy[:,1]>-.16)&(xy[:,1]<-.05),0]

def rgb_rules(t):
    hsv=cv2.cvtColor(cv2.imread(str(t/'prepickup-nest-crop.png')),cv2.COLOR_BGR2HSV)
    _,xs=np.nonzero(cv2.inRange(hsv,(15,120,110),(45,255,255)))
    target=-12 if len(xs) and np.median(xs)>192 else 12
    tab=footprint(t/'start-workspace.png',((12,60,85),(20,255,255)),.012)
    stop=footprint(t/'start-workspace.png',((40,80,40),(90,255,255)),.012)
    gap=float(1000*(np.quantile(tab,.01)-np.quantile(stop,.99))) if len(stop)>30 and len(tab)>30 else None
    slip=0 if gap is None else min(24,max(0,27-gap))
    return dict(rigid=target,gap_aware=min(OFFSETS,key=lambda a:abs(a-slip-target)),gap_rgb_mm=gap)

def main():
    torch.set_num_threads(1)
    check_lock()
    seals={}
    for fx in ('B','C'):
        root=OUT/fx
        jobs=read(root/'manifest.json')['scenes']
        refs={}
        inputs={}
        for j in jobs:
            dirs=[root/'trials'/j['trials'][str(a)] for a in OFFSETS]
            assert all(not (d/'arrival-wrist.png').exists() for d in dirs)
            for name in ('start-workspace.png','start-wrist.png','prepickup-nest-crop.png'):
                vals=[sha(d/name) for d in dirs]; assert len(set(vals))==1
                inputs[f"{j['group']}/{name}"]=vals[0]
            q=[]
            for d in dirs:
                with np.load(d/'encoders.npz') as enc:
                    assert set(enc.files)=={'q_start','tip_start'}
                    q.append(hashlib.sha256(enc['q_start'].tobytes()+enc['tip_start'].tobytes()).hexdigest())
            assert len(set(q))==1
            inputs[f"{j['group']}/encoders"]=q[0]
            refs[j['group']]=rgb_rules(dirs[0])
        save(root/'common-inputs.json',inputs)
        save(root/'reference-choices.json',refs)
        files=[root/'common-inputs.json',root/'reference-choices.json']
        for seed in SEEDS:
            ckpt=OUT.parent/'wm-full-v1'/f'seed_{seed}'/'bundle.pt'
            device=torch.device('cpu')
            bundle=load_bundle(ckpt,device)
            path=seal_prepickup_choices(bundle,root,root/f'seed_{seed}',device)
            choices=read(path)['scenes']
            assert set(choices)=={j['group'] for j in jobs}
            for j in jobs:
                assert {t['trial_id'] for t in choices[j['group']]['candidates']}==set(j['trials'].values())
            files.extend([path,path.with_suffix('.sha256')])
        seals.update({str(p.relative_to(OUT)):sha(p) for p in files})
    save(OUT/'decisions.sha256.json',seals)

if __name__=='__main__': main()
