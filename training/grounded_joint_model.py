"""Augment native joint-space TD-MPC2 search with sensor-grounded action effects.

The native MPPI samples all arm and finger controls. A fitted joint response
model and Panda forward kinematics give each candidate a second, physical-space
value estimate. No demonstrated motion or inverse-kinematics command is used.
"""
from pathlib import Path
import json

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
import torch

from .grasp_native import NativePolicy
from .grasp_model import visual_state
from .online_pickup import ROOT, read, write, sha

OUT=ROOT/"outputs/grasp_grounded_round5"
BASE=ROOT/"outputs/grasp_online_round4/online/step_08640.pt"
VIS=ROOT/"outputs/grasp_round3/model/grasp_visual.npz"
# Joint origins and fixed hand transform from Isaac's franka_description/panda_arm_hand.urdf.
XYZ=np.array([[0,0,.333],[0,0,0],[0,-.316,0],[.0825,0,0],[-.0825,.384,0],[0,0,0],[.088,0,0]])
RX=Rotation.from_euler("x",np.array([0,-1,1,1,-1,1,1])*np.pi/2).as_matrix()
HAND=Rotation.from_euler("z",-np.pi/4).as_matrix()


def frames(q):
    r=np.eye(3);p=np.zeros(3); origins=[];axes=[]
    for u,o,fixed in zip(q[:7],XYZ,RX):
        p=p+r@o
        r=r@fixed
        origins.append(p)
        axes.append(r[:,2])
        c,s=np.cos(u),np.sin(u)
        r=r@np.array([[c,-s,0],[s,c,0],[0,0,1]])
    hand=p+r[:,2]*.107
    r=r@HAND
    tip=hand+r[:,2]*.103
    axes=np.array(axes)
    j=np.cross(axes,tip-np.array(origins)).T
    return hand,tip,r,j,axes


def wrist_features(rgb):
    # Coarse continuous colour evidence around both jaws, same preprocessing in fit/deployment.
    rgb=rgb.astype(np.float32)/255.
    orange=np.clip((rgb[...,0]-rgb[...,2]-.15)*3,0,1)*np.clip((rgb[...,0]-rgb[...,1]) * 6,0,1)
    return np.stack([orange[...,a:b,c:d].mean(axis=(-2,-1)) for a,b,c,d in
                     [(20,40,22,42),(15,30,24,40),(30,48,20,44),(8,55,12,52)]],axis=-1)


def capture_x(relative):
    x,y=(np.atleast_2d(relative)/.025).T
    return np.stack([np.ones_like(x),x*x,y*y,x*y],axis=1)


def fit_logistic(X,y,reg):
    def value(w):
        s=X@w
        p=1/(1+np.exp(-np.clip(s,-50,50)))
        return np.logaddexp(0,s).sum()-y@s+.5*reg*(w@w), X.T@(p-y)+reg*w
    return minimize(value,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":500}).x


def hold_x(g,wrist,last_closed):
    g=np.asarray(g)/.025
    w=np.atleast_2d(wrist)
    return np.column_stack([np.ones(len(w)),g,g*g,last_closed,w,w*w,g[:,None]*w])


def fit():
    OUT.mkdir(exist_ok=True,parents=True)
    data=ROOT/"outputs/grasp_round3/data"
    native=ROOT/"outputs/grasp_online_round4/experience"
    files=[data/e["path"] for e in read(data/"index.json")]+sorted(native.glob("*.npz"))
    X=[];Y=[];hold=[];labels=[];capture=[];picked=[];fk_err=[]
    for path in files:
        with np.load(path) as f:
            assert str(f["split"])=="train"
            q=f["q"];a=f["actions"];dq=np.diff(q[:,:7],axis=0)
            X.append(np.column_stack([.055*a[1:,:7],dq[:-1],np.ones(len(a)-1)]))
            Y.append(dq[1:])
            idx=np.arange(1,len(q),3)
            pixels=f["rgb"][idx,3:].transpose(0,2,3,1)
            hold.append(hold_x(q[idx,7:].mean(1),wrist_features(pixels),a[idx-1,7]<0))
            # Estimate capture from jaws loaded on a cube, including before liftoff.
            label=f["outcome_held"][idx] & (q[idx,7:].mean(1)>.011) & (a[idx-1,7]<0)
            labels.extend(label)
            for t in (0,len(q)//2,len(q)-1):
                hp,_,hr,*_=frames(q[t])
                fk_err.append(np.linalg.norm(hp-f["hand_pos_m"][t]))
                assert np.max(np.abs(hr-Rotation.from_quat(f["hand_quat_wxyz"][t,[1,2,3,0]]).as_matrix()))<.002
            if "mode" in f and str(f["mode"]) in ("nominal","lateral","miss"):
                capture.append(f["target_xy_m"]-f["cube_pos_m"][0,:2])
                picked.append(bool(f["picked"]))
    X=np.concatenate(X);Y=np.concatenate(Y)
    response=np.linalg.solve(X.T@X+.001*np.eye(X.shape[1]),X.T@Y)
    hold=np.concatenate(hold)
    retention=fit_logistic(hold,np.array(labels,dtype=float),.2)
    kernel=fit_logistic(capture_x(capture),np.array(picked,dtype=float),.5)
    assert max(fk_err)<.001
    np.savez(OUT/"physical_head.npz",response=response,retention=retention,capture=kernel)
    write(OUT/"fit.json",dict(sources=len(files),transition_count=len(Y),response_rmse_rad=np.sqrt(((X@response-Y)**2).mean()),
                              max_fk_hand_error_m=max(fk_err),closure_training_branches=len(picked),
                              feedback_training_frames=len(hold),retention_positive=int(sum(labels)),capture_coefficients=kernel.tolist(),
                              visual_weights=sha(VIS),parent=sha(BASE)))


class GroundedJointPolicy(NativePolicy):
    def __init__(self, cfg):
        super().__init__(BASE)
        self.settings=cfg
        self.visual=dict(np.load(VIS))
        w=np.load(OUT/"physical_head.npz")
        self.hold=w["retention"]
        self.response=torch.as_tensor(w["response"],dtype=torch.float32,device="cuda")
        self.kernel=torch.as_tensor(w["capture"],dtype=torch.float32,device="cuda")
        self.native=self.agent._estimate_value
        self.agent._estimate_value=self.score
        self.prev_q=None
        self.closed=False
        self.xy=None

    def tensor(self,x):
        return torch.as_tensor(np.ascontiguousarray(x),device="cuda",dtype=torch.float32)

    def act(self,rgb,q):
        q=np.asarray(q,np.float32)
        _,tip,r,J,axes=frames(q)
        if self.xy is None:
            self.xy=visual_state(cv2.resize(rgb["workspace"],(64,48),interpolation=cv2.INTER_AREA),self.visual)
        wrist=cv2.resize(rgb["wrist"],(64,48),interpolation=cv2.INTER_AREA)
        wrist=np.pad(wrist,((8,8),(0,0),(0,0)))
        hold_logit=float((hold_x([q[7:].mean()],wrist_features(wrist),[float(self.closed)])@self.hold).item())
        self.pheld=float(1/(1+np.exp(-np.clip(hold_logit,-45,45))))
        self.tip=self.tensor(tip);self.rot=self.tensor(r);self.J=self.tensor(J.T);self.axes=self.tensor(axes)
        self.v=self.tensor(np.zeros(7) if self.prev_q is None else q[:7]-self.prev_q[:7])
        self.object_xy=self.tensor(self.xy)
        action=super().act(rgb,q)
        self.closed=bool(action[7]<.02);self.prev_q=q.copy()
        return action

    def score(self,z,actions,task):
        native=self.native(z,actions,task)
        cfg=self.settings
        # Native critic acts as a bounded residual among physically supported proposals.
        native=(native-native.mean())/(native.std()+1e-5)
        native=native.clamp(-3,3)
        n=actions.shape[1]
        vel=self.v.expand(n,-1)
        dq=torch.zeros_like(vel)
        cost=torch.zeros(n,device=z.device)
        initial=self.tip
        for step,action in enumerate(actions):
            arm=action[:,:7]
            closed=(action[:,7]<0).float()
            vel=.055*arm@self.response[:7]+vel@self.response[7:14]+self.response[14]
            dq=dq+vel
            tip=initial+dq@self.J
            omega=dq@self.axes
            # First-order SO(3) propagation for the three-step local horizon.
            zaxis=self.rot[:,2].expand(n,-1)
            xaxis=self.rot[:,0].expand(n,-1)
            toolz=zaxis+torch.cross(omega,zaxis,dim=1)
            toolx=xaxis+torch.cross(omega,xaxis,dim=1)
            tilt=(toolz-toolz.new_tensor([0,0,-1])).square().sum(1)
            yaw=(toolx-toolx.new_tensor([1,0,0])).square().sum(1)
            xy=tip[:,:2]-self.object_xy
            # Open clearance while laterally displaced; continuous above the tabletop.
            clearance=(xy.norm(dim=1)-.009).clamp(0,.09)*.65
            dz=tip[:,2]-(.025+clearance)
            approach=xy.square().sum(1)+dz.square()+.004*tilt+.0015*yaw
            xx,yy=(xy/.025).T
            cap=torch.sigmoid(self.kernel[0]+self.kernel[1]*xx.square()+self.kernel[2]*yy.square()+self.kernel[3]*xx*yy)
            cap=cap*torch.exp(-((tip[:,2]-.025)/.012).square() - tilt/.035 - yaw/.16)
            # Expected capture value and opening clearance only determine candidate scores.
            approach=approach+.0007*closed*(1-2*cap)-.0018*closed*cap
            lift=xy.square().sum(1)*.35+(tip[:,2]-.18).square()+.002*tilt+.0005*yaw+.012*(1-closed)
            h=self.pheld
            # A confident grasp favors a stable lift. Keep XY grounded to the reset object location.
            cost=cost+(step+1)*((1-h)*approach+h*lift+cfg["effort"]*arm.square().mean(1))
        return (-cfg["cost_scale"]*cost[:,None]+cfg["native_weight"]*native)

if __name__=="__main__":
    fit()
