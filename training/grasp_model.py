"""Sensor-grounded task-space grasp WAM. All candidate actions come from a fixed workspace grid."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from scipy.linalg import solve
from scipy.spatial.transform import Rotation

from .rerender_pilot import DATA, ROOT

SOURCE_CACHE = ROOT/"outputs/task1_tdmpc2_rig2_cache"
ROUND = ROOT/"outputs/grasp_round3"
MODEL = ROUND/"model"
GRID_X = np.linspace(.39, .47, 33)
GRID_Y = np.linspace(-.20, -.12, 33)


def visual_examples():
    """Training-only diagnostic labels projected onto actual RGB, without accessing other folds."""
    entries = json.loads((DATA/"index.json").read_text())
    unique = {}
    for e in entries:
        if e["split"] == "train":
            unique.setdefault(e["layout_id"], e["episode_id"])
    images, masks, positions = [], [], []
    for layout, episode in unique.items():
        src = DATA/"episodes"/episode
        meta = json.loads((src/"episode.json").read_text())
        with (src/"trajectory.jsonl").open() as f:
            row = json.loads(next(f))
        frame = np.load(SOURCE_CACHE/episode/"rgb.npy", mmap_mode="r")[0,:3,8:56].transpose(1,2,0).copy()
        cam_rot = Rotation.from_quat(np.roll(meta["workspace_quat_ros_wxyz"], -1))
        cube_rot = Rotation.from_quat(np.roll(row["cube_quat_wxyz"], -1))
        corners = cube_rot.apply(np.array(list(product((-.025,.025), repeat=3)))) + np.array(row["cube_pos_m"])
        projected = cam_rot.inv().apply(corners-np.array(meta["workspace_pos_m"])) @ np.array(meta["K"]["workspace"]).T
        pixels = projected[:,:2]/projected[:,2:3]
        hull = np.zeros((480,640),np.uint8)
        cv2.fillConvexPoly(hull,cv2.convexHull(np.rint(pixels).astype("int32")),1)
        masks.append(cv2.resize(hull.astype("float32"),(64,48),interpolation=cv2.INTER_AREA))
        images.append(frame)
        positions.append(np.asarray(row["cube_pos_m"][:2]))
    return np.stack(images), np.stack(masks), np.stack(positions), list(unique)


def probabilities(rgb, visual):
    """Pixel-wise quadratic discriminant trained from workspace RGB and offline silhouette labels."""
    colors = rgb.reshape(-1,3)/255.
    design = color_basis(colors)
    logits = np.clip(design @ visual["segment_weights"], -30., 30.)
    return (1./(1.+np.exp(-logits))).reshape(rgb.shape[:2])


def color_basis(X):
    r,g,b = X.T
    return np.stack([np.ones(len(X)),r,g,b,r*r,g*g,b*b,r*g,r*b,g*b],axis=1)


def image_coords(rgb, visual):
    scores = probabilities(rgb, visual)
    n,components,stats,_ = cv2.connectedComponentsWithStats((scores>.5).astype('uint8'))
    if n<2:
        raise MissingCubeObservation("No workspace component detected")
    ix = 1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
    selected = components == ix
    y,x = np.nonzero(selected)
    return np.array([np.average(x,weights=scores[selected]), np.average(y,weights=scores[selected])])


def poly_xy(x):
    x = np.atleast_2d(x)
    u,v=x.T
    return np.stack([np.ones(len(x)),u,v,u*v,u*u,v*v],axis=1)


def fit_visual(images,masks,positions):
    from scipy.optimize import minimize
    rng = np.random.default_rng(104)
    features, labels = [], []
    for rgb,mask in zip(images,masks):
        pos = np.flatnonzero(mask.ravel()>.82)
        neg = np.flatnonzero(mask.ravel()<.05)
        draw = np.r_[pos,rng.choice(neg,256,replace=False)]
        features.append(color_basis(rgb.reshape(-1,3)[draw]/255.))
        labels.append(np.r_[np.ones(len(pos)),np.zeros(256)])
    X,y = np.concatenate(features), np.concatenate(labels)
    def loss(w):
        v=X@w
        p=1./(1.+np.exp(-np.clip(v,-40.,40.)))
        return np.logaddexp(0.,v).sum()-y@v+.5*.005*(w@w), X.T@(p-y)+.005*w
    result=minimize(loss,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":400})
    out={"segment_weights":result.x}
    points=np.stack([image_coords(x,out) for x in images])
    out["pixel_mean"]=points.mean(0)
    out["pixel_scale"]=points.std(0).clip(.1)
    design=poly_xy((points-out["pixel_mean"])/out["pixel_scale"])
    out["xy_map"]=solve(design.T@design+1e-6*np.eye(design.shape[1]),design.T@positions,assume_a="pos")
    return out


def visual_state(frame, visual):
    pix=image_coords(frame,visual)
    return (poly_xy((pix-visual["pixel_mean"])/visual["pixel_scale"])@visual["xy_map"])[0]


def train_visual():
    MODEL.mkdir(parents=True,exist_ok=True)
    frames, masks, positions, layout_ids=visual_examples()
    ordered=sorted(range(len(layout_ids)), key=lambda i:hashlib.sha256(layout_ids[i].encode()).hexdigest())
    verify=np.array(ordered[::5])
    train=np.setdiff1d(np.arange(len(layout_ids)),verify)
    fit=fit_visual(frames[train],masks[train],positions[train])
    errors=np.array([np.linalg.norm(visual_state(frames[i],fit)-positions[i]) for i in verify])
    allfit=fit_visual(frames,masks,positions)
    np.savez(MODEL/"grasp_visual.npz",**allfit)
    report=dict(n_train_layouts=len(frames),internal_cv_layouts=len(verify),internal_cv_mean_xy_mm=float(1000*errors.mean()),
                internal_cv_max_xy_mm=float(1000*errors.max()),refitted_train_layouts=layout_ids,
                supervision="train-only cube centers, camera calibration and projected cube silhouette at reset",
                runtime="64 by 48 fixed workspace RGB only; fixed grid of task-space candidate actions")
    (MODEL/"visual_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


def branch_features(relative_target,delay,lift):
    """A smooth, unconstrained mapping from visual state and action to lift outcome via radial bases."""
    delta=np.atleast_2d(relative_target)
    delay=np.broadcast_to(np.atleast_1d(delay), (len(delta),))
    lift=np.broadcast_to(np.atleast_1d(lift), (len(delta),))
    centers=np.stack(np.meshgrid(np.arange(-.09,.095,.015),np.arange(-.09,.095,.015),indexing="ij"),axis=-1).reshape(-1,2)
    spatial=np.exp(-.5*np.sum(((delta[:,None]-centers[None])/.017)**2, axis=-1))
    opening=delay<0
    timing=np.exp(-.5*((np.maximum(delay,0)[:,None]-np.array([0,18,42,75,110]))/14.)**2)
    timing[opening]=0.
    grip=np.column_stack([opening,timing])
    # Tensor product of basis functions, ridge solved in the low-rank sample dual.
    base=(grip[:,:,None]*spatial[:,None]).reshape(len(delta),-1)
    return np.concatenate([base*lift[:,None],base*(1.-lift[:,None])],axis=-1)


def fit_outcomes(X,Y):
    return X.T@solve(X@X.T+.05*np.eye(len(X)),Y,assume_a="pos")


def train_model():
    visual=dict(np.load(MODEL/"grasp_visual.npz"))
    index=json.loads((ROUND/"data/index.json").read_text())
    source={e["episode_id"]:e for e in json.loads((DATA/"index.json").read_text()) if e["split"]=="train"}
    deltas, delays, lifts, outcomes, layouts = [],[],[],[],[]
    modes = []
    for row in index:
        eid = row["episode_id"]
        assert eid in source and row["split"] == "train", eid
        branch = ROUND/"data"/row["path"]
        with np.load(branch) as f:
            rgb=f["rgb"][0,:3,8:56].transpose(1,2,0)
            loc=visual_state(rgb,visual)
            deltas.append(f["target_xy_m"]-loc)
            delays.append(int(f["close_delay_ticks"]))
            lifts.append(float(f["lift_target_z_m"]>.2))
            z=f["outcome_height"]
            outcomes.append([float(z[-1]-z[0]),float(f["picked"])])
            layouts.append(source[eid]["layout_id"])
            modes.append(row["mode"])
    assert len(set(layouts))>=24 and len(outcomes)>=4*len(set(layouts))
    X=branch_features(np.array(deltas),np.array(delays),np.array(lifts))
    Y=np.array(outcomes)
    assert Y[:,1].min()==0 and Y[:,1].max()==1
    verify_ids=sorted(set(layouts),key=lambda x:hashlib.sha256(x.encode()).hexdigest())[::5]
    verify=np.isin(layouts,verify_ids)
    check=X[verify]@fit_outcomes(X[~verify],Y[~verify])
    w=fit_outcomes(X,Y)
    np.savez_compressed(MODEL/"grasp_wam.npz",**visual,outcome_weights=w,has_no_lift=float(np.min(lifts)==0))
    report=dict(training_branches=len(Y),layouts=len(set(layouts)),positives=int(Y[:,1].sum()),
                internal_dev_layouts=verify_ids,internal_height_rmse_m=float(((check[:,0]-Y[verify,0])**2).mean()**.5),
                internal_pick_accuracy=float(((check[:,1]>=.5)==Y[verify,1]).mean()),training_partition=sorted(set(layouts)),
                internal_split_scope="outcome weights only; visual calibration refitted on legacy training layouts",
                internal_mean_height_by_intervention={m:dict(predicted=float(check[np.array(modes)[verify]==m,0].mean()),
                                                            measured=float(Y[verify,0][np.array(modes)[verify]==m].mean()))
                                                       for m in sorted(set(modes))},
                checkpoint_sha256=hashlib.sha256((MODEL/"grasp_wam.npz").read_bytes()).hexdigest(),
                model="action-conditioned terminal cube-height change and retained pickup from visual XY, commanded target XY, grip timing and lift command")
    (MODEL/"grasp_wam_fit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


class MissingCubeObservation(ValueError):
    """Recorded sensor image contains no object identified by the learned segmenter."""


class GraspPlanner:
    def __init__(self, checkpoint, seed, mode="learned"):
        self.weights=dict(np.load(checkpoint))
        self.mode=mode
        assert mode in {"learned","inverted","constant"}
        self.rng=np.random.default_rng(seed)

    def plan(self,sensors):
        frame=cv2.resize(sensors["workspace"],(64,48),interpolation=cv2.INTER_AREA)
        xy=visual_state(frame,self.weights)
        lift_choices=[0.,1.] if self.weights["has_no_lift"] else [1.]
        candidates=np.array(list(product(GRID_X,GRID_Y,[-1,0],lift_choices)))
        delta=candidates[:,:2]-xy
        outputs=np.concatenate([branch_features(delta[a:a+128], candidates[a:a+128,2],candidates[a:a+128,3])@self.weights["outcome_weights"]
                                for a in range(0,len(candidates),128)])
        # Optimize predicted end-of-lift displacement. Classifier is diagnostic only.
        score=outputs[:,0]
        p=self.rng.permutation(len(candidates))
        best=int(p[0] if self.mode=="constant" else p[np.argmax(score[p] if self.mode=="learned" else -score[p])])
        x,y,delay,lift=candidates[best]
        return dict(target_xy_m=[float(x),float(y)],close=bool(delay>=0),lift=bool(lift),close_z_m=.127,lift_z_m=.32 if lift else .127,
                    predicted_lift=float(score[best]),predicted_picked=float(outputs[best,1]),candidate_id=best,
                    candidates=len(candidates),visual_xy_m=xy.tolist())


def audit_sensor_interface():
    """Production planner chooses solely from the supplied RGB, learned weights and seed."""
    index = json.loads((DATA/"index.json").read_text())
    episodes = []
    seen = set()
    for row in index:
        if row["split"]=="train" and row["layout_id"] not in seen:
            episodes.append(row["episode_id"])
            seen.add(row["layout_id"])
        if len(episodes)==8:
            break
    rows=[]
    checkpoint=MODEL/"grasp_wam.npz"
    for eid in episodes:
        image=np.load(SOURCE_CACHE/eid/"rgb.npy",mmap_mode="r")[0,:3,8:56].transpose(1,2,0)
        # Repeat pixels to form the expected 640x480 sensor array, retaining cached values exactly.
        workspace=np.repeat(np.repeat(image,10,axis=0),10,axis=1)
        sensors=dict(workspace=workspace,wrist=np.zeros_like(workspace),q=np.zeros(9))
        fake=dict(sensors, cube_pos_m=[1e4,-7,0],phase="release",success=False,
                  contact_substeps=[31]*4,future_action=np.ones(9),target_xy_m=[0.,8.],layout_id="different")
        clean=GraspPlanner(checkpoint,999).plan(sensors)
        changed=GraspPlanner(checkpoint,999).plan(fake)
        assert clean == changed
        rows.append(dict(eid=eid,chosen_xy_m=clean["target_xy_m"],selected_close=clean["close"],selected_lift=clean["lift"],
                         candidate_id=clean["candidate_id"]))
    result=dict(training_reset_observations=len(rows),fake_annotations_changed_decisions=0,
                distinct_candidates=len({r["candidate_id"] for r in rows}),
                inputs="workspace RGB only for WAM decision; robot proprioception handled by external IK",choices=rows)
    (MODEL/"sensor_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("operation",choices=["vision","outcomes","audit"])
    args=parser.parse_args()
    {"vision":train_visual,"outcomes":train_model,"audit":audit_sensor_interface}[args.operation]()
