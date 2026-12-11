"""Capture a common pre-pickup observation or execute a sealed matched scene."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

import cv2
import numpy as np
import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
sys.path.insert(0, str(OUT.parent / 'full-pool-collection-v2'))
from collect import check_start, execute_breakaway, execute_carry, execute_place, held_offset
from collect import JAW_CLOSED_M, JAW_OPEN_M, nest_crop, png, localize_rack_scene, tip_pose, write_json
from adjustable import write_pose


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(fixture, index, phase):
    from protocol import check_lock, check_decisions
    check_lock()
    folder = OUT / fixture
    plan = json.loads((folder / 'manifest.json').read_text())
    job = plan['scenes'][index]
    public = folder / 'trials'
    group = job['group']
    if phase == 'execute':
        check_decisions()
        if all((folder / 'audit' / f'{tid}.json').exists() for tid in job['trials'].values()):
            return
    capture = plan['capture']
    cfg = plan['breakaway']
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    app = check_start()
    import isaaclab.sim as sim_utils
    from omni.physx import get_physx_interface
    from sim.scene import PandaTabletopScene, fixed_box, material
    from sim.rack_scene import PREVIEW_ARM, RackScene, TAB_SIZE, TAB_START
    from sim.cameras import aim_workspace
    from sim.wrist_mount import DEFAULT_WRIST

    dx, dy, deg = job['jitter']
    yaw = math.radians(deg)
    xyz = np.asarray(TAB_START) + [dx / 1000, dy / 1000, 0]
    side, lip = job['side'], job['lip']
    goal = [.340, .115 if side == 'right' else -.115, 0.]
    class Scene(RackScene):
        def _spawn_fixture(self):
            super()._spawn_fixture()
            if fixture == 'C':
                spec = plan['fixture_c_paper']
                stage = self.sim.get_initial_stage()
                for name in ('Body','LipLedge','LipPost','GuideFarL','GuideFarR','GuideNearL','GuideNearR'):
                    if not stage.RemovePrim('/World/Fixture/' + name):
                        raise RuntimeError(name)
                def box(name, size, offset, color):
                    fixed_box('/World/Fixture/'+name, tuple(size), tuple(np.array([*goal[:2], 0.])+offset), tuple(color))
                box('Body', (.132,.069,.007), [0,0,.0035], spec['body_rgb_linear'])
                for name, key in [('LipPost','lip_post'),('LipLedge','lip_ledge')]:
                    box(name, spec[key+'_size_m'], spec[key+'_center_fixture_xyz_m'], (.71,.39,.09))
                for end, key in [('Far','negative_x_guide_centers'),('Near','positive_x_guide_centers')]:
                    for flank, center in zip(('L','R'),spec[key]):
                        box('Guide'+end+flank, spec['guide_size_m'], [*center,.0125],(.40,.47,.52))
            gap = job['gap']
            if gap is not None:
                dims = np.array(cfg['stop_dimensions_mm']) / 1000
                axis = np.array([math.cos(yaw),math.sin(yaw)])
                xy = xyz[:2] - axis*(TAB_SIZE[0]/2 + gap/1000 + dims[0]/2)
                block = sim_utils.CuboidCfg(size=tuple(dims),visual_material=material((.14,.57,.16)),
                        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.))
                block.func('/World/PickupStop',block,translation=(*xy,dims[2]/2),
                           orientation=(math.cos(yaw/2),0.,0.,math.sin(yaw/2)))
    scene = Scene.__new__(Scene)
    scene.fixture='A' if fixture=='C' else 'B'
    scene.side, scene.lip, scene.tab_yaw=side,lip,0.
    PandaTabletopScene.__init__(scene,1280,960,wrist_profile=DEFAULT_WRIST,workspace_profile='front_high_72',
                               arm_start=PREVIEW_ARM,compare_workspace_profile='front_oblique')
    aim_workspace(scene.cameras['comparison'],capture['outcome_eye_m'][side],capture['outcome_aim_m'][side])
    rest=scene.robot.data.default_joint_pos.clone()
    publish=get_physx_interface().update_transformations
    def observe():
        publish(False,True)
        obs=scene.observe()
        return obs['rgb'],np.asarray(obs['joint_positions'],dtype=np.float32)
    def warm(frames):
        publish(False,True)
        for _ in range(frames):
            scene.sim.render()
    write_pose(scene.payload,(.78,.29,.12),0.)
    for _ in range(capture['startup_physics_ticks']):
        scene.step(rest,render=False)
    warm(capture['startup_render_frames'])

    for offset in job['order']:
        tid = job['trials'][str(offset)]
        trial = public / tid
        trial.mkdir(parents=True,exist_ok=True)
        if phase=='execute' and (folder/'audit'/f'{tid}.json').exists():
            continue
        scene.reset()
        write_pose(scene.payload,(.78,.29,.12),0.)
        for _ in range(cfg['kinematic_settle_ticks']):
            scene.step(rest,render=False)
        write_pose(scene.payload,xyz,yaw)
        for _ in range(cfg['settle_ticks']):
            scene.step(rest,render=False)
        warm(capture['reset_render_frames'])
        rgb,q0=observe()
        if phase=='capture':
            # The same observed pixels and encoder vector go to every candidate.
            for cmd,ident in job['trials'].items():
                dest=public/ident
                dest.mkdir(parents=True,exist_ok=True)
                for view in ('wrist','workspace'):
                    png(dest/f'start-{view}.png',rgb[view])
                png(dest/'prepickup-nest-crop.png',nest_crop(rgb['workspace'],goal))
                np.savez(dest/'encoders.npz',q_start=q0,tip_start=tip_pose(q0)[0].astype(np.float32))
                write_json(dest/'record.json',dict(trial_id=ident,scene_group=group,grasp_offset_mm=int(cmd),carry_goal_pose=goal))
            return
        audit=dict(trial_id=tid, lifted=False, arrived=False)
        with np.load(trial/'encoders.npz') as archive:
            initial={key:archive[key] for key in ('q_start','tip_start')}
        audit['max_start_joint_delta']=float(np.max(abs(q0-initial['q_start'])))
        for view in ('workspace','wrist'):
            ref=cv2.cvtColor(cv2.imread(str(trial/f'start-{view}.png')),cv2.COLOR_BGR2RGB)
            audit[view+'_start_mean_abs_rgb_delta']=float(cv2.absdiff(rgb[view],ref).mean())
        history=[q0]
        def step(cmd):
            scene.step(torch.as_tensor(cmd,dtype=torch.float32,device=rest.device).reshape(1,9),render=False)
            history.append(scene.robot.data.joint_pos[0].detach().cpu().numpy().copy())
        def sense():
            return None,None,history[-1]
        try:
            loc=localize_rack_scene(rgb['workspace'],rgb['wrist'],q0)
            ref_loc=localize_rack_scene(cv2.cvtColor(cv2.imread(str(trial/'start-workspace.png')),cv2.COLOR_BGR2RGB),
                          cv2.cvtColor(cv2.imread(str(trial/'start-wrist.png')),cv2.COLOR_BGR2RGB),initial['q_start'])
            audit['start_tab_rgb_delta_mm']=float(1000*np.linalg.norm(loc['tab_xyz']-ref_loc['tab_xyz']))
            grasp=execute_breakaway(sense,step,loc['tab_xyz'],loc['tab_axis'],offset,cfg['stroke_mm'],cfg['light_jaw_target_mm'])
            audit['lifted']=bool(grasp['lifted'])
        except ValueError as err:
            audit['pickup_error']=str(err)
        lift,ql=observe()
        png(trial/'lift-wrist.png',lift['wrist'])
        if audit['lifted']:
            try:
                correction=held_offset((lift['workspace'],lift['wrist'],ql))
                carry=execute_carry(sense,step,loc['nest_xy'],loc['rack_axis'],correction)
                audit['arrived']=bool(carry['arrived'])
            except ValueError as err:
                audit['carry_error']=str(err)
        while len(history)<4:
            step(rest[0].cpu().numpy())
        arrival,qa=observe()
        assert np.array_equal(qa,history[-1])
        for view in ('workspace','wrist'):
            png(trial/f'arrival-{view}.png',arrival[view])
        np.savez(trial/'encoders.npz',**initial,q_lift=ql,tip_lift=tip_pose(ql)[0].astype(np.float32),
                 q_arrival_hist=np.stack(history[-4:]),tip_arrival=tip_pose(qa)[0].astype(np.float32))
        settle=history[-1]
        if audit['arrived']:
            placed=execute_place(sense,step,loc['nest_xy'],loc['rack_axis'],correction)
            end=placed['end_obs'][2]
            jaw=JAW_OPEN_M if placed['released'] else JAW_CLOSED_M
            settle=np.r_[end[:7],jaw,jaw]
        for _ in range(cfg['withdrawal_settle_ticks']):
            step(settle)
        final,_=observe()
        dst=folder/'scoring'/tid
        dst.mkdir(parents=True,exist_ok=True)
        png(dst/'settled-workspace.png',final['workspace'])
        png(dst/'settled-outcome.png',final['comparison'])
        write_json(folder/'audit'/f'{tid}.json',audit)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('fixture',choices=('B','C'))
    parser.add_argument('index',type=int)
    parser.add_argument('phase',choices=('capture','execute'))
    args=parser.parse_args()
    try:
        run(args.fixture,args.index,args.phase)
        os._exit(0)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
