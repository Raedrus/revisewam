"""Isaac process only. Geometry stays inside setup, terminal state leaves through a separate sink."""
import math
from unittest.mock import patch
import numpy as np
import torch


def make(layout):
    from omni.physx import get_physx_interface
    from sim.cameras import aim_workspace
    from sim import rack_scene as rack
    from sim.scene import PandaTabletopScene
    from sim.wrist_mount import DEFAULT_WRIST
    if layout not in ("IO","OI","tray"):
        raise ValueError(layout)
    original=rack.fixed_box

    def build_part(path,size,center,color):
        name=path.rsplit("/",1)[-1]
        x,y,z=center
        if name.startswith("Guide"):
            far,near=((24,35) if layout=="IO" else (35,24))
            x=.340 + (-far if name.startswith("GuideFar") else near)/1000
        elif name in ("LipPost","LipLedge"):
            x=.372
        original(path,size,(x,y,z),color)

    class Scene(rack.RackScene):
        def __init__(self):
            self.fixture,self.side,self.lip,self.tab_yaw="B","right","near",0.
            PandaTabletopScene.__init__(self,1280,960,wrist_profile=DEFAULT_WRIST,
                workspace_profile="front_high_72",arm_start=rack.PREVIEW_ARM,
                compare_workspace_profile="front_oblique")

        def _spawn_fixture(self):
            if layout!="tray":
                super()._spawn_fixture()

    with patch.object(rack,"fixed_box",build_part):
        scene=Scene()
    aim_workspace(scene.cameras["comparison"],(.125,.39,.195),(.34,.115,.026))
    return Runtime(scene, get_physx_interface().update_transformations,layout)


class Runtime:
    def __init__(self,scene,update,layout):
        self.scene=scene
        self.update=update
        self.layout=layout
        self.rest=scene.robot.data.default_joint_pos.clone()
        self.pose((.78,.29,.12))
        for _ in range(6):
            scene.step(self.rest,render=False)
        self.warm(30)

    def pose(self,xyz,yaw=0.):
        ob=self.scene.payload
        p=torch.tensor([[*xyz,math.cos(yaw*.5),0,0,math.sin(yaw*.5)]],dtype=torch.float32,device=ob.device)
        ob.write_root_pose_to_sim(p)
        ob.write_root_velocity_to_sim(torch.zeros((1,6),device=ob.device))
        ob.reset()

    def warm(self,frames):
        self.update(False,True)
        for _ in range(frames):
            self.scene.sim.render()

    def reset(self,jitter):
        dx,dy,a=jitter
        self.scene.reset()
        self.pose((.78,.29,.12))
        for _ in range(6):
            self.scene.step(self.rest,render=False)
        self.pose((.468+dx/1000,-.105+dy/1000,.008),math.radians(a))
        initial=[]
        for _ in range(24):
            self.scene.step(self.rest,render=False)
            initial.append(self.read())
        self.warm(8)
        return np.stack(initial[-5:])

    def read(self):
        return self.scene.robot.data.joint_pos[0].detach().cpu().numpy().copy()

    def step(self,target):
        self.scene.step(torch.as_tensor(target,dtype=torch.float32,device=self.rest.device).reshape(1,9),render=False)
        return self.read()

    def capture(self):
        self.update(False,True)
        packet=self.scene.observe()
        return packet["rgb"],np.asarray(packet["joint_positions"],np.float32)

    def audit_only(self):
        # Called once after withdrawal, settlement and sealing, never from a policy or teacher.
        from pxr import Usd, UsdGeom
        cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_],useExtentsHint=False)
        stage=self.scene.sim.get_initial_stage()
        boxes={}
        for k in ("Seat","EndStopFar","EndStopNear","GuideFarL","GuideNearL","GuideFarR","GuideNearR"):
            bounds=cache.ComputeWorldBound(stage.GetPrimAtPath("/World/Fixture/"+k)).ComputeAlignedRange()
            boxes[k]=[list(bounds.GetMin()),list(bounds.GetMax())]
        return dict(boxes=boxes,state=self.scene.payload.data.root_link_state_w[0].detach().cpu().tolist(),
                    q=self.read().tolist())
