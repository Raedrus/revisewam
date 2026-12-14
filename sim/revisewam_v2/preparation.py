"""Setup process only. Reproduce the prior level and raised preparation geometry."""
import math
from unittest.mock import patch
import numpy as np
import torch
from .scene import Runtime


def settings(jitter,mode,gap):
    if mode not in ("free","flat2","raised") or gap not in (None,4,16):
        raise ValueError("Unsupported preparation")
    dx,dy,deg=jitter
    yaw=math.radians(deg)
    d=np.array([math.cos(yaw),math.sin(yaw)])
    center=np.array([.468+.001*dx,-.105+.001*dy])
    height={"flat2":.002,"raised":.003,"free":0.}[mode]
    a=[*center,.008+height]
    stop=[*(center-(.055+.001*gap)*d),.006] if gap is not None else [2.,0.,.006]
    front=[*(center+.032*d),height-.0015] if height else [2.4,0.,.0015]
    rear=[*(center-.032*d),height-.0015] if mode=="flat2" else [2.5,0.,.0015]
    return dict(tab=a,stop=stop,support=front,rear=rear,yaw=yaw)


def add_parts(scene):
    from isaaclab.assets import RigidObject,RigidObjectCfg
    import isaaclab.sim as sims
    from pxr import UsdGeom,Gf
    from sim.scene import material
    scene.parts={}
    scene.looks={}
    stage=scene.sim.get_initial_stage()
    for name,size,at,col in (
        ("stop",(.020,.040,.012),(2.,0.,.006),(.14,.57,.16)),
        ("rear",(.016,.040,.003),(2.5,0.,.0015),(.36,.24,.57)),
        ("support",(.016,.040,.003),(2.4,0.,.0015),(.36,.24,.57))):
        scene.parts[name]=RigidObject(RigidObjectCfg(prim_path="/World/"+name,
            spawn=sims.CuboidCfg(size=size,
                rigid_props=sims.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True),
                collision_props=sims.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
                mass_props=sims.MassPropertiesCfg(mass=.1),visible=False),
            init_state=RigidObjectCfg.InitialStateCfg(pos=at)))
        p=f"/World/{name}Visible"
        obj=UsdGeom.Xform.Define(stage,p)
        tr,rot=obj.AddTranslateOp(),obj.AddRotateZOp()
        scene.looks[name]=(tr,rot)
        tr.Set(Gf.Vec3d(*at))
        form=sims.CuboidCfg(size=size,visual_material=material(col))
        form.func(p+"/Shape",form)


class Prepared(Runtime):
    def prepare(self,row):
        from pxr import Gf
        g=settings(row["jitter"],row["mode"],row["gap"])
        self.scene.reset()
        self.pose((.78,.29,.12))
        yaw=g["yaw"]
        for k,obj in self.scene.parts.items():
            pos=g[k]
            pose=[*pos,math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
            obj.write_root_pose_to_sim(torch.tensor([pose],dtype=torch.float32,device=obj.device))
            obj.reset()
            trans,rot=self.scene.looks[k]
            trans.Set(Gf.Vec3d(*map(float,pos)))
            rot.Set(math.degrees(yaw))
        for _ in range(6):
            self.scene.step(self.rest,render=False)
        self.pose(g["tab"],yaw)
        initial=[]
        for _ in range(24):
            self.scene.step(self.rest,render=False)
            initial.append(self.read())
        self.warm(8)
        # Setup integrity only. No payload state is inspected and no setup is returned to the actor.
        for k,obj in self.scene.parts.items():
            obj.update(1/30)
            actual=obj.data.root_link_state_w[0,:7].detach().cpu().numpy()
            trans,rot=self.scene.looks[k]
            if (np.max(abs(actual[:3]-g[k]))>1e-5 or np.max(abs(np.array(trans.Get())-g[k]))>1e-5
                or abs(abs(actual[3]*math.cos(yaw/2)+actual[6]*math.sin(yaw/2))-1)>1e-5
                or abs(math.radians(rot.Get())-yaw)>1e-5):
                raise ValueError("Setup diverged")
        return np.stack(initial[-5:])


def make(layout):
    from omni.physx import get_physx_interface
    from sim.cameras import aim_workspace
    from sim import rack_scene as rack
    from sim.scene import PandaTabletopScene
    from sim.wrist_mount import DEFAULT_WRIST
    if layout not in ("IO","OI","tray"):
        raise ValueError("Invalid layout")
    original=rack.fixed_box
    def fixed(path,size,center,color):
        name=path.rsplit("/",1)[-1]
        x,y,z=center
        if name.startswith("Guide"):
            far,near=(24,35) if layout=="IO" else (35,24)
            x=.340+(-far if name.startswith("GuideFar") else near)/1000
        if name in ("LipPost","LipLedge"):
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
            add_parts(self)
    with patch.object(rack,"fixed_box",fixed):
        scene=Scene()
    aim_workspace(scene.cameras["comparison"],(.125,.39,.195),(.34,.115,.026))
    return Prepared(scene,get_physx_interface().update_transformations,layout)
