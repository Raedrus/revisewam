"""Physical setup and acquisition. No object-state return channel to either skill."""
import sys,os,traceback,subprocess,time,math,io
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from training.fixture_b_zeroshot.common import PYTHON,ENV
from .protocol import ROOT,PRACTICE as OUT,practice as checked,verify,read,write,digest,require,publish,hashes
from .motor import original,execute


def geometry(jitter,item):
    dx,dy,deg=jitter
    yaw=math.radians(deg)
    x=np.array([math.cos(yaw),math.sin(yaw)])
    y=np.array([-x[1],x[0]])
    center=np.array([.468+dx*.001,-.105+dy*.001])
    mode=item["mode"]
    stop=center-(.055+item["gap"]*.001)*x
    level=mode.startswith("flat")
    h=int(mode[-1])*.001 if level else .003 if mode=="raised" else 0.
    return dict(stop=[*stop,.006],
                support=[*(center+.032*x),h-.0015] if h else [2.4,0.,.0015],
                rear=[*(center-.032*x),h-.0015] if level else [2.5,0.,.0015],
                tab=[*center,.008+h],yaw=yaw,color=mode=="color")


def save_arrays(path,**kwargs):
    f=io.BytesIO()
    np.savez_compressed(f,**kwargs)
    publish(path,f.getvalue())


def save_rgb(folder,prefix,rgb):
    import cv2
    for k in ("workspace","wrist"):
        ok,arr=cv2.imencode(".png",cv2.cvtColor(rgb[k],cv2.COLOR_RGB2BGR))
        require(ok,"Image encoding")
        publish(folder/f"{prefix}-{k}.png",arr.tobytes())


def worker(phase,index):
    import cv2,torch
    from .guard import camera
    m=checked()
    block=m["blocks"][index]
    cfg=m["breakaway"]
    cap=m["capture"]
    if phase=="execute":
        verify(OUT,read(OUT/"issued.sha256.json"))
        seal=digest(OUT/"issued.sha256.json")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    motor=original()
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
    from isaaclab.assets import RigidObject,RigidObjectCfg
    import isaaclab.sim as sims
    from omni.physx import get_physx_interface
    from pxr import UsdGeom,Gf
    from sim.rack_scene import RackScene,PREVIEW_ARM,TAB_START,TAB_SIZE
    from sim.scene import PandaTabletopScene,material
    require(tuple(TAB_START)==(.468,-.105,.008) and tuple(TAB_SIZE)==(.09,.024,.012),"Wrong tab")
    class Table(RackScene):
        def __init__(self):
            self.tab_yaw=0.
            self.parts={}
            self.looks={}
            PandaTabletopScene.__init__(self,1280,960,wrist_profile=cap["wrist_profile"],
                workspace_profile=cap["workspace_profile"],arm_start=PREVIEW_ARM)

        def _spawn_fixture(self):
            stage=self.sim.get_initial_stage()
            for name,size,at,colors in (
                ("stop",(.020,.040,.012),(2.,0.,.006),[(.14,.57,.16),(.12,.25,.72)]),
                ("rear",(.016,.040,.003),(2.5,0.,.0015),[(.36,.24,.57)]),
                ("support",(.016,.040,.003),(2.4,0.,.0015),[(.36,.24,.57)])):
                self.parts[name]=RigidObject(RigidObjectCfg(prim_path="/World/"+name,
                    spawn=sims.CuboidCfg(size=size,
                        rigid_props=sims.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True),
                        collision_props=sims.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
                        mass_props=sims.MassPropertiesCfg(mass=.1),visible=False),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=at)))
                for i,col in enumerate(colors):
                    path=f"/World/{name}Visual{i}"
                    obj=UsdGeom.Xform.Define(stage,path)
                    tr,rot=obj.AddTranslateOp(),obj.AddRotateZOp()
                    self.looks[name,i]=(tr,rot)
                    tr.Set(Gf.Vec3d(*at))
                    form=sims.CuboidCfg(size=size,visual_material=material(col))
                    form.func(path+"/Shape",form)
    scene=Table()
    update=get_physx_interface().update_transformations
    rest=scene.robot.data.default_joint_pos.clone()
    def observe():
        update(False,True)
        o=scene.observe()
        return o["rgb"],np.asarray(o["joint_positions"],dtype=np.float32)
    def warm(n):
        update(False,True)
        for _ in range(n):
            scene.sim.render()
    def reset(item):
        g=geometry(block["jitter"],item)
        scene.reset()
        motor.write_pose(scene.payload,(.78,.29,.12),0.)
        for name,obj in scene.parts.items():
            motor.write_pose(obj,g[name],g["yaw"],reset_velocity=False)
        for (name,i),(tr,rot) in scene.looks.items():
            pos=g[name] if name!="stop" or i==int(g["color"]) else [2.7,0.,.006]
            tr.Set(Gf.Vec3d(*map(float,pos)))
            rot.Set(math.degrees(g["yaw"]))
        for _ in range(cfg["kinematic_settle_ticks"]):
            scene.step(rest,render=False)
        motor.write_pose(scene.payload,g["tab"],g["yaw"])
        for _ in range(cfg["settle_ticks"]):
            scene.step(rest,render=False)
        warm(cap["reset_render_frames"])
        views,q=observe()
        # Isolated setup audit. Never read tab state. Return RGB and measured joints only.
        audit={}
        for name,obj in scene.parts.items():
            obj.update(1/30)
            phys=obj.data.root_link_state_w[0,:7].detach().cpu().numpy().copy()
            tr,rot=scene.looks[name,int(g["color"]) if name=="stop" else 0]
            audit[name]=dict(physical=phys.tolist(),visual=list(tr.Get()),angle=rot.Get())
        ident=item["scene"] if phase=="capture" else item["trial"]
        write(OUT/"audit/setup"/(ident+".json"),audit)
        return views,q

    motor.write_pose(scene.payload,(.78,.29,.12),0.)
    for _ in range(cap["startup_physics_ticks"]):
        scene.step(rest,render=False)
    warm(cap["startup_render_frames"])
    for item in block["starts"] if phase=="capture" else block["trials"]:
        start=OUT/"starts"/item.get("source",item["scene"])
        if phase=="capture":
            start.mkdir(parents=True)
            views,q=reset(item)
            save_rgb(start,"start",views)
            save_arrays(start/"encoders.npz",q_start=q)
            write(start/"receipt.json",hashes(start.glob("*"),start))
            continue
        verify(start,read(start/"receipt.json"))
        folder=OUT/"trials"/item["trial"]
        folder.mkdir(parents=True)
        write(folder/"attempt.json",dict(trial=item["trial"],scene=item["scene"],command=item["command"],source=item["source"],seal=seal,started=time.time_ns()))
        live,q=reset(item)
        save_rgb(folder,"live",live)
        with np.load(start/"encoders.npz") as a:
            require(np.array_equal(q,a["q_start"]),"Measured start joint mismatch")
        views=[camera(start/f"start-{k}.png") for k in ("workspace","wrist")]
        history=[q]
        targets=[]
        boundary=[]
        def step(cmd):
            targets.append(np.asarray(cmd).copy())
            scene.step(torch.as_tensor(cmd,dtype=torch.float32,device=rest.device).reshape(1,9),render=False)
            history.append(scene.robot.data.joint_pos[0].detach().cpu().numpy().copy())
        def sense():
            return None,None,history[-1]
        def lift():
            rgb,ql=observe()
            require(np.array_equal(ql,history[-1]),"Lift alignment")
            boundary.append(len(targets))
            save_rgb(folder,"lift",rgb)
            return rgb["wrist"],ql
        try:
            result=execute(motor,views,q,step,sense,lift,cfg,item["command"])
        except ValueError as e:
            result=dict(lifted=False,arrived=False,error=str(e))
        arrival,qa=observe()
        require(np.array_equal(qa,history[-1]),"Arrival alignment")
        save_rgb(folder,"arrival",arrival)
        save_arrays(folder/"encoders.npz",history=np.stack(history),targets=np.array(targets),
                    q_start=q,q_arrival_hist=np.stack(history[-4:]))
        write(folder/"record.json",dict(motor=result,lift=boundary,commands=len(targets),end=time.time_ns()))
        write(folder/"receipt.json",hashes(folder.glob("*"),folder))
        print("recorded",item["trial"],flush=True)


def batch(phase,n):
    m=checked()
    require(phase in ("capture","execute") and n in (1,2),"Phase or concurrency")
    pending=[]
    for b in m["blocks"]:
        dirs=([OUT/"starts"/x["scene"] for x in b["starts"]] if phase=="capture" else
              [OUT/"trials"/x["trial"] for x in b["trials"]])
        if all((d/"receipt.json").exists() for d in dirs):
            continue
        require(not any(d.exists() for d in dirs),"Partial session. Preserve all attempts.")
        pending.append(b["index"])
    def launch(i):
        t=time.time_ns()
        path=OUT/"logs"/f"{phase}-{i}-{t}.log"
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as f:
            r=subprocess.run([PYTHON,"-B","-u","-m",__spec__.name,"worker",phase,str(i)],
                             cwd=ROOT,env=os.environ|ENV,stdout=f,stderr=subprocess.STDOUT)
        write(path.with_suffix(".json"),dict(index=i,phase=phase,start=t,end=time.time_ns(),code=r.returncode))
        require(r.returncode==0,str(path))
        print(phase,i,"complete",flush=True)
    with ThreadPoolExecutor(max_workers=n) as pool:
        for i in range(0,len(pending),n):
            list(pool.map(launch,pending[i:i+n]))


if __name__=="__main__":
    if sys.argv[1]=="worker":
        try:
            worker(sys.argv[2],int(sys.argv[3]))
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        batch(sys.argv[1],int(sys.argv[2]))
