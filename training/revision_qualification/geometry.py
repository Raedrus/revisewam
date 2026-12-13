"""Intervene at fixture construction only. The original runner and motors remain fixed."""
from unittest.mock import patch
import numpy as np
from training.rack_skills import tip_pose
from training.revision_study.receipts import write
from .protocol import require,read

BASE_COLOR = (.40,.47,.52)
LIGHT_COLOR = (.77,.77,.77)


def modified_box(job, name, size, center, color):
    xyz = list(center)
    if name=="Body":
        size = (job["body_mm"]/1000.,*size[1:])
    elif name in ("LipPost","LipLedge"):
        xyz[0] = .340 + job["lip_mm"]/1000.
    elif name.startswith("Guide"):
        far, near = job["guide_mm"]
        xyz[0] = .340 + (-far if name.startswith("GuideFar") else near)/1000.
        if job["variant"]=="finish":
            color=LIGHT_COLOR
    return tuple(size), tuple(xyz), tuple(color)


def verify_geometry(job, record):
    keys={"Body","Seat","LipPost","LipLedge","EndStopFar","EndStopNear",
          "GuideFarL","GuideFarR","GuideNearL","GuideNearR"}
    if "shim_mm" in job:
        keys.add("RimGuide")
    require(set(record)==keys,"Incomplete measured geometry")
    for name,value in record.items():
        low,high = np.asarray(value["bounds"])
        require(np.allclose(high-low,value["size"],rtol=0,atol=1e-5)
                and np.allclose((high+low)/2,value["center"],rtol=0,atol=1e-5),
                "Collider/visual pose mismatch for "+name)
    center = job["carry_goal_pose"][:2]
    require(np.allclose(record["Body"]["center"][:2],center) and
            np.isclose(record["Body"]["size"][0],job["body_mm"]/1000.),"Body mismatch")
    for name in ("LipPost","LipLedge"):
        require(np.isclose(record[name]["center"][0]-center[0],job["lip_mm"]/1000.),"Lip mismatch")
    for end,dx in zip(("Far","Near"),(-job["guide_mm"][0], job["guide_mm"][1])):
        for flank,dy in zip(("L","R"),(-.0165,.0165)):
            part=record[f"Guide{end}{flank}"]
            require(np.allclose(part["center"],[center[0]+dx/1000,center[1]+dy,.0125])
                    and np.allclose(part["size"],[.015,.005,.011]),"Guide mismatch")


def _passive_grasp(runner, out, job):
    """Keep privileged readings on a one-way evaluation path after decisions are sealed."""
    original = runner.breakaway

    def run(sense, step, tab_xyz, tab_axis, offset_mm, stroke_mm, jaw_mm):
        samples = []
        def snapshot():
            q = sense()[2]
            # Evaluation log only. No state is returned to the controller.
            pos = runner.scene.payload.data.root_link_state_w[0,:7].detach().cpu().tolist()
            samples.append((q,dict(tick=int(runner.scene.step_index),pose=pos,tip=tip_pose(q)[0].tolist())))
        def logged_step(cmd):
            step(cmd)
            snapshot()
        snapshot()
        result=original(sense,logged_step,tab_xyz,tab_axis,offset_mm,stroke_mm,jaw_mm)
        markers={}
        for name in ("light_close","stroke_end","clamped","obs"):
            q=result[name][2]
            markers[name]=next(i for i,(measured,_) in enumerate(samples) if measured is q)
        ident=job["branches"][str(offset_mm)]
        write(out/"interventions"/f"grasp-{ident}.json",dict(trial_id=ident,command_mm=offset_mm,
              use="evaluation_only",tab_rgb=tab_xyz.tolist(),axis_rgb=tab_axis.tolist(),
              measured_stroke_mm=result["measured_stroke_mm"],markers=markers,frames=[v for _,v in samples]))
        return result
    runner.breakaway=run


def build_runner(engine, plan, job, out, phase):
    from pxr import Usd, UsdGeom, Gf
    from sim import rack_scene as rack

    original_box = rack.fixed_box
    parts={}
    def box(path,size,center,color):
        name=path.rsplit("/",1)[-1]
        size,center,color=modified_box(job,name,size,center,color)
        parts[name]=dict(size=list(size),center=list(center),color=list(color))
        original_box(path,size,center,color)
    original_spawn = rack.RackScene._spawn_fixture
    def spawn(scene):
        original_spawn(scene)
        stage=scene.sim.get_initial_stage()
        if job["side"]=="left":
            for i,side in enumerate((-1,1)):
                for j in (0,1):
                    prim=stage.GetPrimAtPath(f"/World/Fixture/Fastener{i}{j}")
                    attr=prim.GetAttribute("xformOp:translate")
                    v=attr.Get()
                    attr.Set(Gf.Vec3d(.340+side*.044,v[1],v[2]))
        if "shim_mm" in job:
            box("/World/Fixture/RimGuide",(.015,.005,.011),(.340+job["shim_mm"]/1000.,.115-.029,.0125),BASE_COLOR)

    with patch.object(rack,"fixed_box",box),patch.object(rack.RackScene,"_spawn_fixture",spawn):
        runner=engine.FixtureBRunner(plan,job)
    stage=runner.scene.sim.get_initial_stage()
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_],useExtentsHint=False)
    for name,part in parts.items():
        prim=stage.GetPrimAtPath("/World/Fixture/"+name)
        bounds=cache.ComputeWorldBound(prim).ComputeAlignedRange()
        part["bounds"]=[list(bounds.GetMin()),list(bounds.GetMax())]
    verify_geometry(job,parts)
    folder=out/"interventions"
    if phase=="execute":
        require(read(folder/f"capture-{job['scene_id']}.json")==parts,"Geometry changed before execution")
        _passive_grasp(runner,out,job)
    write(folder/f"{phase}-{job['scene_id']}.json",parts)
    return runner
