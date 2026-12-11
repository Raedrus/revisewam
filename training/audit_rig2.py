"""Independent audit of re-render identity, new recordings, and layout-level split isolation."""
from collections import Counter,defaultdict
import json,subprocess,time
import numpy as np
from .rerender_pilot import DATA,SOURCE,EYE,LOOK
from .expand_rig2 import plan
from .motion_prior import image_features

def main():
    old=json.loads((SOURCE/"plan.json").read_text())
    trials=old+plan()
    counts=Counter();groups=defaultdict(set);total=0;max_error=0.
    for i,t in enumerate(trials):
        directory=DATA/"episodes"/t["episode_id"]
        while not (directory/"episode.json").exists():time.sleep(3)
        m=json.loads((directory/"episode.json").read_text())
        assert m["trial"]==t and m["wrist_mount"]["profile"]=="symmetric_v2"
        np.testing.assert_allclose(m["workspace_pos_m"],EYE,atol=1e-5)
        n=m["frames"]
        for filename in ("rgb.mkv","episode.mp4"):
            actual=int(subprocess.check_output(["ffprobe","-v","error","-threads","1","-count_frames","-select_streams","v:0",
                     "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(directory/filename)]))
            assert actual==n
        rows=[json.loads(l) for l in (directory/"trajectory.jsonl").read_text().splitlines()]
        assert len(rows)==n and all(r["frame"]==j for j,r in enumerate(rows))
        if i<len(old):
            om=json.loads((SOURCE/"episodes"/t["episode_id"]/"episode.json").read_text())
            assert om["result"]==m["result"] and m["contact_masks_exact"]
            max_error=max(max_error,m["replay_max_abs_state_error"])
            sr=[json.loads(l) for l in (SOURCE/"episodes"/t["episode_id"]/"trajectory.jsonl").read_text().splitlines()]
            assert all(r["joint_target_applied"]==s["joint_target_applied"] and r["skill"]==s["skill"] for r,s in zip(rows,sr))
        key=(*t["cube_offset_xy_m"],*t["pad_offset_xy_m"],t["wall_height_m"])
        groups[key].add(t["split"]);counts[t["split"]]+=1;total+=n
    assert all(len(v)==1 for v in groups.values())
    assert counts=={"train":128,"validation":10,"test":10}
    result=dict(replayed=len(old),new_episodes=len(trials)-len(old),decoded_videos=2*len(trials),frame_pairs=total,
                splits=dict(counts),physical_layouts=len(groups),cross_split_overlap=0,max_replay_error=max_error)
    (DATA/"round2_audit.json").write_text(json.dumps(result,indent=2))
    print(result)
if __name__=="__main__":main()
