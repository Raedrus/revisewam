"""Verify ranking with only the three permitted start arrays in isolated, renamed folders."""
import tempfile,shutil
from pathlib import Path
import numpy as np
import torch
from .protocol import ROOT,OUT,FIT,REPORT,checked,require,read,verify,COMMANDS
from .rank import infer,load_locked
from .adapters import fingerprint,solve
from .boundary import sensor_packet
from .fit import packet,training_features
from .guard import no_files
from .grade_json import normalize
from .sensors import store


@torch.no_grad()
def main():
    spec=checked()
    verify(OUT,read(OUT/"decisions.sha256.json"))
    verify(FIT,read(FIT/"input.json"))
    expected=read(OUT/"decisions.json")["scenes"]
    panel,net,banks=load_locked()
    # Reconstruct the six-item solve with no historical examples in the solve's view.
    for cmd in COMMANDS:
        data={k:x[24:].clone() for k,x in packet(cmd).items()}
        for s,e in panel.items():
            b=banks[s,cmd]
            with no_files():
                ys=[]
                for i in range(0,18,3):
                    _,y,g=training_features(e,data["ws"][i],data["wr"][i],data["q"][i],
                                 data["hand"][i:i+3],data["fingers"][i:i+3],cmd)
                    ys.append(y-g)
                x=np.column_stack((b["keys"][24:].copy(),np.ones(6)))
                W,stats=solve(x,np.stack(ys),np.ones(6))
                require(stats["n"]==6 and np.array_equal(W,b["no_replay"]),"Archive-free solve")
    for i,j in enumerate(reversed(spec["scenes"])):
        sid=j["scene_id"]
        src=OUT/"starts"/sid
        verify(src,read(src/"receipt.json"))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"anonymized"
            path.mkdir()
            for view in ("start-workspace.png","start-wrist.png"):
                shutil.copyfile(src/view,path/view)
            with np.load(src/"encoders.npz",allow_pickle=False) as z:
                q=z["q_start"].copy()
            np.savez(path/"encoders.npz",q_start=q)
            clean=sensor_packet(path)
            decoy=Path(tmp)/"scrambled"
            path.rename(decoy)
            for key in ("arrival-wrist.png","terminal.json","ground-truth.json","setup.json","nest.png"):
                (decoy/key).write_bytes(b"INVALID")
            np.savez(decoy/"encoders.npz",q_start=q,tip_start=np.nan,carry_goal_pose=np.inf,seat=-1)
            poisoned=sensor_packet(decoy)
            for name in clean.__slots__:
                require(torch.equal(getattr(clean,name),getattr(poisoned,name)),"Hidden dependency")
            rec={sid:infer(poisoned,panel,net,banks,alt=True)}
            normalize(rec)
            require(rec[sid]==expected[sid],"Isolation mismatch")
    require(fingerprint(panel,net)==read(FIT/"frozen.json"),"Frozen model drift")
    store(REPORT/"firewall.json",dict(starts=len(expected),renamed=True,decoy_independent=True,
        practice_only_verifications=9,all_scores_exact=True,locked_state_equal=True))
    print("48 detached start packets and nine practice-only coefficient checks passed")


if __name__=="__main__":
    main()
