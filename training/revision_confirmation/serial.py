"""Dispatch the registered worker with a dual orientation readback for the four small-angle setups."""
import os,sys,time,subprocess,traceback
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from training.fixture_b_zeroshot.common import ENV,PYTHON
from .protocol import RUN,OUT,ROOT,write,checked,read,require,verify
from . import collect,setup,heading


def batch(phase):
    verify(ROOT,read(RUN/"precision.json")["files"])
    spec=checked()
    verify(ROOT,read(RUN/"serial.json")["files"])
    verify(ROOT,read(RUN/"reset-recovery.json")["files"])
    pending=[]
    for j in spec["scenes"]:
        files=([OUT/"starts"/j["scene_id"]/"receipt.json"] if phase=="capture" else
               [OUT/"audit/instrumentation"/a["trial"]/"trace.json" for a in j["jobs"]])
        if all(p.is_file() for p in files):
            continue
        require(not any(p.parent.exists() for p in files),"Preserve partial session")
        pending.append(j["reset"])
    require(pending==[143,*range(145,216)],"Unexpected pending session")
    def launch(i):
        path=OUT/"logs"/f"{phase}-{i:02d}-{time.time_ns()}.log"
        module=collect.__name__ if i<212 else __spec__.name
        t=time.time_ns()
        with path.open("xb") as f:
            result=subprocess.run([PYTHON,"-B","-u","-m",module,"worker",phase,str(i)],
                        cwd=ROOT,env=os.environ|ENV,stdout=f,stderr=subprocess.STDOUT)
        write(path.with_suffix(".json"),dict(index=i,phase=phase,start=t,end=time.time_ns(),code=result.returncode))
        require(result.returncode==0,str(path))
        print(phase,i,"finished",flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(0,len(pending),1):
            list(pool.map(launch,pending[i:i+1]))


if __name__=="__main__":
    if sys.argv[1]=="worker":
        try:
            with patch.object(setup,"build_runner",heading.build_runner):
                collect.worker(sys.argv[2],int(sys.argv[3]))
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        require(sys.argv[1]=="execute","Invalid phase")
        batch(sys.argv[1])
