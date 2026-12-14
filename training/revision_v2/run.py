"""Bounded acquisition operator. A development run cannot spend confirmation slots."""
import argparse
import concurrent.futures
import os
from pathlib import Path
import subprocess
import sys
import time

from .contracts import OUT,HERE,REPORT,ROOT,digest,load,publish,check,serial
from .registry import PLAN,MANIFEST,preflight,scheduled,register
from .replay import parity


def available(p):
    from .collect import active
    active(p)
    if not MANIFEST.exists():
        register()
    return scheduled()


def seal_sources(bundle):
    """Publish shared code once before launching any process. Workers verify it."""
    from .collect import SOURCES
    paths=list(SOURCES)
    if bundle:
        paths.extend(HERE/k for k in ("executor.py","policy.py","actuator.py","handoff.py",
                     "feedback.py","control_data.py","actors.py","features.py"))
        paths.append(OUT/"actors"/bundle/"bundle.json")
    hashes={str(f.relative_to(ROOT)):digest(f) for f in paths}
    tag=OUT/"sources"/(digest(serial(hashes))+".json")
    if not tag.exists():
        publish(tag,hashes)
    check(load(tag)==hashes,"Unexpected source tag")
    for name,sha in hashes.items():
        copy=OUT/"source-archive"/sha
        if not copy.exists():
            publish(copy,(ROOT/name).read_bytes())
        check(digest(copy)==sha,"Source archive")
    return tag


def batch(role,rows,lo,hi,bundle=None):
    seal_sources(bundle)
    grouped={}
    for row in rows:
        if role!=row["role"] or not lo<=row["draw"]<hi:
            continue
        slot=OUT/"slots"/row["slot"]
        if slot.exists():
            check((slot/"seal.json").is_file(),"Account for interrupted slot first")
            continue
        grouped.setdefault(row["layout"],[]).append(row)
    def run(layout):
        cmd=[sys.executable,"-B","-u","-m","training.revision_v2.collect",role,layout,
             "--lo",str(lo),"--hi",str(hi)]
        if bundle:
            cmd+=["--bundle",str(bundle)]
        log=OUT/"logs"/f"{role}-{layout}-{time.time_ns()}.log"
        with log.open("xb") as stream:
            proc=subprocess.run(cmd,cwd=ROOT,env=os.environ|{"OMP_NUM_THREADS":"1",
              "OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","PYTHONPATH":str(ROOT)},
              stdout=stream,stderr=subprocess.STDOUT)
        publish(log.with_suffix(".json"),dict(exit=proc.returncode,slots=[x["slot"] for x in grouped[layout]]))
        check(proc.returncode==0,f"Inspect {log}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,grouped))


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("operation",choices=("preflight","start","resume","replay"))
    cli.add_argument("--manifest",type=Path,default=PLAN)
    cli.add_argument("--run-dir",type=Path,default=OUT)
    cli.add_argument("--through",choices=("instrument","review","acquire"),default="instrument")
    args=cli.parse_args()
    check(args.manifest.resolve()==PLAN.resolve() and args.run_dir.resolve()==OUT.resolve(),
          "Only the registered acquisition profile is active")
    if args.operation=="replay":
        print(parity())
        return
    OUT.mkdir(exist_ok=True)
    for k in ("logs","manifests"):
        (OUT/k).mkdir(exist_ok=True)
    plan=preflight()
    if args.operation=="preflight":
        print("Parent and encoders verified",digest(PLAN))
        return
    rows=available(plan)
    batch("parity",rows,0,1)
    result=parity()
    if not (REPORT/"parity.json").exists():
        publish(REPORT/"parity.json",result)
    check(result==load(REPORT/"parity.json"),"Parity mismatch")
    if args.through=="instrument":
        return
    for role in ("judge_fit","judge_valid"):
        batch(role,rows,0,plan["draws"][role])
        if not (OUT/"review"/role/"blind.json").exists():
            print("WAIT_LABELS",role)
            return
    if args.through=="review":
        return
    from .visual_judge import restore
    restore()
    batch("demo_fit",rows,0,plan["draws"]["demo_fit"])


if __name__=="__main__":
    main()
