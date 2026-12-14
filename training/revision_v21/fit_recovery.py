"""Crash-only replay of a fit that never wrote any weights.

The original started.json and log stay available. Never replace a successful
or partially written checkpoint. Never run if the initial process is alive.
"""
from pathlib import Path
from training.revision_v2.contracts import check,digest,load,publish
from .contracts import OUT,REPORT
from .journal import verify_authority

def quarantine():
    source=OUT/"actors/P1-21341"
    check({f.name for f in source.iterdir()}=={"started.json"},"Checkpoint exists or missing start")
    start=load(source/"started.json")
    check((start["arm"],start["seed"])==("P1",21341),"Unexpected fit")
    verify_authority("fit",start["authority"])
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args=p.read_bytes().split(b"\0")
        except (OSError,PermissionError):
            continue
        check(b"training.revision_v21.fit_actor" not in args,"Live fit")
    log=OUT/"logs/fit.log"
    dest=OUT/"interrupted_fit"/source.name
    dest.parent.mkdir(exist_ok=True)
    check(not dest.exists(),"Already consumed")
    publish(REPORT/"fit-interruption.json",dict(authority=start["authority"],arm=start["arm"],seed=start["seed"],
      original=digest(source/"started.json"),source=digest(Path(__file__)),log=digest(log),
      progress="1200 logged updates. Exact interruption step unknown. No checkpoint or completed fit.",
      disposition="Preserve partial compute, replay the identical fixed seed and optimizer from initialization. No extra physical observations, changed labels, new settings or candidate selection."))
    source.rename(dest)


if __name__=="__main__":
    quarantine()
