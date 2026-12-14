"""Optional, separately frozen second optical reading. No physical scores."""
import sys
import time
import cv2
from training.revision_v2.contracts import check, digest, load
from .contracts import HERE, OUT, REPORT, once
from .reference import REFERENCE, BoundaryRead
from .review_labels import inputs

ROLES=("inspector_challenge","inspector_execution","carry")


def read(role):
    check(role in ROLES and load(REFERENCE)["passed"] and load(REFERENCE)["source"]==digest(HERE/"reference.py"),
          "Invalid reference")
    path = REPORT/(role+"-predictions.json")
    end = REPORT/(role+"-external.json")
    check(not end.exists(),"No late reads")
    ref=BoundaryRead()
    # The reader gets only the settled pixels, never an ID, prediction or outcome.
    d=OUT/"inspector/matched/pairs" if role==ROLES[0] else OUT/"slots"
    calls=[]
    for item in load(path)["rows"]:
        if role=="carry" and not item["calls"]:
            continue
        t={k:item[k] for k in ("id","seal")}
        rgb=inputs(t,d/t["id"])
        vote,dist=ref(rgb.settled_near,rgb.settled_top)
        calls.append(dict(**t,vote=vote,edge_distance_px=dist))
    check(not end.exists(),"Already graded")
    once(REPORT/(role+"-independent.json"),dict(rows=calls,reference=digest(REFERENCE),locked_ns=time.time_ns(),
         source=digest(HERE/"independent_rgb.py"),enrollment=digest(path),
         usage="Separate blind algorithmic read. No promotion and no training."))
    print("Optical reference sealed",role,len(calls))


if __name__=="__main__":
    cv2.setNumThreads(1)
    read(sys.argv[1])
