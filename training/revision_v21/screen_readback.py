"""Non-writing reproduction of the exact registered analysis after JSON shape loss.

The original once() wrote the file atomically, then tested Python structural
equality. JSON has no tuple type. Validate the *entire* reserialized payload
and enumerate representational differences before allowing external scoring.
"""
import contextlib
import io
from unittest.mock import patch
from training.revision_v2.contracts import load,digest,serial,check
from .contracts import HERE,OUT,REPORT,once
from .journal import verify_authority
from . import screen

ORIGINAL="03a2b7601ee94ecc9df7d6c5084346d8a91188bc762c5703cd901c8c6bb7227c"


def reproduce():
    d=load(screen.RESULT)
    check(digest(screen.RESULT)==ORIGINAL and d["source"]==digest(HERE/"screen.py"),"Original record drift")
    verify_authority("actor_valid",d["authority"])
    verify_authority("validation-host",digest(REPORT/"validation-host-authority.json"))
    log=OUT/"logs/screen.log"
    check(b"ValueError: Receipt changed" in log.read_bytes(),"Not the registered incident")
    comparisons=[]
    def verify_bytes(path,computed):
        check(path==screen.RESULT and digest(path)==ORIGINAL and path.read_bytes()==serial(computed),
              "Different canonical bytes. No scoring.")
        recovered=load(path)
        for i,row in enumerate(computed["rows"]):
            seq=row["reasons"]["dips"]
            observed=recovered["rows"][i]["reasons"]["dips"]
            check(isinstance(seq,tuple) and isinstance(observed,list) and tuple(observed)==seq,"Different dip values")
            recovered["rows"][i]["reasons"]["dips"]=tuple(observed)
        check(computed==recovered,"Difference beyond tuple/list representation")
        comparisons.append(len(recovered["rows"]))
    with patch.object(screen,"once",verify_bytes),contextlib.redirect_stdout(io.StringIO()):
        screen.main()
    check(comparisons==[144] and digest(screen.RESULT)==ORIGINAL,"Not a single immutable readback")
    once(REPORT/"screen-readback.json",dict(original=ORIGINAL,source=digest(HERE/"screen_readback.py"),
          initial_log=digest(log),rows=144,byte_exact=True,unexplained_differences=0,repeated_physical_starts=0,
          cause="JSON decoded the tuple of gap dips as a list. All 144 event records and the final choice reserialized to exactly the original bytes. No source, threshold or trial changed."))
    print("Readback passed. No new trials. Original sensor decision retained.",flush=True)


if __name__=="__main__":
    reproduce()
    from .audit import screen as audit
    audit()
