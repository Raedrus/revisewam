"""Use the archive's anonymous RGB panel workflow. No physical grades for fitting."""
import sys
from training.guide_reversal.review import pool_review
from .collect import OUT,read,require,digest,load,verify,write,seal,publish


def stage():
    _,jobs = load("train")
    folder = OUT/"train"
    ids = [t for j in jobs for t in j["branches"].values()]
    require(len(set(ids))==48,"Missing training IDs")
    for tid in ids:
        r = read(folder/"audit/attempts"/tid/"receipt.json")
        require(r["decision_seal_sha256"]==digest(OUT/"lock.json"),"Wrong protocol")
        verify(folder,r["files_sha256"])
    write(folder/"manifest.json",dict(count=len(ids),randomization_seed=477002))
    pool_review.stage(folder)
    scoring = folder/"scoring"
    files = ["blind-review-key.json",*[str(p.relative_to(scoring)) for p in sorted((scoring/"blind-review").glob("panel-*.png"))]]
    require(len(files)==11,"Panel count")
    write(scoring/"blind-review-input.json",seal(scoring,files))


def commit():
    folder = OUT/"train"
    scoring = folder/"scoring"
    verify(scoring,read(scoring/"blind-review-input.json"))
    tokens = "".join(sys.argv[2:]).lower()
    require(len(tokens)==48 and set(tokens)<=set("smu"),"Require 48 ordered visual calls")
    line = {"s":"seated inside seat","m":"missed not seated","u":"unknown unresolved"}
    path = scoring/"blind-review/labels.txt"
    publish(path,"".join(f"{i+1} {line[t]}\n" for i,t in enumerate(tokens)).encode())
    pool_review.publish(folder,path)
    print("Registered blind visual labels",tokens.count("s"),tokens.count("m"),tokens.count("u"))


if __name__=="__main__":
    {"stage":stage,"commit":commit}[sys.argv[1]]()
