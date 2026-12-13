"""Shuffle terminal RGB separately. No access to the terminal state files."""
import sys
from training.guide_reversal.review import pool_review
from training.revision_study.receipts import publish
from training.fixture_b_zeroshot.common import seal
from .study import BASE, Sliding, read, write, require, verify

REVIEW=BASE/"visual"
SC=REVIEW/"scoring"


def stage():
    st=Sliding("train")
    plan=st.plan()
    sha,_=st.choices(plan)
    require(not (st.out/"results").exists(),"Review before physical grades")
    write(REVIEW/"manifest.json",dict(count=plan["count"],randomization_seed=st.SEED))
    for j in plan["scenes"]:
        for tid in j["branches"].values():
            receipt=read(st.out/"audit/attempts"/tid/"receipt.json")
            require(receipt["decision_seal_sha256"]==sha,"Stale trial")
            write(REVIEW/"trials"/tid/"record.json",dict(carry_goal_pose=j["carry_goal_pose"]))
            for view in ("settled-outcome.png","settled-workspace.png"):
                path=f"scoring/{tid}/{view}"
                verify(st.out,{path:receipt["files_sha256"][path]})
                publish(REVIEW/path,(st.out/path).read_bytes())
    pool_review.stage(REVIEW)
    files=[SC/"blind-review-key.json",*sorted((SC/"blind-review").glob("panel-*.png"))]
    require(len(files)==9,"Incomplete panels")
    write(REVIEW/"panels.json",seal(REVIEW,[p.relative_to(REVIEW) for p in files]))


def commit(tokens):
    verify(REVIEW,read(REVIEW/"panels.json"))
    require(not (BASE/"train/results").exists() and len(tokens)==36 and set(tokens)<=set("smu"),"Invalid review")
    calls={"s":"seated inside guides","m":"missed outside seat","u":"unknown unclear"}
    path=SC/"blind-review/labels.txt"
    publish(path,"".join(f"{i} {calls[t]}\n" for i,t in enumerate(tokens,1)).encode())
    pool_review.publish(REVIEW,path)
    write(BASE/"visual.json",seal(REVIEW,sorted(p.relative_to(REVIEW) for p in REVIEW.rglob("*") if p.is_file())))
    print("Visual verdicts",tokens.count("s"),tokens.count("m"),tokens.count("u"))


def labels():
    verify(REVIEW,read(BASE/"visual.json"))
    ids=read(SC/"blind-review-key.json")
    lines=(SC/"blind-review/labels.txt").read_text().splitlines()
    require(len(ids)==len(set(ids))==len(lines)==36,"Incomplete review")
    result={}
    for i,(tid,line) in enumerate(zip(ids,lines,strict=True),1):
        n,status,_=line.split(maxsplit=2)
        require(int(n)==i and read(REVIEW/"trials"/tid/"labels.json")==dict(visual_seat=status),"Label mismatch")
        result[tid]={"seated":1,"missed":0,"unknown":None}[status]
    return result


if __name__=="__main__":
    if sys.argv[1]=="stage":
        stage()
    elif sys.argv[1]=="commit":
        commit("".join(sys.argv[2:]))
