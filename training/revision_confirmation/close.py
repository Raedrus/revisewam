"""Verify the complete evidence tree and publish only the registered decision."""
import re
from training.revision_discovery.data import checked_save
from training.revision_study.registry import verify_parents
from .protocol import (ROOT, RUN, OUT, BUNDLE, DEMO, INCIDENT, HERE, REPORT, PLAN, CANDIDATE,
                       digest, hashes, read, ledger, require, verify, parents, checked)
from .sensors import store
from .integrity import recovery, chronology
from .release import default_mode


def bundles(spec):
    parents()
    require({str(k): v for k,v in verify_parents().items()} == read(RUN/"protocol.json")["upstream"],
            "Historical checkpoint drift")
    verify(BUNDLE, read(BUNDLE/"seal.json"))
    verify(BUNDLE, read(BUNDLE/"runtime.json"))
    verify(DEMO, read(DEMO/"seal.json"))
    verify(INCIDENT, read(REPORT/"demo-incident.json")["files"])
    recovery(spec)
    verify(ROOT,read(RUN/"supplement.json")["files"])
    require((RUN/"supplement.json").stat().st_mtime_ns < read(OUT/"decisions.json")["issued"],
            "Supplement chronology")
    portable=read(REPORT/"portable.json")
    require(portable["sha256"]==digest(RUN/"sensor-policy.zip") and len(portable["checks"])==6
            and portable["exact"] and portable["runtime"]==digest(BUNDLE/"runtime.json"),"Capsule")
    cross=read(REPORT/"crosscheck.json")
    require(cross["geometry_checked"]==1944 and cross["all_integer_contrasts_exact"]
            and cross["statuses"]==read(REPORT/"summary.json")["statuses"],"Cross-check")
    verify(OUT, read(OUT/"decisions.sha256.json"))
    for name in ("measurements", "evaluated"):
        verify(ROOT, read(OUT/f"{name}.json"))
    for j in spec["scenes"]:
        f = OUT/"starts"/j["scene_id"]
        verify(f, read(f/"receipt.json"))
        for job in j["jobs"]:
            tid = job["trial"]
            for prefix in ("live", "audit/transport"):
                f = OUT/prefix/tid
                verify(f, read(f/"receipt.json"))
            f = OUT/"audit/instrumentation"/tid
            verify(f, read(f/"trace.json")["files"])
            verify(OUT, read(OUT/"audit/attempts"/tid/"receipt.json")["files_sha256"])
    require(not list(RUN.rglob(".partial-*")), "Unfinished publication")


def check_links():
    for path in (PLAN, HERE/"README.md", REPORT/"README.md", REPORT/"paper.md"):
        for url in re.findall(r'\]\(([^)]*)\)', path.read_text()):
            if not url.startswith(("https://", "#")):
                target = (path.parent/url.split("#")[0]).resolve()
                require(target.exists() or target in (REPORT/"SHA256SUMS", RUN/"closed.json"), url)


def verdict(summary, audit, integrity, boundary):
    require(summary["attempts"] == audit["terminal_checks"] == 1944 and audit["exact"]
            and audit["event_checks"] == 44712 and audit["totals"] == 483, "Missing audit")
    require(audit["gates"] == summary["gates"] and len(audit["gates"]) == 8
            and audit["pass"] == summary["statistical_and_engineering_pass"] == all(audit["gates"].values()),
            "Inconsistent promotion")
    require(integrity["pass"] and integrity["cross_role_overlap"]==0
            and integrity["raw_score_vectors"]==1296 and integrity["donor_sets"]==5832,
            "Custody discrepancy")
    require(boundary["exact"] and boundary["original_scores"] == 1944
            and boundary["retrospective_scores"] == 3*boundary["retrospective_menus"],
            "Sensor boundary")
    return audit["pass"]


def main():
    spec = checked()
    check_links()
    bundles(spec)
    summary, audit, integrity, boundary = [read(REPORT/f"{key}.json") for key in
                                           ("summary", "independent", "integrity", "boundary")]
    require(integrity["times"]==chronology(), "Changed timestamps")
    require(read(REPORT/"demo-check.json")["exact"] and read(REPORT/"demo-check.json")["grade"] is None,
            "Unverified demonstration")
    promote = verdict(summary, audit, integrity, boundary)
    seal = RUN/"closed.json"
    index = REPORT/"SHA256SUMS"
    names = [PLAN, HERE/"README.md", *HERE.rglob("*.py"), *REPORT.rglob("*"),
             *RUN.glob("*"), *(RUN/"interrupted").glob("*"), *OUT.glob("*.json"), *(OUT/"logs").glob("*"),
             BUNDLE/"seal.json", DEMO/"seal.json"]
    files = hashes([p for p in names if p.is_file() and p not in (seal,index)])
    store(seal, dict(files=files, default=CANDIDATE if promote else "v3", promoted=promote,
                     gates=summary["gates"], bundle=digest(BUNDLE/"runtime.json"), rollback="v3",
                     weights_changed=False, draws=36, starts=216, menus=648, attempts=1944,
                     scope="Simulated calibrated right station, six registered conditions only"))
    verify(ROOT, read(seal)["files"])
    files.update(hashes([seal]))
    checked_save(index, "".join(f"{files[k]}  {k}\n" for k in sorted(files)).encode())
    verify(ROOT, ledger(index))
    require(default_mode()==("candidate" if promote else "v3"), "Default mismatch")
    print("Verified",len(files),"entries plus nested receipts. Scoped default",read(seal)["default"])


if __name__=="__main__":
    main()
