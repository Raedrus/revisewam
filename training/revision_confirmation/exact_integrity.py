"""Additional read-only custody and sensor checks. Never used by the decision engine."""
from collections import Counter
import hashlib
import csv
import cv2
import numpy as np
import torch
from training.revision_adaptation.splits import paired, disjoint, token
from training.revision_adaptation.adapters import dino
from training.revision_selective.verify import physical
from training.revision_adaptation.guard import no_files, camera
from .protocol import (ROOT, RUN, REPORT, OUT, HIST, FIT, PARENT, POOL, CAL, DEMO, INCIDENT, BUNDLE,
    checked, check_roles, schedule, require, read, verify, digest, ARMS, COMMANDS, ROUTES,
    CANDIDATE, RADIUS, REGIMES)
from .sensors import store, table
from .policy import Policy
from .boundary import sensor_packet

LOCK = "d1bb20c2b2aa31a26af7f40c0f80e09261c28e0398e3848680165e33108ebfed"


def split(spec):
    check_roles(spec)
    require(spec == schedule(), "Changed reset schedule")
    prior = FIT.parent
    practice = read(prior/"practice-plan.json")["blocks"]
    folders = {
        "archive": [POOL/"trials"/x["id"] for x in read(prior/"archive.json")],
        "practice": [prior/"practice/starts"/b["starts"][0]["scene"] for b in practice],
        "demo": [DEMO/"start", INCIDENT/"start"],
    }
    ids = {"archive": [f.name for f in folders["archive"]],
           "practice": [j["trial"] for b in practice for j in b["trials"]]}
    groups = {}
    for name, root, plan in [
        ("qualification", PARENT, PARENT/"manifest.json"),
        ("3B", prior/"evaluation", prior/"evaluation-plan.json"),
        ("calibration", CAL, HIST/"calibration.json"),
        ("3C", HIST/"evaluation", HIST/"evaluation.json"),
        ("confirmation", OUT, RUN/"manifest.json")
    ]:
        scenes = read(plan)["scenes"]
        folders[name] = [root/"starts"/j["scene_id"] for j in scenes]
        ids[name] = [t["trial"] for j in scenes for t in j["jobs"]]
        groups[name] = [j["group"] for j in scenes]
    packets = {k: [paired(f) for f in fs] for k, fs in folders.items()}
    for records in (ids, groups, packets, {k: [d.name for d in v] for k,v in folders.items() if k!="demo"}):
        disjoint(records)
    require(len(set(ids["confirmation"])) == 1944 and len(set(groups["confirmation"])) == 36,
            "Coverage mismatch")
    return {k: dict(starts=len(v), unique_pairs=len(set(v)), pairs_sha=token(v),
                    attempts=len(ids.get(k, [])), trials_sha=token(ids.get(k, []))) for k,v in packets.items()}


def recovery(spec):
    q = RUN/"interrupted"
    verify(ROOT, read(q/"seal.json"))
    require(digest(RUN/"precommit.json") == LOCK, "Original lock")
    detail = read(q/"incident.json")
    before = detail["before"]
    a,b = [j["scene_id"] for j in spec["scenes"][22:24]]
    f = OUT/"starts"/a
    for path, sha in before.items():
        p = ROOT/path
        if b in path or ".partial-" in path:
            kept = q/path.split("/evaluation/")[1].replace("/", "_")
            require(digest(kept) == sha, "Interrupted bytes")
            if ".partial-" in path:
                p = OUT/"audit/capture-geometry"/(a+".json")
        require(digest(p) == sha, "Recovered or subsequent setup bytes differ")
    require(all(str((f/name).relative_to(ROOT)) in before for name in read(f/"receipt.json"))
            and len(read(f/"receipt.json")) == 4, "Replaced first observation")
    require(max((f/name).stat().st_mtime_ns for name in read(f/"receipt.json")) <
            detail["time_ns"] < (f/"receipt.json").stat().st_mtime_ns, "Unexpected recovery order")
    return dict(controller_exit=detail["controller_exit"], interrupted_capture_indices=[22,23],
                original_sensor_files_preserved=4, recovery_publications=1, repeated_observations=0,
                actions_started_at_interruption=0, repeated_actions=0)


def chronology():
    stamp = lambda p: p.stat().st_mtime_ns
    def window(phase):
        entries = [read(p) for p in (OUT/"logs").glob(phase+"-*.json")]
        require(len(entries)==216 and sorted(x["index"] for x in entries if x["code"]==0)==list(range(216)),
                "Incomplete session receipts")
        recovered = [x for x in entries if "recovery" in x]
        require([x["index"] for x in recovered] == ([22] if phase=="capture" else []), "Recovery scope")
        events = sorted(e for x in entries for e in [(x["start"],1), (x["end"],-1)])
        require(np.cumsum([e[1] for e in events]).max()<=2, "Excess concurrent sessions")
        return events[0][0], events[-1][0]
    issued = read(OUT/"decisions.json")
    replay = read(OUT/"readback.json")
    require(issued["lock"]==LOCK and issued["bundle"]==digest(BUNDLE/"runtime.json")
            and replay["seal"]==digest(OUT/"decisions.sha256.json") and replay["exact"]
            and replay["arms"]==list(ARMS) and replay["seed_arm_menus"]==14256, "Ranking identity")
    ns = dict(bundle=stamp(BUNDLE/"seal.json"), registered=stamp(RUN/"precommit.json"))
    ns["capture"], ns["captured"] = window("capture")
    ns.update(issued=issued["issued"], decisions_sealed=stamp(OUT/"decisions.sha256.json"),
              verified=replay["verified_ns"])
    ns["motion"], done = window("execute")
    traces = [read(p)["end_ns"] for p in (OUT/"audit/instrumentation").glob("*/trace.json")]
    require(len(traces)==1944 and max(traces)<=done<stamp(REPORT/"boundary.json"), "Missing motion")
    ns.update(last_trace=max(traces), retrospective=stamp(OUT/"substitutions.json"),
              measurements=stamp(OUT/"measurements.json"), boundary=stamp(REPORT/"boundary.json"),
              terminal_audit=stamp(OUT/"evaluated.json"), summary=stamp(REPORT/"summary.json"))
    require(list(ns.values())==sorted(ns.values()), "Information cutoff violation")
    ns["workers_done"] = done
    return ns


def weights(dist):
    # Sort the full list, then share the third position equally across exact ties.
    cut = sorted(dist)[2]
    inner = np.flatnonzero(dist < cut)
    edge = np.flatnonzero(dist == cut)
    w = np.zeros(len(dist))
    w[inner] = 1/3
    w[edge] = ((3-len(inner))/len(edge))/3
    return w


@torch.no_grad()
def routes(spec):
    signed = read(OUT/"decisions.json")["scenes"]
    policy = Policy(0)
    models = [policy, Policy(1, net=policy.net), Policy(2, net=policy.net)]
    keys = policy.mem["keys"]
    new = keys[0,24:]
    sq = lambda x,y: float(np.sum(np.square(x-y)))
    loo = max(min(sq(x,y) for j,y in enumerate(new) if i!=j) for i,x in enumerate(new))
    data = []
    rounding = []
    for j in spec["scenes"]:
        sid = j["scene_id"]
        item = signed[sid]
        f = OUT/"starts"/sid
        packet = sensor_packet(f)
        views = [camera(f/f"start-{view}.png") for view in ("workspace","wrist")]
        with np.load(f/"encoders.npz") as enc:
            q = enc["q_start"]
        with no_files():
            key = dino(policy.net,packet.ws_pickup,packet.wr_start)
        require(hashlib.sha256(key.tobytes()).hexdigest()==item["feature_sha256"], "Key mismatch")
        dp = min(sq(x,key) for x in new)
        dh = min(sq(x,key) for x in keys[:,:24].reshape(-1,len(key)))
        ok = dp<=RADIUS and dp<dh
        route = dict(practice=dp, archive=dh, accepted=ok, loo_radius=loo, loo=dp<=loo and dp<dh,
                     loo_scaled=dp<=loo*7/6 and dp<dh)
        require(route==item["routing"], "Gate discrepancy")
        donors = {}
        for s,model in enumerate(models):
            tag = str(s)
            arms = item["arms"][tag]
            for rollback,label in [(False,CANDIDATE), (True,"v3")]:
                actual = model.predict(*views,q,rollback=rollback)
                require(actual["scores"]==arms[label] and actual["command"]==arms[label]["choices"]["weighted"]
                        and actual["route"]==("matched_knn" if ok and not rollback else "v3"), "Raw endpoint")
            for name,source in ROUTES.items():
                target = item["mean"][tag] if source=="mean" else arms[source]
                require(arms[name]==(target if ok else arms["v3"]), "Wrong fallback")
            for name in ("loo","loo_scaled"):
                require(arms[name]==arms["matched_knn" if route[name] else "v3"], "LOO switch")
            for i,c in enumerate(COMMANDS):
                bank = keys[i].astype(np.float64)
                dist = np.array([sq(x,key) for x in bank])
                for name,count in (("matched_knn",30),("archive_knn",24),("reuse_forecast",30)):
                    w = weights(dist[:count])
                    ids = np.flatnonzero(w)
                    logged = item["donors"][tag][str(c)][name]
                    require(logged==[[int(k),w[k],dist[k]] for k in ids], "Donor identity")
                    if name!="reuse_forecast":
                        # Reconstruct the exact sum of rounded products with rationals.
                        from fractions import Fraction
                        arr = model.mem["values"][i,:count]
                        avg = np.array([float(sum(Fraction.from_float(float(w[k]*arr[k,b])) for k in ids))
                                        for b in range(4)])
                        dot = w @ arr
                        if not np.array_equal(dot.astype(np.float32), avg.astype(np.float32)):
                            gap = np.abs(dot.astype(np.float32).astype(float) - avg.astype(np.float32))
                            require(np.all(gap <= abs(np.spacing(avg.astype(np.float32)))),
                                    "Discrepancy greater than adjacent floats")
                            rounding.append(dict(scene=sid,seed=s,command=c,arm=name,
                                dot=dot.tolist(),exact_sum=avg.tolist(),float32_difference=gap.tolist()))
                        require(np.array_equal(avg.astype(np.float32),arms[name]["code"][i]), "Donor mean")
                    if name=="matched_knn":
                        donors["ids_"+str(c)] = " ".join(map(str,ids))
                        donors["practice_mass_"+str(c)] = float(w[24:].sum())
        data.append(dict(scene=sid, draw=j["block"]+1, regime=j["regime"], **route, **donors))
    store(REPORT/"rounding.json",dict(entries=rounding, vectors=3888,exact_rational_replay=True))
    table("support.csv",data)
    result = {}
    for name in REGIMES:
        g = [r for r in data if r["regime"]==name]
        result[name] = dict(starts=len(g), accepted=sum(x["accepted"] for x in g),
                            loo=sum(x["loo"] for x in g), loo_scaled=sum(x["loo_scaled"] for x in g),
                            practice_range=[min(x["practice"] for x in g),max(x["practice"] for x in g)])
    return dict(support=result, radius=RADIUS, loo_radius=loo, raw_score_vectors=2*len(data)*3,
                donor_sets=len(data)*3*3*3)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    spec = checked()
    verify(ROOT, read(OUT/"evaluated.json"))
    verify(ROOT, read(OUT/"measurements.json"))
    verify(OUT, read(OUT/"decisions.sha256.json"))
    with (REPORT/"sensors.csv").open() as f:
        sensors = list(csv.DictReader(f))
    require(len(sensors)==1944 and all(x["mode"]=="shared" and x["used_equal_start"]=="True"
            and float(x["tab_xyz_mm"])==0 for x in sensors), "Shared localization")
    report = dict(roles=split(spec), recovery=recovery(spec), times=chronology(),
                  static_max_m=physical(spec, OUT), cross_role_overlap=0, **routes(spec))
    report["pass"] = True
    store(REPORT/"integrity.json",report)
    print("Verified split, custody, shared localization, donor sets, routes, raw candidate and rollback")


if __name__=="__main__":
    main()
