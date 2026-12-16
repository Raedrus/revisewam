"""One-use host locks. Training and evaluation roles have disjoint measured inputs."""

import time, random
import numpy as np
from training.revision_v22.contracts import ROOT, check, digest, load, hashes, serial
from training.revision_v226_camera.readout import signed, sign
from training.revision_v226_transfer import protocol as old, reissue
from training.revision_v226_refinement import study as previous
from training.revision_v226_support import before as parent
from . import registration as reg, lineage, inputs, learn, visual as vis, codec, port

ROOT_P = reg.REPORT
FIT = ROOT_P / "fit-scope.json"
STARTS = ROOT_P / "practice-starts.json"
HANDS = ROOT_P / "practice-hands.json"
PACKETS = ROOT_P / "optimizer-inputs.json"
BANK = ROOT_P / "trained.json"
DIETS = ("free", "balanced")
SPEC = ROOT / "plans/revision-v226-redesign-readout.json"


def sources():
    return hashes(
        [
            reg.PLAN,
            reg.SIGN,
            reg.REG,
            reg.previous.MANIFEST,
            SPEC,
            ROOT / "plans/revision-v226-redesign-shadow.json",
            reissue.MODELS,
            old.PREFIX,
            previous.FIT,
            parent.SCOPE,
            *(
                reg.DIR / (name + ".py")
                for name in (
                    "__init__",
                    "registration",
                    "capture",
                    "lineage",
                    "inputs",
                    "camera",
                    "visual",
                    "learn",
                    "worker",
                    "codec",
                    "port",
                    "protocol",
                    "evaluate",
                    "metrics",
                    "motors",
                    "shadow",
                    "response",
                    "run",
                )
            ),
            *(
                old.DIR / (name + ".py")
                for name in ("forecast", "pickup", "reader", "sense", "protocol")
            ),
            ROOT / "training/revision_v226/prediction.py",
            ROOT / "training/revision_v226/boundary.py",
            ROOT / "training/revision_v2/features.py",
            ROOT / "training/revision_v226_release/model.py",
            ROOT / "training/revision_v226_release/worker.py",
        ]
    )


def write(path, body, after, replay):
    if not replay:
        sign(path, dict(body, stamp=time.time_ns()))
    saved = signed(path)
    t = saved.pop("stamp")
    check(after < t and serial(body) == serial(saved), "Commitment drift " + path.name)
    return t


def design():
    return dict(
        files=sources(),
        panel=reg.config()["panel_mm"],
        seeds=list(learn.SEEDS),
        arms=list(vis.ARMS),
        discrete=list(vis.ARMS[:8]),
        diets=list(DIETS),
        reader=[m["hand"] for m in reissue.verified()],
        dictionary=digest(inputs.dictionary().tobytes()),
        sensor=old.resets()[0]["engine"],
        parent=parent.verified()["scope"]["model"],
        latent=4,
        size=codec.SIZE,
    )


def register():
    reg.previous.validate()
    check(
        not FIT.exists() and not reg.LOCK.exists() and not PACKETS.exists(),
        "Registration must precede evidence use",
    )
    write(FIT, design(), load(reg.SIGN)["created"], False)


def bound():
    proof = signed(FIT)
    check(
        proof.pop("stamp") > load(reg.SIGN)["created"] and proof == design(),
        "Changed learning authority",
    )


def slots(role):
    bound()
    check(signed(FIT)["stamp"] < signed(lineage.LINE)["stamp"], "Changed study chronology")
    if role == lineage.TEST:
        require_training()
    return lineage.opened(role)


def practice(replay=False):
    rows, book = slots(lineage.FIT)
    batch = []
    with inputs.sensor() as link:
        for i, r in enumerate(rows):
            batch.append(inputs.projection(r, lineage.FIT, book, link))
            if (i + 1) % 14 == 0:
                print("Practice starts", i + 1, flush=True)
    begin = write(
        STARTS,
        dict(scope=digest(FIT), population=digest(lineage.LINE), records=batch),
        signed(lineage.LINE)["stamp"],
        replay,
    )
    net = inputs.dino()
    models = inputs.readers()
    outcomes = [inputs.outcome(r, k, book, net, models) for r, k in zip(rows, batch, strict=True)]
    write(HANDS, dict(starts=digest(STARTS), records=outcomes), begin, replay)
    print(
        "Practice hand outcomes", len(outcomes), sum(x["available"] for x in outcomes), flush=True
    )


def complete(rows, observations):
    check(
        len(rows) == len(observations) == 84
        and all(
            r["role"] == lineage.FIT
            and r["layout"] == "tray"
            and r["slot"] == o["slot"]
            and o["index"] == old.GOALS.index(r["goal"])
            for r, o in zip(rows, observations, strict=True)
        ),
        "Mixed practice role",
    )
    ids = {(r["ordinal"], tuple(r["goal"]), r["take"]): i for i, r in enumerate(rows)}
    check(len(ids) == len(rows), "Duplicated trial")
    cohorts = []
    for family in range(4):
        for j, goal in enumerate(old.GOALS):
            ix = [ids[family, tuple(goal), take] for take in ("F0", "F1", "S")]
            keep = all(observations[i]["available"] for i in ix)
            cohorts.append(dict(owner=family, goal=j, indices=ix, eligible=keep))
    return cohorts


def assign(cohorts, diet):
    check(diet in DIETS, "Unknown mixture")
    # Identical anonymous permutation and pair orientations in both arms.
    rng = random.Random(226091)
    order = [c for c in cohorts if c["eligible"]]
    rng.shuffle(order)
    members = []
    for c in order:
        i, j, k = c["indices"]
        pair = [i, j if diet == "free" else k]
        rng.shuffle(pair)
        members.extend(pair)
    return members


def packages():
    rows, _ = slots(lineage.FIT)
    pre = signed(STARTS)
    post = signed(HANDS)
    check(
        pre["population"] == digest(lineage.LINE)
        and pre["scope"] == digest(FIT)
        and post["starts"] == digest(STARTS)
        and signed(lineage.LINE)["stamp"] < pre["stamp"] < post["stamp"]
        and len(pre["records"]) == 84,
        "Unbound practice",
    )
    observations = post["records"]
    cohorts = complete(rows, observations)
    support = inputs.dictionary()
    for diet in DIETS:
        ix = assign(cohorts, diet)
        features = []
        for i in ix:
            raw = inputs.prefix(rows[i], pre["records"][i])
            features.append(inputs.decode(raw)[observations[i]["index"]])
        x = np.stack(features)
        y = np.asarray([observations[i]["code"] for i in ix], "<f8")
        owners = np.asarray([rows[i]["ordinal"] for i in ix], np.uint8)
        learn.validate(x, y, owners, support)
        parts = [x.tobytes(), y.tobytes(), owners.tobytes(), support.tobytes()]
        yield diet, dict(
            indices=ix, sha=list(map(digest, parts)), size=len(ix), triplets=cohorts
        ), parts


def path(diet):
    check(diet in DIETS, "No such arm")
    return reg.OUT / (diet + ".weights")


def train(replay=False):
    data = list(packages())
    a, b = [set(t["indices"]) for _, t, _ in data]
    check(len(a) == len(b) == 2 * len(a & b), "Incomparable training exposures")
    start = write(
        PACKETS,
        dict(roles=digest(HANDS), scope=digest(FIT), cohorts={d: t for d, t, _ in data}),
        signed(HANDS)["stamp"],
        replay,
    )
    candidates = {}
    for d, t, parts in data:
        proof, raw = port.train(parts)
        check(proof["size"] == t["size"] and proof["inputs"] == t["sha"], "Wrong practice data")
        old.cache(path(d), raw)
        candidates[d] = proof
        print("Verified frozen forecast", d, t["size"], proof["sha"], flush=True)
    end = write(BANK, dict(inputs=digest(PACKETS), models=candidates), start, replay)
    check(end - start <= load(reg.PLAN)["resources"]["fit_seconds"] * 10**9, "Fit over budget")


def require_training():
    b = signed(BANK)
    p = signed(PACKETS)
    check(
        b["inputs"] == digest(PACKETS)
        and p["roles"] == digest(HANDS)
        and p["scope"] == digest(FIT)
        and signed(HANDS)["stamp"] < p["stamp"] < b["stamp"]
        and set(b["models"]) == set(DIETS),
        "Unsealed predictors",
    )
    for diet in DIETS:
        t = b["models"][diet]
        check(
            t["inputs"] == p["cohorts"][diet]["sha"]
            and t["sha"] == digest(path(diet))
            and path(diet).stat().st_size == codec.SIZE
            and len(t["trace"]) == 4
            and all([s["seed"] for s in f["seeds"]] == list(learn.SEEDS) for f in t["trace"]),
            "Changed weights",
        )
    return b
