"""Read the transfer hand only after sealing every model's complete seven-goal forecast."""

from contextlib import ExitStack
import numpy as np
from training.revision_v22.contracts import check, digest, serial, publish, load
from training.revision_v226_camera.readout import signed
from training.revision_v226_support import before as frozen
from training.revision_v226_transfer import protocol as old
from . import registration as reg, lineage, inputs, visual as vis, protocol as host, port

PRE = reg.REPORT / "test-starts.json"
PRED = reg.REPORT / "predictions.json"
POST = reg.REPORT / "test-hands.json"
CODES = reg.REPORT / "grips.f64"
LAWS = reg.REPORT / "probabilities.f64"
PRIOR = reg.REPORT / "frozen.f64"
Y_SHAPE = (2, 7, *vis.HISTORY)
Q_SHAPE = (2, 7, *vis.DISCRETE)
P_SHAPE = (7, 4, 3, 4, 4)


def extract(replay=False):
    rows, book = host.slots(lineage.TEST)
    parent = signed(host.BANK)
    records = []
    with inputs.sensor() as link:
        for i, r in enumerate(rows):
            records.append(inputs.projection(r, lineage.TEST, book, link))
            if (i + 1) % 14 == 0:
                print("Locked test observations", i + 1, flush=True)
    host.write(
        PRE,
        dict(parent=digest(host.BANK), role=digest(lineage.LINE), records=records),
        parent["stamp"],
        replay,
    )


def starts(rows):
    pre = signed(PRE)
    check(
        pre["parent"] == digest(host.BANK)
        and pre["role"] == digest(lineage.LINE)
        and pre["stamp"] > signed(host.BANK)["stamp"]
        and [r["slot"] for r in rows] == [r["slot"] for r in pre["records"]],
        "Wrong forecast population",
    )
    return pre


def infer(replay=False):
    rows, _ = host.slots(lineage.TEST)
    pre = starts(rows)
    out = []
    laws = []
    prior = []
    log = []
    # All models receive the identical reset projection and all arguments. No choice is sent.
    with ExitStack() as stack:
        pipes = [stack.enter_context(port.predictor(host.path(d).read_bytes())) for d in host.DIETS]
        original = stack.enter_context(frozen.worker(tuple(frozen.payloads())))
        for r, m in zip(rows, pre["records"], strict=True):
            raw = inputs.prefix(r, m)
            if not raw:
                log.append(dict(slot=r["slot"], usable=False))
                continue
            x = inputs.decode(raw)
            predictions, prob = map(
                np.stack, zip(*(port.query(pipe, x) for pipe in pipes), strict=True)
            )
            legacy = frozen.get(original, raw[8:]).transpose(3, 0, 1, 2, 4).copy()
            check(
                predictions.shape == Y_SHAPE and prob.shape == Q_SHAPE and legacy.shape == P_SHAPE,
                "Missing predictions",
            )
            goals = old.unpack_prefix(raw[8:])[1]
            log.append(
                dict(
                    slot=r["slot"],
                    usable=True,
                    position=len(out),
                    query=digest(x.tobytes()),
                    goals=[z.tobytes().hex() for z in goals],
                    forecast=digest(predictions.tobytes()),
                    probabilities=digest(prob.tobytes()),
                    frozen=digest(legacy.tobytes()),
                )
            )
            out.append(predictions)
            laws.append(prob)
            prior.append(legacy)
    check(
        len(out) > 0
        and np.ptp(np.stack(out)[..., 0, :], axis=0).max() == 0.0
        and np.ptp(np.stack(prior)[..., 0, :], axis=0).max() == 0.0,
        "Command-only predictions have a scene path",
    )
    payloads = [
        old.cache(path, np.stack(data).astype("<f8").tobytes())
        for data, path in ((out, CODES), (laws, LAWS), (prior, PRIOR))
    ]
    host.write(
        PRED,
        dict(
            starts=digest(PRE),
            bank=digest(host.BANK),
            entries=log,
            files=payloads,
            shapes=[list(s) for s in (Y_SHAPE, Q_SHAPE, P_SHAPE)],
            arms=list(vis.ARMS),
            diets=list(host.DIETS),
        ),
        pre["stamp"],
        replay,
    )
    print("All-member forecasts sealed", len(log), len(out), digest(PRED), flush=True)


def locked(rows):
    pre = starts(rows)
    p = signed(PRED)
    check(
        p["starts"] == digest(PRE)
        and p["bank"] == digest(host.BANK)
        and pre["stamp"] < p["stamp"]
        and p["files"] == list(map(digest, (CODES, LAWS, PRIOR)))
        and p["diets"] == list(host.DIETS)
        and p["arms"] == list(vis.ARMS),
        "Detached scores",
    )
    arrays = [
        np.fromfile(path, "<f8").reshape(-1, *shape)
        for path, shape in ((CODES, Y_SHAPE), (LAWS, Q_SHAPE), (PRIOR, P_SHAPE))
    ]
    check(
        all(np.isfinite(z).all() for z in arrays)
        and np.allclose(arrays[1].sum(-1), 1.0, atol=1e-6, rtol=0),
        "Invalid scores",
    )
    k = 0
    for m, v in zip(pre["records"], p["entries"], strict=True):
        check(m["slot"] == v["slot"] and m["usable"] == v["usable"], "Missing score")
        if not v["usable"]:
            continue
        check(
            k == v["position"]
            and len(set(v["goals"])) == 7
            and all(
                digest(z[k].tobytes()) == v[n]
                for z, n in zip(arrays, ("forecast", "probabilities", "frozen"), strict=True)
            ),
            "Wrong argument forecasts",
        )
        k += 1
    check(all(len(z) == k for z in arrays), "Surplus scores")
    return pre, p, arrays


def open_hands(replay=False):
    from . import shadow

    rows, b = host.slots(lineage.TEST)
    pre, p, _ = locked(rows)
    locked_shadow = signed(shadow.FILE)
    check(
        locked_shadow["forecasts"] == digest(PRED)
        and locked_shadow["authority"] == digest(shadow.SCOPE)
        and locked_shadow["stamp"] > p["stamp"]
        and not locked_shadow["execution"]
        and not locked_shadow["seat"],
        "Shadow must precede reveal",
    )
    net = inputs.dino()
    models = inputs.readers()
    entries = []
    for i, (r, meta, score) in enumerate(zip(rows, pre["records"], p["entries"], strict=True)):
        source = inputs.outcome(r, meta, b, net, models)
        if source["exact"]:
            check(score["goals"][source["index"]] == source["goal"], "Incompatible argument")
        entries.append(source)
        if (i + 1) % 28 == 0:
            print("Read actual grip", i + 1, flush=True)
    host.write(
        POST,
        dict(predictions=digest(PRED), shadow=digest(shadow.FILE), records=entries),
        locked_shadow["stamp"],
        replay,
    )


def observed(rows):
    calls = signed(POST)
    check(
        calls["predictions"] == digest(PRED)
        and calls["stamp"] > signed(PRED)["stamp"]
        and [t["slot"] for t in calls["records"]] == [r["slot"] for r in rows],
        "Early or substituted observations",
    )
    return calls["records"]
