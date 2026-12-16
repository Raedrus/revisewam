"""Offline observer. Initial observations only. Complete menus, never dispatch to the actor."""

from contextlib import ExitStack
import numpy as np
from training.revision_v22.contracts import check, digest, load, verify
from training.revision_v226_camera.readout import signed
from training.revision_v226_support import before, sources
from training.revision_v226_redesign import inputs, protocol as fixed, port, metrics, shadow
from training.revision_v226_transfer import protocol as old
from training.revision_v225.sensors import fixture
from training.revision_v2.replay import camera
from . import registration as reg, lineage, protocol as host

START = reg.REPORT / "starts.json"
FORECAST = reg.REPORT / "forecasts.json"
RANK = reg.REPORT / "rankings.json"
GRIPS = reg.REPORT / "grips.f64"
SHAPE = (2, 7, 4, 3, 18, 4)
NAMES = metrics.NAMES


def starts(rows, b, replay=False):
    proof = signed(lineage.LINE)
    records = []
    with inputs.sensor() as pipe:
        for i, r in enumerate(rows):
            folder = lineage.recorded(r)
            key = None
            prefix = b""
            if b.sources[r["slot"]].state == "complete":
                seal = load(folder / "seal.json")
                verify(
                    folder,
                    {k: seal[k] for k in ("start-workspace.png", "start-wrist.png", "motion.npz")},
                )
                obs = sources.initial(folder)
                key = obs.key()
                prefix = inputs.projected(obs, pipe)
            records.append(
                dict(
                    slot=r["slot"],
                    source=b.sources[r["slot"]].payload,
                    observation=key,
                    usable=bool(prefix),
                    prefix=old.cache(reg.OUT / "prefix" / r["slot"], prefix),
                )
            )
            if (i + 1) % 14 == 0:
                print("Initial observations", i + 1, flush=True)
    host.write(
        START,
        dict(scope=digest(host.SCOPE), lineage=digest(lineage.LINE), records=records),
        proof["stamp"],
        replay,
    )


def predict(rows, b, replay=False):
    pre = signed(START)
    check(
        pre["scope"] == digest(host.SCOPE) and pre["lineage"] == digest(lineage.LINE),
        "Unregistered prefixes",
    )
    means = metrics.means()
    data = []
    records = []
    with ExitStack() as stack:
        predictors = [
            stack.enter_context(port.predictor(fixed.path(d).read_bytes())) for d in fixed.DIETS
        ]
        legacy = stack.enter_context(before.worker(tuple(before.payloads())))
        for r, meta in zip(rows, pre["records"], strict=True):
            raw = (reg.OUT / "prefix" / r["slot"]).read_bytes()
            check(
                meta["source"] == b.sources[r["slot"]].payload
                and r["slot"] == meta["slot"]
                and digest(raw) == meta["prefix"]
                and bool(raw) == meta["usable"],
                "Different observation",
            )
            if not raw:
                records.append(dict(slot=r["slot"], usable=False))
                continue
            x = inputs.decode(raw)
            code, prob = map(np.stack, zip(*(port.query(p, x) for p in predictors), strict=True))
            frozen = before.get(legacy, raw[8:]).transpose(3, 0, 1, 2, 4)
            hands = np.stack(
                [metrics.append_controls(code[:, j], means[:, j], frozen[j]) for j in range(7)],
                axis=1,
            )
            check(
                hands.shape == SHAPE
                and np.isfinite(hands).all()
                and np.allclose(prob.sum(-1), 1, atol=1e-6, rtol=0),
                "Invalid grip prediction",
            )
            goals = old.unpack_prefix(raw[8:])[1]
            records.append(
                dict(
                    slot=r["slot"],
                    usable=True,
                    goals=[v.tobytes().hex() for v in goals],
                    position=len(data),
                    input=digest(x.tobytes()),
                    packet=digest(hands.astype("<f8").tobytes()),
                )
            )
            data.append(hands)
    array = np.stack(data).astype("<f8")
    check(not np.ptp(array[..., [0, 13, 14], :], axis=0).any(), "Command forecast saw scene")
    h = old.cache(GRIPS, array.tobytes())
    host.write(
        FORECAST,
        dict(
            starts=digest(START),
            sha=h,
            records=records,
            shape=list(array.shape),
            arms=list(NAMES),
            training=list(fixed.DIETS),
            parent=digest(fixed.BANK),
        ),
        pre["stamp"],
        replay,
    )
    print("All argument forecasts", len(data), h, flush=True)


def frozen(rows):
    meta = signed(FORECAST)
    check(
        meta["starts"] == digest(START)
        and meta["sha"] == digest(GRIPS)
        and meta["parent"] == digest(fixed.BANK)
        and meta["arms"] == list(NAMES)
        and meta["training"] == list(fixed.DIETS),
        "Different grip forecast",
    )
    data = np.fromfile(GRIPS, dtype="<f8").reshape(-1, *SHAPE)
    check(list(data.shape) == meta["shape"] and np.isfinite(data).all(), "Corrupt forecasts")
    k = 0
    for r, entry in zip(rows, meta["records"], strict=True):
        check(r["slot"] == entry["slot"], "Wrong slot")
        if entry["usable"]:
            check(
                k == entry["position"]
                and digest(data[k].tobytes()) == entry["packet"]
                and len(set(entry["goals"])) == len(entry["goals"]) == 7,
                "Changed menu",
            )
            k += 1
    check(k == len(data), "Unmapped rows")
    return meta, data


def rank(rows, b, replay=False):
    proof, grips = frozen(rows)
    net = inputs.dino()
    results = []
    with shadow.service() as pipe:
        for r, entry in zip(rows, proof["records"], strict=True):
            answer = dict(slot=r["slot"], usable=entry["usable"])
            if entry["usable"]:
                folder = lineage.recorded(r)
                frame = folder / "start-workspace.png"
                check(
                    digest(frame) == load(folder / "seal.json")[frame.name],
                    "Station exposure drift",
                )
                view = b"".join(
                    x.contiguous().numpy().tobytes() for x in fixture(net, camera(frame))
                )
                scores = shadow.response(pipe, view, grips[entry["position"]])
                check(
                    np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all(),
                    "Invalid release ranks",
                )
                answer.update(
                    station=digest(view), scores=scores.tolist(), choices=scores.argmax(1).tolist()
                )
            results.append(answer)
    host.write(
        RANK,
        dict(forecasts=digest(FORECAST), records=results, execution=False, seat=False),
        proof["stamp"],
        replay,
    )
    print("Locked release menus", len(results), flush=True)
