"""A-only data projection, preregistration, and forecasts for all seven legal goals."""

import json
import time

import numpy as np
import torch
from training.revision_v21.pools import Lineage, allow_fit, verify_split
from training.revision_v22.contracts import ROOT, check, load, digest, hashes, serial
from training.revision_v225 import packets
from training.revision_v226 import provenance as prov
from training.revision_v226_camera.readout import sign, signed
from .protocol import (
    DIR,
    AUTH,
    PLAN,
    OUT,
    REPORT,
    PREFIX,
    GOALS,
    resets,
    registered,
    process,
    cache,
    source,
)
from .reissue import MODELS, verified
from .sense import unpack_prefix
from .forecast import NAMES, SEEDS
from .pickup import hand_arrays

LOCK = REPORT / "pickup-scope.json"
PRED = REPORT / "predicted-holds.json"
SHAPE = (3, len(NAMES), 42, 7, 8)


def binding():
    return hashes(
        [
            AUTH,
            PLAN,
            MODELS,
            PREFIX,
            *(DIR / (f + ".py") for f in ("pickup", "bridge", "forecast", "reader", "reissue")),
            *(
                ROOT / "training" / f
                for f in (
                    "revision_v22/archive.py",
                    "revision_v223/archive.py",
                    "revision_v225/packets.py",
                    "revision_v21/pools.py",
                )
            ),
        ]
    )


def group_code(labels):
    groups = sorted(set(labels))
    return bytes(groups.index(k) for k in labels)


def descriptors(raw, ix):
    key, goals, effects = unpack_prefix(raw)
    check(type(ix) is int and ix in range(7), "Missing observed intent")
    return key.tobytes() + goals[ix].tobytes() + effects[:, :, ix].tobytes()


def hand_blob(v):
    check(
        len(v) == 3 and all(x.dtype == torch.float32 and not x.requires_grad for x in v),
        "Not a hand packet",
    )
    body = b"".join(x.contiguous().numpy().tobytes() for x in v)
    hand_arrays(body, 1)
    return body


def prefix(row, records):
    meta = records[row["slot"]]
    buf = (OUT / "reset" / row["slot"] / "prefix.bin").read_bytes()
    check(meta["usable"] and digest(buf) == meta["prefix"], "Missing or changed prefix")
    unpack_prefix(buf)
    return buf


def inputs():
    roles = registered()
    old, hand = packets.archives()
    rows = roles["A_fit"]
    lines = [
        Lineage(*(r[k] for k in ("slot", "parent", "role", "started", "finished", "source")))
        for r in rows
    ]
    allow_fit(lines, "A_fit")
    allow_fit(old, "A_fit")
    verify_split(old + lines)
    check(
        len(old) == 42 and not {r.parent for r in old} & {r.parent for r in lines},
        "Dictionary collision",
    )
    _, records = resets()
    archived = b"".join(hand_blob(v) for v in hand)
    new = []
    features = []
    successes = []
    meta = []
    for r in rows:
        folder = source(r, ("command.json", "outcome.json"))
        cmd = load(folder / "command.json")
        record = load(folder / "outcome.json")
        check(
            cmd["source"] == record["source"] == "actor"
            and not record["assistance"]
            and record["role"] == "A_fit",
            "Non-actor pickup",
        )
        path = prov.OUT / "packets/A_fit" / (r["slot"] + ".pt")
        check(digest(path) == r["sha"], "Changed source")
        x = packets.read(path)
        ix = GOALS.index(cmd["goal"])
        check(
            x["chosen"] == ix and x["survived"] == record["arrived"],
            "Mismatched command or survival",
        )
        check(
            x["survived"] and record["status"] == "pickup_only",
            "Transport needs separate assessment",
        )
        feat = descriptors(prefix(r, records), ix)
        held = hand_blob(x["hand"])
        new.append(held)
        features.append(feat)
        successes.append(int(x["survived"]))
        meta.append(dict(slot=r["slot"], observed=ix, hand=digest(held), inputs=digest(feat)))
    check(
        all(
            sorted(m["observed"] for m, l in zip(meta, lines) if l.parent == p) == list(range(7))
            for p in {l.parent for l in lines}
        ),
        "Unbalanced pickup support",
    )
    chunks = [
        archived,
        group_code([r.parent for r in old]),
        b"".join(new),
        group_code([r.parent for r in lines]),
        b"".join(features),
        bytes(successes),
    ]
    evaluation = b"".join(prefix(r, records) for r in roles["route_fit"])
    return (
        chunks,
        evaluation,
        dict(
            assigned=len(rows),
            survived=sum(successes),
            A=meta,
            packet_sha=[digest(x) for x in chunks],
            query_sha=digest(evaluation),
            basis=[r.slot for r in old],
            schedule=[r["slot"] for r in roles["route_fit"]],
        ),
    )


def forecast_fold(k, parts, menu, model, replay):
    location = REPORT / f"pickup-fit-{k}.json"
    hand = (OUT / f"hand-{k}.bin").read_bytes()
    check(digest(hand) == model["hand"], "Unbound transform")
    body = [hand, *parts]
    with process("pickup") as link:
        check(link.recv_bytes(5) == b"READY", "A denied")
        for x in body:
            link.send_bytes(x)
        check(link.poll(180), "A timed out")
        note = json.loads(link.recv_bytes(100000))
        check(
            note["inputs"] == list(map(digest, body))
            and [x["seed"] for x in note["seeds"]] == list(SEEDS),
            "Changed A inputs",
        )
        row = dict(scope=digest(LOCK), fold=k, reader=model["hand"], trace=note)
        if not replay:
            sign(location, dict(stamp=time.time_ns(), **row))
        lock = signed(location)
        check(lock.pop("stamp") > signed(LOCK)["stamp"] and lock == row, "Uncommitted A fit")
        link.send_bytes(menu)
        packet = link.recv_bytes(32 + 4 * int(np.prod(SHAPE)))
        check(
            packet[:32].hex() == digest(menu) and len(packet) == 32 + 4 * np.prod(SHAPE),
            "Test projection",
        )
    check(np.isfinite(np.frombuffer(packet[32:], "<f4")).all(), "Nonfinite estimates")
    path = OUT / f"holds-{k}.bin"
    print(
        "Fold",
        k,
        "basis parents",
        note["basis"]["parents"],
        "target counts",
        note["cells"],
        flush=True,
    )
    return dict(fit=digest(location), forecast=cache(path, packet[32:]))


def run(replay=False):
    models = verified()
    parts, menu, manifest = inputs()
    scope = dict(files=binding(), partition=manifest, variants=list(NAMES), budget=load(PLAN)["A"])
    if not replay:
        sign(LOCK, dict(stamp=time.time_ns(), **scope))
    data = signed(LOCK)
    check(
        data.pop("stamp") > max(signed(PREFIX)["stamp"], signed(MODELS)["stamp"]) and data == scope,
        "Changed A authority",
    )
    forecasts = [forecast_fold(k, parts, menu, m, replay) for k, m in enumerate(models)]
    if not replay:
        sign(PRED, dict(scope=digest(LOCK), forecasts=forecasts, stamp=time.time_ns()))
    check(signed(PRED)["forecasts"] == forecasts, "Conditional predictions differ")


def predictions(k):
    record = signed(PRED)
    path = REPORT / f"pickup-fit-{k}.json"
    note = signed(path)
    raw = (OUT / f"holds-{k}.bin").read_bytes()
    check(
        record["scope"] == digest(LOCK) == note["scope"]
        and signed(LOCK)["files"] == binding()
        and record["forecasts"][k] == dict(fit=digest(path), forecast=digest(raw))
        and record["stamp"] > note["stamp"] > signed(LOCK)["stamp"],
        "Detached pickup forecast",
    )
    return note["trace"], np.frombuffer(raw, "<f4").astype(float).reshape(SHAPE)


if __name__ == "__main__":
    run()
