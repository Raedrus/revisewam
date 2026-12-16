"""Restore frozen forecasts and sign all reset estimates before any measured grips are opened."""

from contextlib import contextmanager
from multiprocessing import Pipe
import os, subprocess, sys, time
import numpy as np
from training.revision_v22.contracts import ROOT, check, digest, hashes, serial, load
from training.revision_v22.controller import pack
from training.revision_v226_camera.readout import sign, signed
from training.revision_v226_transfer import bridge, protocol as old, assemble
from training.revision_v226_refinement import study, bundle
from . import predict, registration as reg, sources

SCOPE = reg.REPORT / "prediction-scope.json"
FILE = reg.REPORT / "forecasts.json"
OUTPUT = reg.OUT / "predictions"
SHAPE = predict.SHAPE


def payloads():
    for k, (proof, runtime, _, _, raw) in enumerate(bundle.payloads()):
        info, _ = study.get(k)
        meta = signed(bundle.FILE)["weights"][k]
        cfg = serial(
            dict(
                hashes=meta["models"],
                valid=info["valid"],
                codes=info["representatives"],
                centres=info["original"]["centres"],
            )
        )
        yield proof, runtime, cfg, raw


@contextmanager
def worker(packets):
    host, child = Pipe()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "training.revision_v226_support.predict",
            str(child.fileno()),
        ],
        pass_fds=(child.fileno(),),
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        cwd=ROOT,
    )
    child.close()
    try:
        check(host.poll(90) and host.recv_bytes(5) == b"READY", "Predictor unavailable")
        for packet in packets:
            for item in packet:
                host.send_bytes(item)
            check(host.recv_bytes(32).hex() == digest(b"".join(packet)), "Different predictor")
        yield host
    finally:
        try:
            host.send_bytes(b"")
        except (EOFError, BrokenPipeError, ConnectionResetError):
            pass
        host.close()
        try:
            rc = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    check(rc == 0, "Grip worker did not close")


def get(link, prefix):
    link.send_bytes(prefix)
    raw = link.recv_bytes(8 * int(np.prod(SHAPE)) + 32)
    check(raw[:32].hex() == digest(prefix), "Wrong prefix")
    return decode(raw[32:])


def decode(raw):
    y = np.frombuffer(raw, "<f8").reshape(SHAPE)
    check(np.isfinite(y).all(), "Corrupt forecasts")
    return y


def reproduce():
    # Only the old I-06 practice forecasts, never I-08 handoff observations.
    roles = old.registered()
    _, meta = old.resets()
    with worker(tuple(payloads())) as service:
        observed = np.stack([get(service, bridge.prefix(r, meta)) for r in roles["route_fit"]])
    errors = []
    for k in range(4):
        info, r = study.get(k)
        _, h = bridge.predictions(k)
        p = h[:, -1, ..., :4]
        p /= p.sum(-1, keepdims=True)
        mix = r[:, -1]
        mix /= mix.sum(-1, keepdims=True)
        ref = np.stack(
            [
                h[:, 0, ..., 4:],
                h[:, -1, ..., 4:],
                p @ np.array(info["original"]["centres"]),
                np.einsum("siag,siagk,gkd->siad", p, mix, info["representatives"]),
            ],
            axis=2,
        )
        delta = np.abs(observed[:, k] - ref.transpose(1, 0, 2, 3, 4)).max(axis=(0, 1, 3, 4))
        errors.append(delta.tolist())
    check(np.max(errors) <= 1e-5, f"Disagreement with frozen models {errors}")
    return errors


def keys():
    return hashes(
        [
            reg.PLAN,
            reg.SIGN,
            reg.REG,
            reg.previous.MANIFEST,
            old.PREFIX,
            assemble.BUNDLE,
            bundle.FILE,
            *(reg.DIR / k for k in ("predict.py", "before.py", "sources.py")),
            *(old.DIR / k for k in ("forecast.py", "export.py", "sense.py")),
            *(study.HERE / k for k in ("pack.py", "conditional.py")),
            ROOT / "training/revision_v226/prediction.py",
            ROOT / "training/revision_v226/boundary.py",
        ]
    )


def scope():
    return dict(
        files=keys(),
        engine=old.resets()[0]["engine"],
        model=[digest(b"".join(t)) for t in payloads()],
        arms=list(predict.NAMES),
        shape=list(SHAPE),
    )


def register():
    val = scope()
    err = reproduce()
    sign(SCOPE, dict(scope=val, errors=err, stamp=time.time_ns()))
    print("Registered", val["arms"], "max difference", np.max(err), flush=True)


def verified():
    cfg = signed(SCOPE)
    check(cfg["scope"] == scope() and np.max(cfg["errors"]) <= 1e-5, "Changed prediction stage")
    return cfg


def locked(rows):
    cfg = verified()
    result = signed(FILE)
    check(
        result["precedent"] == digest(sources.LINE)
        and result["scope"] == digest(SCOPE)
        and result["stamp"] > max(cfg["stamp"], signed(sources.LINE)["stamp"])
        and [x["slot"] for x in result["records"]] == [r["slot"] for r in rows],
        "Incomplete predictions",
    )
    out = []
    for item in result["records"]:
        raw = (OUTPUT / item["slot"]).read_bytes()
        check(digest(raw) == item["forecast"], "Prediction mutation")
        out.append(decode(raw) if raw else None)
    return result, out


def run(again=False):
    cfg = verified()
    rows, _ = sources.authorized(deep=True)
    records = []
    with old.process("sense", gpu=True) as sensor, worker(tuple(payloads())) as read:
        check(sensor.recv_bytes(64).decode() == cfg["scope"]["engine"], "Changed sensor projection")
        for i, r in enumerate(rows):
            o = sources.initial(reg.STORE / r["slot"])
            sensor.send_bytes(pack(o))
            answer = sensor.recv_bytes(32 + old.N * 4)
            image = sensor.recv_bytes(old.STATION * 4)
            check(answer[:32].hex() == o.key() and len(image) == old.STATION * 4, "Changed reset")
            # No station image, label, actual goal, parent or layout crosses into the grip readout.
            prefix = answer[32:]
            raw = b""
            if prefix:
                _, goals, _ = old.unpack_prefix(prefix)
                raw = get(read, prefix).tobytes()
            records.append(
                dict(
                    slot=r["slot"],
                    observation=o.key(),
                    prefix=digest(prefix),
                    goals=[goal.tobytes().hex() for goal in goals] if prefix else [],
                    forecast=old.cache(OUTPUT / r["slot"], raw),
                    known=bool(prefix),
                )
            )
            if (i + 1) % 14 == 0:
                print("Forecasted", i + 1, flush=True)
        sensor.send_bytes(b"")
    if not again:
        sign(
            FILE,
            dict(
                precedent=digest(sources.LINE),
                scope=digest(SCOPE),
                records=records,
                stamp=time.time_ns(),
            ),
        )
    result, values = locked(rows)
    check(result["records"] == records, "Prediction drift")
    available = [y for y in values if y is not None]
    if available:
        check(
            np.ptp(np.stack(available)[:, :, :, 0], axis=0).max() == 0.0,
            "Command forecaster is scene-dependent",
        )
    print("Locked", len(records), "usable", len(available), digest(FILE), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        register()
    else:
        run()
