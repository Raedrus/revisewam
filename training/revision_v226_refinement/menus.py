"""Query frozen placement heads on actual training representatives, without access to route outcomes."""

import numpy as np
from training.revision_v22.contracts import check, digest, hashes, serial
from training.revision_v226_camera.readout import signed
from training.revision_v226_release.model import ARMS as OLD_HEADS
from training.revision_v226_transfer import before, bridge, stable, reissue, protocol as old
from training.revision_v226_transfer.forecast import NAMES
from training.revision_v226_transfer.response import CELL_Q, POINT_Q
from . import study
from .conditional import ARMS

HEADS = ("bilinear", "neural")
MASS = ("combined", "command")
HEADS_I = [OLD_HEADS.index(x) for x in HEADS]
MASS_I = [NAMES.index(x) for x in MASS]
LOCK = study.REPORT / "response-scope.json"
RESULT = study.REPORT / "choices.json"


def inputs():
    return hashes(
        [
            study.HERE / "menus.py",
            study.FIT,
            before.DECISIONS,
            stable.FILE,
            old.DIR / "response.py",
            old.DIR / "stable.py",
            old.DIR / "before.py",
        ]
    )


def run_head(k, m, images, representatives, points):
    # The inherited service receives only station sensors and grip codes. Its separate
    # point-prediction output must exactly reproduce the previously signed controls.
    c = np.asarray(representatives, "<f8").tobytes()
    check(len(c) == 128, "Need one real four-vector per group")
    with old.process("response") as pipe:
        before.connect(pipe, m, k, b"B")
        for v in (images, c, points):
            pipe.send_bytes(v)
        check(pipe.recv_bytes(64).decode() == digest(images + c + points), "Different grips")
        raw = pipe.recv_bytes(8 * int(np.prod(CELL_Q)))
        point = pipe.recv_bytes(8 * int(np.prod(POINT_Q)))
    return raw, point


def evaluate(k, m, images, previous):
    info, _ = study.get(k)
    prior, holds = bridge.predictions(k)
    check(prior["basis"] == info["original"], "Changed parent dictionary")
    points = holds[..., 4:].astype("<f8").tobytes()
    reps = np.array(info["representatives"])
    result = []
    for sub in range(2):
        q, point = run_head(k, m, images, reps[:, sub], points)
        check(digest(point) == previous["q"][k][1], "Frozen point forecast drift")
        result.append(old.cache(study.OUT / f"Q-{k}-{sub}.bin", q))
    return result


def fold(k, source, prior):
    info, r = study.get(k)
    note, h = bridge.predictions(k)
    support = np.array(info["valid"])
    current = []
    for s, expected in enumerate(source):
        raw = (study.OUT / f"Q-{k}-{s}.bin").read_bytes()
        check(expected == digest(raw), "Q changed")
        current.append(np.frombuffer(raw, "<f8").reshape(CELL_Q))
    q = np.stack(current, -2)
    coarse, _ = before.scope_arrays(k, prior["q"][k])
    check(q.shape == (*CELL_Q[:-1], 2, 2) and ((q > 0) & (q < 1)).all(), "Unusable payoff")
    for g in range(4):
        if not support[g, 1]:
            check(
                np.array_equal(q[:, :, :, g, 0], coarse[:, :, :, g])
                and np.array_equal(q[:, :, :, g, 1], coarse[:, :, :, g]),
                "Unsplit group changed",
            )
    for name in ("constant", "station"):
        x = q[OLD_HEADS.index(name)]
        check(np.ptp(x, axis=(2, 3)).max() == 0.0, "Action reached disconnected control")
    # p [coarse source,seed,observation,argument,group]
    # r [seed,variant,observation,argument,group,child]
    # q [head,seed,observation,group,child]
    return (
        h[:, MASS_I, :, :, :4].transpose(1, 0, 2, 3, 4),
        r,
        q[HEADS_I].prod(-1),
        coarse[HEADS_I].prod(-1),
        support,
        note["transport"],
    )


def combine(p, r, q):
    # Collapse over child first and the unchanged group mass second.
    sub = stable.expected(r[None], q[:, :, None, :, None, :, :])
    return stable.expected(p[None, :, :, None], sub[:, None])


def build(roots, previous):
    old_scores = stable.scores(previous)
    parent_stable = digest(old_scores.tobytes())
    check(parent_stable == old.load(stable.FILE)["corrected_sha"], "Original comparison drift")
    parts = []
    baseline = []
    mass_keys = []
    transport = []
    for k, row in enumerate(roots):
        p, r, q, q0, _, s = fold(k, row, previous)
        mass_keys.append(digest(p.tobytes()))
        value = combine(p, r, q)
        unmodified = combine(p, r, np.repeat(q0[..., None], 2, axis=-1))
        check(
            np.ptp(unmodified, axis=3).max() == 0.0, "Spurious weight effect with identical payoffs"
        )
        check(mass_keys[-1] == digest(p.tobytes()), "Mutated coarse probabilities")
        parts.append(value)
        baseline.append(unmodified[:, :, :, 0])
        transport.append(s)
    check(len(parts) == 4 and len(set(transport)) == 1, "Model support changed")
    # Validation also checks the intervening reset projections and original model signatures.
    actual = np.stack(parts)
    score = actual.mean((0, 3)) * transport[0]
    prev = np.stack(baseline).mean((0, 3)) * transport[0]
    check(score.shape == (2, 2, len(ARMS), 42, 7) and (score > 0).all(), "Missing menu")
    expected = old_scores[0, HEADS_I][:, MASS_I]
    check(
        np.allclose(prev, expected, rtol=0, atol=1e-14)
        and np.array_equal(prev.argmax(-1), expected.argmax(-1)),
        "Unreproduced original",
    )
    return dict(
        scores=score.tolist(),
        selected=score.argmax(-1).tolist(),
        baseline=expected.tolist(),
        point=old_scores[1, HEADS_I][:, MASS_I].tolist(),
        coarse_sha=mass_keys,
        variants=list(ARMS),
        heads=list(HEADS),
        coarse_modes=list(MASS),
        survival=transport[0],
        parent_mean_error=float(np.abs(prev - expected).max()),
        per_member_sha=digest(actual.tobytes()),
    )


def run(again=False):
    previous = before.verify_decisions()
    members = reissue.verified()
    _, lookup = old.resets()
    rows = old.registered()["route_fit"]
    images = b"".join(before.station(r, lookup) for r in rows)
    check(digest(images) == signed(before.LOCK)["sensor_sha"], "Different station crop")
    start = study.commit(
        LOCK,
        dict(files=inputs(), station=digest(images), slots=[r["slot"] for r in rows]),
        again,
        signed(study.FIT)["stamp"],
    )
    roots = [evaluate(k, m, images, previous) for k, m in enumerate(members)]
    end = study.commit(
        RESULT, dict(scope=digest(LOCK), responses=roots, menu=build(roots, previous)), again, start
    )
    check(end - start < 45 * 60 * 10**9, "Deadline exceeded")
    print("Locked all conditional menus", digest(RESULT), flush=True)


def verify():
    previous = before.verify_decisions()
    result = signed(RESULT)
    check(
        signed(LOCK)["files"] == inputs()
        and signed(study.FIT)["stamp"] < signed(LOCK)["stamp"] < result["stamp"]
        and result["scope"] == digest(LOCK)
        and result["menu"] == build(result["responses"], previous),
        "Uncommitted menus",
    )
    return result, previous


if __name__ == "__main__":
    run()
