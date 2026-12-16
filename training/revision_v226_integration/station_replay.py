"""Read-only fit-role path. No B outcomes, command labels, actor events or post-action sensors."""

from copy import deepcopy
from dataclasses import replace
import io
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import check, digest, serial, load
from training.revision_v2.features import dino
from training.revision_v21.views import Views21, fixture_batch
from training.revision_v21.relabel import fingerprint
from training.revision_v226.provenance import OUT, PRIOR
from training.revision_v226.reset import load_frozen
from . import scope
from .fixture import convert

MODES = ("legacy", "content", "refreshed", "locked")


def index(role):
    check(role in ("route_fit", "B_old_fit"), "Assessment access denied")
    approved = scope.register_history()["practice"][role]
    path = PRIOR / f"index-{role}.json"
    check(digest(path) == approved["manifest"], "Unsealed role")
    rows = load(path)["rows"]
    check(len(rows) == approved["records"] and all(r["role"] == role for r in rows), "Changed role")
    return rows


def source(row, name):
    check(
        name in ("start-workspace.png", "start-wrist.png", "motion.npz")
        and (
            row["role"] == "route_fit"
            or (row["role"] == "B_old_fit" and name == "start-workspace.png")
        ),
        "Wrong role or sensor",
    )
    path = OUT / "practice" / row["slot"]
    check(digest(path / "seal.json") == row["source"], "Different source")
    blob = (path / name).read_bytes()
    check(digest(blob) == load(path / "seal.json")[name], "Different observation")
    if name == "motion.npz":
        with np.load(io.BytesIO(blob), allow_pickle=False) as m:
            return m["initial"].copy(), m["rest"].copy()
    image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    check(image is not None and image.shape == (960, 1280, 3), "Invalid capture")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def inputs(row):
    """The recorder projects the uncompressed public fixture plane before inference."""
    rgb = source(row, "start-workspace.png")
    v = Views21.observe(rgb, np.zeros_like(rgb))
    return (v, replace(v, nest=(v.nest.astype(np.int16) + 4).clip(0, 255).astype(np.uint8)))


def paired(models):
    result = []
    for grasp, head in models:
        alt = deepcopy(head)
        alt.core = convert(head.core)
        result.append((grasp, head, alt))
    return result


def slots(head, raw):
    x, tok = raw
    return head.core.fixture.observe((x - head.background) * 4.0, tok - head.reference)


def tensor_response(head, codes, encoded):
    v = tuple(x.expand(len(codes), *x.shape[1:]) for x in encoded)
    logits, _ = head.query(codes, v)
    check(logits.shape == (len(codes), 2) and torch.isfinite(logits).all(), "Invalid release")
    return logits.sigmoid()


def evaluate(group, first, other):
    rows = {name: [] for name in MODES}
    key_delta = []
    for grasp, parent, proposed in group:
        frames = [slots(proposed, v) for v in (first, other)]
        key_delta.append(float((frames[1].address - frames[0].address).square().mean().sqrt()))
        for mode in MODES:
            if mode == "legacy":
                enc = [parent.fixture(*v) for v in (first, other)]
                head = parent
            else:
                enc = [f.read(frames[0], mode=mode) for f in frames]
                head = proposed
                if mode == "locked":
                    check(torch.equal(enc[0][0][..., :32], enc[1][0][..., :32]), "Changed binding")
            a, b = [tensor_response(head, grasp.centres, x) for x in enc]
            rows[mode].append(torch.stack((a, b)))
    # Keep seed identity and all four hold representatives. No action or grade is required.
    out = {name: torch.stack(arr) for name, arr in rows.items()}
    check(
        torch.equal(out["locked"][:, 0], out["refreshed"][:, 0]),
        "Original address depends on future",
    )
    return out, key_delta


def summarize(t):
    check(t.ndim == 5 and t.shape[1:] == (3, 2, 4, 2), "Missing hold or member")
    v = t.double().prod(-1)
    raw = (v[:, :, 0] - v[:, :, 1]).abs()
    return dict(
        mean_abs=float(raw.mean()),
        maximum=float(raw.max()),
        per_seed=raw.mean((0, 2)).tolist(),
        median_view_max=float(raw.amax((1, 2)).quantile(0.5)),
        mean_nominal_hold_span=float((v[:, :, 0].amax(-1) - v[:, :, 0].amin(-1)).mean()),
        predictions=digest(t.contiguous().numpy().tobytes()),
    )


@torch.inference_mode()
def audit():
    rows = index("B_old_fit")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net = dino()
    models = paired(load_frozen())

    def seals():
        return [[fingerprint(m) for m in group] for group in models]

    before = seals()
    records = []
    values = {name: [] for name in MODES}
    for row in rows:
        pair = inputs(row)
        data = [tuple(t.cpu() for t in fixture_batch(net, [frame])) for frame in pair]
        response, change = evaluate(models, *data)
        records.append(
            dict(
                pixel=digest(pair[0].nest.tobytes()),
                key_rms=change,
                factors={k: x.tolist() for k, x in response.items()},
            )
        )
        for name, v in response.items():
            values[name].append(v)
    check(seals() == before, "Model changed during audit")
    return dict(
        scope="Historical B_old_fit input sensitivity, no labels. Converted paths have zero additional fits.",
        assigned=len(rows),
        parents=len({x["parent"] for x in rows}),
        seals=before,
        exposure="One frame with a +4/255 clipped brightness intervention on the rectified RGB image.",
        freeze="Fresh and locked keys coincide on the initial observation. No tracked part identity is claimed.",
        seating=False,
        physical_starts=0,
        model_selection=False,
        comparisons={k: summarize(torch.stack(v)) for k, v in values.items()},
        rows=records,
    )
