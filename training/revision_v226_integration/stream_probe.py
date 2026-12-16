"""Shape, carry-over and chronology checks on the oldest eligible causal frames.

No robot task training. Mathematical fixture weights have no authority in
the reset controller. Only already locked forecasts flow into this probe.
"""

from pathlib import Path
import io
import torch

from training.revision_v22.contracts import digest, serial, check, PANEL
from training.revision_v22.archive import signature
from training.revision_v22.planning import describe, Ledger
from training.revision_v225 import port, models
from training.revision_v226.reset import PARENT
from training.revision_v226.journal import check_complete
from training.revision_v226.provenance import OUT
from .fixture import convert
from .scope import plan
from .belief import Stream, Action
from .learning import train, sample
from .station_replay import index


def frozen_codecs():
    lock, paths = port.production()
    check(lock == PARENT, "Unexpected inherited model")
    pairs = []
    for file in paths["weights"]:
        saved = torch.load(file, weights_only=True, map_location="cpu")
        encoder = models.frozen(models.Router, saved["router"]).belief.encoder
        head = models.frozen(models.Response, saved["response"]["both"])
        head.core = convert(head.core)
        pairs.append((encoder, head))
    return pairs


def projection(row):
    check(row["role"] == "route_fit", "Not a route prefix")
    f = OUT / "packets/route_fit" / (row["slot"] + ".pt")
    data = f.read_bytes()
    check(digest(data) == row["sha"], "Unpinned exposure")
    host = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
    check(tuple(host["ticks"][:4].tolist()) == (0, 3, 6, 9), "Missing prefix")
    # Narrow copy. Never hand a model the host dictionary or a view into its storage.
    return (
        host["visual"][:4].clone(),
        host["detail"][:4].clone(),
        host["body"][:4].clone(),
        tuple(x.clone() for x in host["station"]),
    )


def artificial():
    cfg = plan()["synthetic"]
    seed = cfg["seeds"][0]
    return train(cfg, seed, "plain", False, sample(cfg["train_parents"], seed + 10))[0]


@torch.inference_mode()
def check_series(model, codecs, packet, effects):
    visual, detail, body, station = packet
    description = describe(Ledger(1110).offers(PANEL)[:7], 1110, 1110, "cpu")[None]
    results = []
    for seed, (encoder, head) in enumerate(codecs):
        context = head.fixture(*(v[None] for v in station))[1]

        def at(i):
            x = encoder(
                visual[None, i : i + 1],
                detail[None, i : i + 1].permute(0, 1, 4, 2, 3).float() / 255.0,
                body[None, i : i + 1],
            )
            return Stream(x, context[:, None])

        prefix = [at(0)]
        s = model.observe(prefix[0])
        origin = s.hidden.clone()
        request = Action(description, effects[seed][None])
        forecasts = model.predict(s.last, s.context[:, 0], request)
        issued = signature(forecasts.successor, forecasts.branch, forecasts.duration)
        reverse = model.predict(
            s.last, s.context[:, 0], Action(description.flip(1), request.effects.flip(1))
        )
        check(
            all(
                torch.equal(getattr(reverse, name).flip(1), getattr(forecasts, name))
                for name in forecasts.__dataclass_fields__
            )
            and torch.equal(s.hidden, origin),
            "Sibling leakage",
        )
        for i in range(1, 4):
            prefix.append(at(i))
            s = model.observe(prefix[-1], s.hidden)
        full = model.observe(
            Stream(
                torch.cat([x.sensors for x in prefix], 1), torch.cat([x.station for x in prefix], 1)
            )
        )
        error = float((s.last - full.last).abs().max())
        check(error == 0.0 and torch.equal(s.hidden, full.hidden), "Different streaming update")
        results.append(dict(predictions=issued, end=signature(s.last), error=error))
    return results


def audit(base, reset):
    model = artificial()
    codecs = frozen_codecs()
    rows = index("route_fit")
    records = []
    for i, (row, r) in enumerate(zip(rows, reset["items"], strict=True)):
        log = Path(base) / f"{i:02d}.jsonl"
        chain = check_complete(log, reset["model"], digest(log.read_bytes().splitlines()[-1]))
        d = chain[0]["data"]
        check(
            digest(serial(d)) == r["decision"]
            and d["observation"] == r["observation"]
            and d["tick"] == d["exposure"] == 0,
            "Detached forecasts",
        )
        if r["chosen"] is None:
            records.append(dict(view=r["observation"], status="no supported reset"))
            continue
        effects = torch.tensor(
            [
                [a["forecast"]["members"][k]["predicted_effect"] for a in d["estimates"][:7]]
                for k in range(3)
            ]
        )
        results = check_series(model, codecs, projection(row), effects)
        records.append(dict(view=r["observation"], status="checked", seeds=results))
    checked = [x for x in records if x["status"] == "checked"]
    return dict(
        scope="Causal tensor plumbing only. Frozen task encoders and mathematical test predictor in shadow.",
        assigned=len(rows),
        checked=len(checked),
        decision_authority=False,
        physical_claim=False,
        robot_fits=0,
        max_error=max((r["error"] for x in checked for r in x["seeds"]), default=None),
        records=records,
    )
