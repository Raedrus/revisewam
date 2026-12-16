"""Post-hoc sensor substitution. Measured arrival codes are never fed to a reset decision."""

import numpy as np
import torch
from training.revision_v22.contracts import check, digest, load, publish
from training.revision_v226_camera.readout import signed
from training.revision_v226_release.model import ARMS
from .protocol import GOALS, OUT, REPORT, registered, resets
from . import before, after, events, bridge, reissue, reader, response, pairs, stable, score

FILE = REPORT / "representation.json"


def table(rows):
    # Hindsight upper bound uses only observed branch events. No order or lookup exported.
    groups = sorted(set((r["parent"], r["layout"]) for r in rows))
    wins = []
    for group in groups:
        actions = [r for r in rows if (r["parent"], r["layout"]) == group]
        check(
            sorted(GOALS.index(r["goal"]) for r in actions) == list(range(7))
            and all(r["joint"] is not None for r in actions),
            "Incomplete action coverage",
        )
        wins.append([next(int(r["joint"]) for r in actions if r["goal"] == a) for a in GOALS])
    a = np.asarray(wins)
    layouts = np.array([g[1] for g in groups])
    return dict(
        groups=len(groups),
        best_constant=int(a.sum(0).max()),
        best_layout=sum(int(a[layouts == k].sum(0).max()) for k in set(layouts)),
        envelope=int(a.max(1).sum()),
    )


def audit():
    torch.set_num_threads(1)
    rows = signed(events.TRUTH)["route"]
    indices = np.arange(len(rows))
    action = np.array([GOALS.index(r["goal"]) for r in rows])
    facts = after.locked()[1]
    calendar = before.verify_decisions()
    _, log = resets()
    raw = b"".join(before.station(r, log) for r in registered()["route_fit"])
    views = response.station_input(raw)
    grid = []
    swaps = []
    for k, model in enumerate(reissue.verified()):
        net = reader.restore(
            (OUT / f"hand-{k}.bin").read_bytes(),
            (OUT / f"response-{k}.bin").read_bytes(),
            model["state"],
        )
        station = net.station(views)
        h, laws = bridge.predictions(k)
        cells, point = before.scope_arrays(k, calendar["q"][k])
        centres = np.array(h["basis"]["centres"])
        scale = np.array(h["basis"]["scale"])
        actual, post, _ = facts[k]
        observed = actual[14:]
        assigned = (((observed[:, None] - centres[None]) / scale) ** 2).sum(-1).argmin(1)

        def query(z, seed):
            return response.readout(net, z.copy(), station, seed).prod(-1)

        full = np.stack([query(observed, m) for m in range(3)], axis=1)
        check(
            np.allclose(
                full,
                np.diagonal(post[:, :, 14:, 14:].prod(-1), axis1=-2, axis2=-1),
                rtol=0,
                atol=1e-12,
            ),
            "Factual mismatch",
        )
        quantized = np.stack([query(centres[assigned], m) for m in range(3)], axis=1)
        estimated = laws[:, -1][:, indices, action, :4]
        p = estimated / estimated.sum(-1, keepdims=True)
        mean = p @ centres
        nonlinear = np.stack([query(y, m) for m, y in enumerate(mean)], axis=1)
        forecast = stable.expected(p[None], cells.prod(-1))
        continuous = np.stack(
            [query(y, m) for m, y in enumerate(laws[:, -1][:, indices, action, 4:])], axis=1
        )
        check(
            np.allclose(
                continuous, point[:, :, -1][:, :, indices, action].prod(-1), rtol=0, atol=1e-12
            ),
            "Point mismatch",
        )
        grid.append(np.stack((full, quantized, forecast, nonlinear, continuous)).mean(2))
        swaps.append(
            dict(
                fold=k,
                nearest_count=np.bincount(assigned, minlength=4).tolist(),
                repeated_pairs=[
                    dict(
                        i=i,
                        j=j,
                        same=bool(assigned[i] == assigned[j]),
                        scaled_l2=float(np.linalg.norm((observed[i] - observed[j]) / scale)),
                    )
                    for i, j in pairs.group(rows, "repeats")
                    if rows[i]["joint"] != rows[j]["joint"]
                ],
            )
        )
    z = np.mean(grid, axis=0)
    metrics = {}
    for j, key in enumerate(
        (
            "observed",
            "observed_nearest_cell",
            "predicted_mixture",
            "response_at_mixture_mean",
            "predicted_point",
        )
    ):
        metrics[key] = {
            a: dict(
                pairs.quality(z[j, k], rows), mad_from_measured=float(abs(z[j, k] - z[0, k]).mean())
            )
            for k, a in enumerate(ARMS)
        }
    for a in ARMS:
        check(
            abs(metrics["observed"][a]["brier"] - load(score.FILE)["post"][a]["joint"]["brier"])
            < 1e-12,
            "Scorer changed",
        )
    return dict(
        scope="Sensor-only explanatory substitutions. No re-estimation or physical credit.",
        plan=digest(stable.PLAN),
        measurements=digest(score.FILE),
        groups=swaps,
        metrics=metrics,
        ceiling=table(rows),
    )


if __name__ == "__main__":
    record = audit()
    publish(FILE, record)
    print(record["ceiling"])
    for k, v in record["metrics"].items():
        print(k, v["bilinear"]["brier"], v["neural"]["brier"])
