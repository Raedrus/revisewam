"""Post-lock factorial diagnostics. Outcomes score factual rows only."""

from collections import Counter
import numpy as np

from training.revision_v22.contracts import check, load, digest, publish
from training.revision_v226.provenance import PRIOR
from .cross import N, M, KINDS, PRED, packet, recover
from .protocol import REPORT

STATS = REPORT / "dependence.json"


def decomposition(grid):
    """Balanced random effects, centered independently in each archived layout."""
    check(grid.shape == (N // 2, N // 2) and np.isfinite(grid).all(), "Incomplete square")
    g = grid - grid.mean()
    ha = g.mean(axis=1, keepdims=True)
    st = g.mean(axis=0, keepdims=True)
    v = np.array([(ha**2).mean(), (st**2).mean(), ((g - ha - st) ** 2).mean()])
    check(abs(float(v.sum() - (g**2).mean())) < 1e-12, "Unexplained variance")
    return v


def energy(grid, layouts):
    by_layout = {}
    for name in ("IO", "OI"):
        sel = layouts == name
        by_layout[name] = decomposition(grid[sel][:, sel])
    values = sum(by_layout.values()) / 2
    return dict(
        components=values.tolist(),
        fractions=(values / values.sum()).tolist() if values.sum() > 0 else None,
        strata={k: v.tolist() for k, v in by_layout.items()},
    )


def disruption(q, mask, y):
    check(
        q.shape == mask.shape == (N, N) and np.isfinite(q).all() and np.isin(y, [0.0, 1.0]).all(),
        "Unknown endpoint",
    )
    i, j = np.nonzero(mask)
    check(len(i) == N * 21, "Incomplete contrast")
    true = q.diagonal()
    change_station = q[i, j]
    change_hand = q[j, i]

    def change(v):
        return dict(
            mad=float(abs(v - true[i]).mean()),
            brier_vs_original_event=float(np.square(v - y[i]).mean()),
            root_change_count=int(np.count_nonzero((v >= 0.5) != (true[i] >= 0.5))),
        )

    return dict(
        diagonal_brier=float(np.mean((true - y) ** 2)),
        pairs=len(i),
        other_station=change(change_station),
        other_hand=change(change_hand),
    )


def distribution(t):
    return dict(
        mean=float(t.mean()),
        min=float(t.min()),
        max=float(t.max()),
        below_01=int((t < 0.01).sum()),
        above_99=int((t > 0.99).sum()),
        total=int(t.size),
    )


def measure(q, layouts, mask, y):
    opening = q[:N, :N, 0]
    joint = q[:N, :N].prod(-1)
    by_hand = q[:N, N:].prod(-1)
    by_code = q[N:, N:].prod(-1)
    return dict(
        opening=disruption(opening, mask, y[:, 0]),
        joint=disruption(joint, mask, y[:, 1]),
        variance=energy(joint, layouts),
        historical=distribution(joint),
        fresh_measured_hand=distribution(by_hand),
        fresh_representative=distribution(by_code),
        fresh_measured_opening=distribution(q[:N, N:, 0]),
    )


def labels(data):
    # The archive stores only sensor events O and W|O. Absence of W after O=0 is structural.
    check(
        data.shape == (N, 2)
        and np.isin(data[:, 0], [0, 1]).all()
        and np.array_equal(np.isfinite(data[:, 1]), data[:, 0] == 1)
        and np.isin(data[data[:, 0] == 1, 1], [0, 1]).all(),
        "Unexpected continuation labels",
    )
    return np.stack((data[:, 0], np.where(data[:, 0] == 0, 0.0, data[:, 1])), 1)


def analysis(old, values):
    tags = {r["slot"]: r for r in load(PRIOR / "practice.json")["rows"] if r["role"] == "B_old_fit"}
    rows = [tags[r["slot"]] for r in old]
    parents = np.array([r["group"] for r in rows])
    layouts = np.array([r["layout"] for r in rows])
    check(
        len(tags) == N
        and set(Counter(zip(parents, layouts)).values()) == {7}
        and len(set(parents)) == 4
        and set(layouts) == {"IO", "OI"},
        "Missing factorial group",
    )
    mask = (parents[:, None] != parents) & (layouts[:, None] == layouts)
    targets = labels(np.stack([packet(r)["target"].numpy() for r in old]))
    stats = {}
    for j, a in enumerate(KINDS):
        q = values[:, j]
        metrics = [measure(m, layouts, mask, targets) for m in q]
        # The aggregate is the mean of each member's joint response, never a product of means.
        joint = q[:, :N, :N].prod(-1).mean(0)
        fresh = q[:, :N, N:].prod(-1).mean(0)
        stats[a] = dict(
            opening=disruption(q[:, :N, :N, 0].mean(0), mask, targets[:, 0]),
            joint=disruption(joint, mask, targets[:, 1]),
            variance=energy(joint, layouts),
            measured_on_new=distribution(fresh),
            members=metrics,
        )
    check(
        stats["hand"]["joint"]["other_station"]["mad"] < 1e-6
        and stats["fixture"]["joint"]["other_hand"]["mad"] < 1e-6,
        "Failed disconnected control",
    )
    return dict(
        source=digest(PRED),
        historical=N,
        observed_open=int(targets[:, 0].sum()),
        observed_clear=int(targets[:, 1].sum()),
        fresh=M,
        score_only=True,
        heads=stats,
    )


if __name__ == "__main__":
    old, current, matrix = recover()
    report = analysis(old, matrix)
    publish(STATS, report)
    for kind, d in report["heads"].items():
        print(kind, d["joint"], d["variance"]["fractions"], d["measured_on_new"])
