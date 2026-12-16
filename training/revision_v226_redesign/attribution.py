"""Exact identities on the registered matched pairs. No estimates are sent to a model."""

from collections import defaultdict
from statistics import mean
import math

STATEMENT = {
    "scope": "I-09 additive accounting of the signed primary and paired MSEs. Descriptive only. No new fit, selection, subset or forecast.",
    "setup": "On every eligible parent, rack and command pair use residual vectors eF and eS after averaging seeds. The matched factual error equals the mean squared midpoint residual plus one quarter of the squared difference residual. A lower midpoint error alone cannot establish prediction of the change.",
    "alignment": "Let t be the observed supported-minus-free grip difference and u its forecast. Gain over zero change equals 2 mean(u t) minus mean(u squared). Report all terms in frozen reader units. Use all four readers and give every independent test parent equal weight.",
    "robustness": "Count parents where each image arm wins over command-only and where paired beats global. Show every parent separately. Do not use these measurements to choose weights or a deployment model.",
}


def decompose(e0, e1, change):
    parts = list(zip(e0, e1, change, strict=True))
    pred = [b - a + t for a, b, t in parts]
    return {
        "matched": mean((a * a + b * b) / 2 for a, b, t in parts),
        "midpoint": mean(((a + b) / 2) ** 2 for a, b, t in parts),
        "change": mean((b - a) ** 2 for a, b, t in parts),
        "zero": mean(t * t for a, b, t in parts),
        "alignment": 2 * mean(p * t for p, t in zip(pred, change, strict=True)),
        "magnitude": mean(p * p for p in pred),
    }


def split(results, observed, errors):
    from handoff.check_v226_redesign import check, DIETS, NAMES

    aggregate = defaultdict(list)
    for pair in results["pairs"]:
        if not pair["matched"]:
            continue
        i, j = pair["free"], pair["flat2"]
        change = [
            b - a
            for f, g in zip(observed[i]["code"], observed[j]["code"], strict=True)
            for a, b in zip(f, g, strict=True)
        ]
        for di, d in enumerate(DIETS):
            for ni, n in enumerate(NAMES):
                val = decompose(errors[i][di][ni], errors[j][di][ni], change)
                aggregate[d, n, pair["parent"]].append(val)
    total = results["paired"]["total"]
    if not aggregate:
        check(not total["n"], "Missing pairs")
        return {}
    owners = sorted({p for d, n, p in aggregate})

    def averages(v):
        return {k: mean(row[k] for row in v) for k in v[0]}

    ans = {}
    for d in DIETS:
        ans[d] = {}
        for n in NAMES:
            group = {str(p): averages(aggregate[d, n, p]) for p in owners}
            a = averages(list(group.values()))
            eq = lambda x, y: math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-10)
            check(
                eq(a["matched"], a["midpoint"] + a["change"] / 4)
                and eq(a["zero"] - a["change"], a["alignment"] - a["magnitude"])
                and eq(a["change"], total["arms"][d][n])
                and eq(a["zero"], total["arms"][d]["C"]),
                "Pair identity failed",
            )
            if 2 * total["n"] == results["primary"]["total"]["n"]:
                check(
                    eq(a["matched"], results["primary"]["total"]["arms"][d][n]), "Factual MSE drift"
                )
            ans[d][n] = dict(
                total=a,
                setups=group,
                better_than_command=sum(t["change"] < t["zero"] - 1e-12 for t in group.values()),
            )
        ans[d]["visual_wins"] = sum(
            ans[d]["P"]["setups"][str(p)]["change"]
            < ans[d]["G"]["setups"][str(p)]["change"] - 1e-12
            for p in owners
        )
    return ans


def definition():
    from handoff import check_v226_redesign as a

    return dict(
        statement=STATEMENT, module=a.sha(a.DIR / "attribution.py"), parent=a.sha(a.at("fit-scope"))
    )


def register():
    from . import registration as reg, protocol as host, diagnostic
    from training.revision_v226_camera.readout import signed
    from training.revision_v22.contracts import check

    check(not reg.LOCK.exists() and not host.PACKETS.exists(), "Cannot add a late study")
    host.write(
        reg.REPORT / "attribution-scope.json",
        definition(),
        signed(diagnostic.SCOPE)["stamp"],
        False,
    )


def run():
    from handoff import check_v226_redesign as a
    from . import registration as reg, protocol as host

    scope = a.signed(a.at("attribution-scope"))
    rows, book = a.design()
    d, _ = a.commitments(rows, book)
    a.check(scope.pop("stamp") < d["lineage"]["stamp"] and scope == definition(), "Changed scope")
    v = split(d["results"]["results"], d["test-hands"]["records"], a.extract(d))
    host.write(
        reg.REPORT / "attribution.json",
        dict(
            authority=a.sha(a.at("attribution-scope")),
            results=a.sha(a.at("results")),
            decomposition=v,
        ),
        d["results"]["stamp"],
        False,
    )


if __name__ == "__main__":
    run()
