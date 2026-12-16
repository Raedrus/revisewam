"""Verify the I-09 factorial from signed evidence. No simulator access."""

from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
from statistics import mean, median
import argparse, sys, json, struct, math

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from handoff import check_v226_support as prior
from handoff.check_v226_support import (
    sha,
    check,
    read,
    signed,
    serial,
    PANEL,
    chain,
    evidence,
    stamp,
)

REPORT = ROOT / "reports/revision-v226-redesign-20261216"
DIR = ROOT / "training/revision_v226_redesign"
MANIFEST = REPORT / "manifest.json"
PLANS = [
    ROOT / "plans" / f"revision-v226-redesign{add}.json"
    for add in ("", "-readout", "-shadow", "-diagnostic")
]
MODELS = (
    "C",
    "G",
    "P",
    "GZ",
    "PZ",
    "Z",
    "swap_P",
    "swap_PZ",
    "diff_G",
    "diff_P",
    "diff_GZ",
    "diff_PZ",
    "diff_Z",
)
NAMES = (*MODELS, "mean", "old_command", "old_combined", "old_coarse", "old_refined")
DIETS = ("free", "balanced")


def at(name):
    return REPORT / (name + ".json")


def files():
    paths = [
        *PLANS,
        Path(__file__).resolve(),
        prior.MANIFEST,
        *DIR.rglob("*.py"),
        *(p for p in REPORT.rglob("*") if p.is_file() and p != MANIFEST),
    ]
    check(
        all(p.resolve().is_relative_to(ROOT) and not p.is_symlink() for p in paths),
        "Untrusted file",
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def check_sources(bindings):
    for key, expected in bindings.items():
        p = ROOT / key
        check(
            p.resolve().is_relative_to(ROOT) and p.is_file() and sha(p) == expected,
            "Changed dependency " + key,
        )


def design():
    cfg = json.loads(PLANS[0].read_bytes())
    book = read(at("v226-redesign-allocation"))
    root = read(at("assignments"))
    rows = root["rows"]
    fit = signed(at("fit-scope"))
    shadow = signed(at("shadow-scope"))
    check(
        sha(prior.MANIFEST) == cfg["previous"]
        and not any(cfg["forbidden"].values())
        and book["parent"] == cfg["history"] == signed(prior.at("lineage"))["head"]
        and book["rows"] == sha(serial(rows))
        and book["plan"] == sha(PLANS[0])
        and book["cycle"] == cfg["id"]
        and book["bundle"] == sha(at("assignments"))
        and book["scope"] == sha(serial([book["plan"], book["rows"]])),
        "Changed allocation",
    )
    check(
        fit["panel"] == PANEL == cfg["panel_mm"]
        and fit["seeds"] == [22651, 22652, 22653]
        and tuple(fit["arms"]) == MODELS
        and tuple(fit["diets"]) == DIETS
        and len(fit["reader"]) == 4
        and book["created"] < stamp(fit) < stamp(shadow),
        "Unpinned design",
    )
    # The portable archive contains the actor digests. Check actor files when installed.
    check_sources(
        {
            k: v
            for k, v in root["bindings"].items()
            if not k.startswith("outputs/") or (ROOT / k).exists()
        }
    )
    check_sources(fit["files"])
    check_sources(shadow["files"])
    aux = signed(at("diagnostic-scope"))
    check(
        stamp(aux) > stamp(shadow)
        and len(aux["files"]) == 4
        and aux["files"][str(PLANS[3].relative_to(ROOT))] == sha(PLANS[3]),
        "Invalid diagnostic precommitment",
    )
    check_sources(aux["files"])
    items = []
    parents = {}
    for i, r in enumerate(rows):
        train = i < 84
        check(
            r["gap"] is None
            and r["arm"] == "P1"
            and r["layout"] == cfg["batches"][r["batch"]]
            and r["mode"] == ("flat2" if r["take"] == "S" else "free")
            and r["role"] == ("A_fit" if train else "intervention_test"),
            "Incorrect exposure",
        )
        key = r["group"], tuple(r["jitter"])
        check(parents.setdefault(r["ordinal"], key) == key, "Parent reassigned")
        items.append(
            dict(
                slot=r["slot"],
                parent=r["group"],
                role=r["role"],
                lane="pickup" if train else "route",
                cycle=cfg["id"],
                bundle=book["bundle"],
                preparation=sha(serial(r["jitter"])),
            )
        )
    check(
        len({x[0] for x in parents.values()}) == len({x[1] for x in parents.values()}) == 8
        and len(rows) == len({r["slot"] for r in rows}) == 196
        and {(r["ordinal"], r["layout"], tuple(r["goal"]), r["take"]) for r in rows[:84]}
        == set(product(range(4), ["tray"], map(tuple, PANEL), ["F0", "F1", "S"]))
        and {(r["ordinal"], r["layout"], tuple(r["goal"]), r["take"]) for r in rows[84:]}
        == set(product(range(4, 8), ["IO", "OI"], map(tuple, PANEL), ["F0", "S"])),
        "Missing, overlapping or duplicated intervention",
    )
    check(
        items == book["allocations"]
        and chain(
            "allocation", book["scope"], book["parent"], book["created"], items, book["signature"]
        )
        == book["root"],
        "Invalid allocation chain",
    )
    return rows, book


def commitments(rows, book):
    src = evidence(at("v226-redesign-sources"))
    r = signed(at("lineage"))
    check(
        src["allocation"] == r["authority"] == sha(at("v226-redesign-allocation"))
        and r["source"] == sha(at("v226-redesign-sources"))
        and r["previous"] == book["parent"]
        and r["retired"] == 8
        and r["slots"] == 196,
        "Changed census",
    )
    h = book["root"]
    last = issued = book["created"]
    receipts = []
    missing = []
    for i, (row, item) in enumerate(zip(rows, src["records"], strict=True)):
        s = item["source"]
        check(
            s["slot"] == row["slot"]
            and last < s["begun"] < s["finished"] < stamp(item)
            and issued < stamp(item)
            and s["state"] in ("complete", "interrupted"),
            "Source timing",
        )
        h = chain("source", book["scope"], h, stamp(item), [s], item["signature"])
        last, issued = s["finished"], stamp(item)
        if s["state"] == "interrupted":
            missing.append(i)
            path = REPORT / "interruptions" / f"{i:03}.json"
            check(sha(path) == s["payload"] and not signed(path)["retry"], "Attempt replaced")
        receipts.append(s)
    if src["pairs"]:
        msg = serial(
            dict(
                schema="rw22-v1",
                kind="distinct",
                plan=book["scope"],
                parent=h,
                issued=stamp(src["distinct"]),
                pairs=src["pairs"],
            )
        )
        sig = bytes.fromhex(src["distinct"]["signature"])
        prior.KEY.verify(sig, msg)
        h = sha(msg + sig)
    check(
        r["head"] == src["head"] == h and r["interrupted"] == missing and len(src["centres"]) == 8,
        "Unverified identity checks",
    )
    order = [
        "fit-scope",
        "shadow-scope",
        "diagnostic-scope",
        "attribution-scope",
        "lineage",
        "practice-starts",
        "practice-hands",
        "optimizer-inputs",
        "trained",
        "test-starts",
        "predictions",
        "shadow",
        "test-hands",
        "results",
    ]
    d = {k: signed(at(k)) for k in order}
    check(
        all(stamp(d[a]) < stamp(d[b]) for a, b in zip(order, order[1:])),
        "Evaluation revealed too soon",
    )
    for name, key, target in (
        ("practice-starts", "scope", "fit-scope"),
        ("practice-starts", "population", "lineage"),
        ("practice-hands", "starts", "practice-starts"),
        ("optimizer-inputs", "roles", "practice-hands"),
        ("optimizer-inputs", "scope", "fit-scope"),
        ("trained", "inputs", "optimizer-inputs"),
        ("test-starts", "parent", "trained"),
        ("test-starts", "role", "lineage"),
        ("predictions", "starts", "test-starts"),
        ("predictions", "bank", "trained"),
        ("shadow", "authority", "shadow-scope"),
        ("shadow", "forecasts", "predictions"),
        ("test-hands", "predictions", "predictions"),
        ("test-hands", "shadow", "shadow"),
    ):
        check(d[name][key] == sha(at(target)), "Detached " + name)
    for prefix, fields in (("practice", rows[:84]), ("test", rows[84:])):
        for suffix in ("starts", "hands"):
            check(
                [z["slot"] for z in d[prefix + "-" + suffix]["records"]]
                == [r["slot"] for r in fields],
                "Unregistered row",
            )
    return d, receipts


def population(d, rows):
    fit = rows[:84]
    obs = d["practice-hands"]["records"]
    seen = {(r["ordinal"], tuple(r["goal"]), r["take"]): i for i, r in enumerate(fit)}
    groups = []
    for p, j in product(range(4), range(7)):
        ids = [seen[p, tuple(PANEL[j]), f] for f in ("F0", "F1", "S")]
        groups.append(
            dict(owner=p, goal=j, indices=ids, eligible=all(obs[i]["available"] for i in ids))
        )
    examples = []
    for diet in DIETS:
        info = d["optimizer-inputs"]["cohorts"][diet]
        selected = info["indices"]
        valid = {
            i
            for g in groups
            if g["eligible"]
            for i in (g["indices"][0], g["indices"][1 if diet == "free" else 2])
        }
        check(
            valid == set(selected)
            and len(valid) == len(selected) == info["size"]
            and info["triplets"] == groups,
            "Lost match or extra pickup",
        )
        for i, j in zip(selected[::2], selected[1::2], strict=True):
            check(
                fit[i]["goal"] == fit[j]["goal"] and fit[i]["group"] == fit[j]["group"],
                "Wrong match",
            )
        used = [obs[i] for i in selected]
        owners = bytes(fit[i]["ordinal"] for i in selected)
        codes = b"".join(struct.pack("<4d", *h) for datum in used for h in datum["code"])
        check(
            info["sha"][1:] == [sha(codes), sha(owners), d["fit-scope"]["dictionary"]],
            "Unknown optimizer targets",
        )
        by_command = Counter(t["index"] for t in used)
        check(len(by_command) == 7 and min(by_command.values()) >= 6, "Sparse command")
        bank = d["trained"]["models"][diet]
        check(
            bank["inputs"] == info["sha"]
            and bank["size"] == len(valid)
            and len(bank["trace"]) == 4,
            "Missing fit",
        )
        for k, t in enumerate(bank["trace"]):
            check(
                t["fold"] == k
                and sum(t["counts"]) == len(valid)
                and [s["seed"] for s in t["seeds"]] == d["fit-scope"]["seeds"],
                "Training count mismatch",
            )
            for m in t["seeds"]:
                check(
                    set(m["models"]) == set(MODELS[:8])
                    and [(z["fit"], z["excluded"]) for z in m["crossfit"]]
                    == [(len(valid) - owners.count(i), owners.count(i)) for i in range(4)],
                    "Different head or cross-fitting budget",
                )
        examples.append(valid)
    n = len(examples[0])
    check(n == len(examples[1]) == 2 * len(examples[0] & examples[1]), "Budget imbalance")
    return n


def binary(d):
    p = d["predictions"]
    check(
        p["arms"] == list(MODELS)
        and p["diets"] == list(DIETS)
        and p["shapes"] == [[2, 7, 4, 3, 13, 4], [2, 7, 4, 3, 8, 4], [7, 4, 3, 4, 4]],
        "Changed output layout",
    )
    data = [
        (REPORT / name).read_bytes() for name in ("grips.f64", "probabilities.f64", "frozen.f64")
    ]
    check([sha(x) for x in data] == p["files"], "Changed output data")
    return data


def extract(d):
    train = d["practice-hands"]["records"]
    means = []
    for diet in DIETS:
        indices = d["optimizer-inputs"]["cohorts"][diet]["indices"]
        means.append(
            [
                [
                    [
                        mean(train[i]["code"][f][k] for i in indices if train[i]["index"] == j)
                        for k in range(4)
                    ]
                    for f in range(4)
                ]
                for j in range(7)
            ]
        )
    data = binary(d)
    sizes = [math.prod(shape) * 8 for shape in d["predictions"]["shapes"]]
    previous = None
    forecasts = {}
    cursor = 0
    for i, (pre, record, hand) in enumerate(
        zip(
            d["test-starts"]["records"],
            d["predictions"]["entries"],
            d["test-hands"]["records"],
            strict=True,
        )
    ):
        check(
            pre["slot"] == record["slot"] == hand["slot"] and pre["usable"] == record["usable"],
            "Trial changed",
        )
        if not record["usable"]:
            check(not (hand["available"] or hand["exact"]), "Missing forecast credited")
            continue
        packet = [x[cursor * w : (cursor + 1) * w] for x, w in zip(data, sizes, strict=True)]
        check(
            record["position"] == cursor
            and len(set(record["goals"])) == 7
            and [sha(x) for x in packet]
            == [record["forecast"], record["probabilities"], record["frozen"]],
            "Unpaired prediction",
        )
        cursor += 1
        raw, prob, old = [memoryview(blob).cast("d") for blob in packet]
        check(
            all(math.isfinite(v) for v in raw)
            and all(math.isfinite(v) for v in old)
            and all(
                min(prob[j : j + 4]) >= 0 and abs(sum(prob[j : j + 4]) - 1) < 1e-6
                for j in range(0, len(prob), 4)
            ),
            "Nonfinite score or unsupported probability",
        )
        command = [raw[q * 52 + k] for q in range(2 * 7 * 4 * 3) for k in range(4)]
        check(previous is None or previous == command, "Scene signal in command prior")
        previous = command
        if not hand["available"]:
            continue
        j = hand["index"]
        check(
            hand["accepted"] and hand["exact"] and record["goals"][j] == hand["goal"],
            "Forecast goal disagrees",
        )

        def prediction(a, b, f, c):
            if b == 13:
                return means[a][j][f][c]
            if b < 13:
                return mean(raw[(((a * 7 + j) * 4 + f) * 3 + s) * 52 + b * 4 + c] for s in range(3))
            return mean(old[((j * 4 + f) * 3 + s) * 16 + (b - 14) * 4 + c] for s in range(3))

        forecasts[i] = [
            [
                [prediction(a, b, f, c) - hand["code"][f][c] for f in range(4) for c in range(4)]
                for b in range(len(NAMES))
            ]
            for a in range(2)
        ]
    check(
        all(cursor * s == len(x) for s, x in zip(sizes, data, strict=True)),
        "Unexpected prediction counts",
    )
    return forecasts


def recover(stats, errors, groups):
    check(len(groups) == stats["n"] and len(set(groups)) == stats["parents"], "Denominator changed")
    if not groups:
        return
    for a, diet in enumerate(DIETS):
        for b, method in enumerate(NAMES):
            values = defaultdict(list)
            for p, error in zip(groups, errors, strict=True):
                values[p].append(mean(v * v for v in error[a][b]))
            mse = mean(mean(v) for v in values.values())
            check(
                math.isclose(mse, stats["arms"][diet][method], abs_tol=1e-10, rel_tol=1e-10),
                f"Grip error differs for {diet}, {method}",
            )
    for method in NAMES:
        check(
            stats["effects"]["balance"][method]
            == stats["arms"]["free"][method] - stats["arms"]["balanced"][method],
            "Changed mixture effect",
        )
        for diet in DIETS:
            a = stats["arms"][diet]
            check(
                stats["effects"]["against_command"][diet][method] == a["C"] - a[method],
                "Wrong comparison",
            )
    for k, i, j in (
        ("visual", "G", "P"),
        ("height_G", "G", "GZ"),
        ("height_P", "P", "PZ"),
        ("joint", "G", "PZ"),
        ("paired_visual", "diff_G", "diff_P"),
        ("paired_joint", "diff_G", "diff_PZ"),
    ):
        diff = lambda d: stats["arms"][d][i] - stats["arms"][d][j]
        record = stats["effects"][k]
        check(
            record["interaction"] == diff("balanced") - diff("free")
            and all(record[d] == diff(d) for d in DIETS),
            "Factorial effect drift",
        )


def verification(d, rows, receipts):
    m = signed(at("motors"))
    check(
        m["scope"] == sha(at("fit-scope"))
        and m["practice"] == sha(at("practice-hands"))
        and m["test"] == sha(at("test-hands"))
        and stamp(m) > stamp(d["test-hands"]),
        "Motor timing",
    )
    totals = Counter()
    all_hands = d["practice-hands"]["records"] + d["test-hands"]["records"]
    for r, src, h, t in zip(rows, receipts, all_hands, m["entries"], strict=True):
        check(
            r["slot"] == t["slot"] == h["slot"]
            and t["source"] == src["payload"] == h["source"]
            and r["goal"] == PANEL[h["index"]],
            "Different actor trial",
        )
        if src["state"] == "complete":
            check(
                t["calls"] == t["grasp"] + t["carry"] + t["vetoed"]
                and t["goal"] == h["goal"]
                and h["available"] == (h["accepted"] and h["exact"]),
                "Motor provenance",
            )
        else:
            check(
                not t["calls"] and not h["available"] and h["status"] == "interrupted",
                "Interrupted recording credited",
            )
        for k in ("grasp", "carry", "calls", "vetoed"):
            totals[k] += t[k]
    check(
        dict(totals) == m["counts"] and m["model_latency"]["n"] == totals["calls"],
        "Wrong motor denominator",
    )
    return totals


def shadow_check(d):
    data = d["shadow"]
    check(
        not (data["execution"] or data["seat"])
        and len(data["comparisons"]) == sum(r["usable"] for r in d["predictions"]["entries"]),
        "Shadow execution or missing ranking",
    )
    counts = Counter()
    available = {i for i, r in enumerate(d["predictions"]["entries"]) if r["usable"]}
    partners = {}
    for pair in d["results"]["results"]["pairs"]:
        i, j = pair["free"], pair["flat2"]
        partners[i], partners[j] = j, i
    check(available == {r["index"] for r in data["comparisons"]}, "Substituted shadow cases")
    for item in data["comparisons"]:
        valid = partners[item["index"]] in available
        check(
            item["partner"] == partners[item["index"]]
            and (item["replaced"] is not None) == (item["alternate"] is not None) == valid
            and len(item["scores"]) == len(item["own"]) == 2
            and (not valid or len(item["replaced"]) == len(item["alternate"]) == 2),
            "Wrong counterfactual",
        )
        for field, which in (("scores", "own"), ("replaced", "alternate")):
            if item[field] is None:
                continue
            for i, m in enumerate(item[field]):
                check(len(m) == 7 and all(len(v) == len(NAMES) for v in m), "Bad menu")
                for j, vec in enumerate(zip(*m, strict=True)):
                    check(
                        all(0 <= z <= 1 for z in vec) and vec.index(max(vec)) == item[which][i][j],
                        "Wrong choice",
                    )
                    if which == "own":
                        for k in (0, 1, 15):
                            counts[i, j, k] += int(item[which][i][j] != item[which][i][k])
                    if which == "alternate":
                        counts[i, j] += item[which][i][j] != item["own"][i][j]
    for i, diet in enumerate(DIETS):
        for j, name in enumerate(NAMES):
            check(
                data["rates"][diet][name]
                == dict(
                    held_station=counts[i, j],
                    held_station_n=sum(partners[l] in available for l in available),
                    n=len(available),
                    changed_vs_C=counts[i, j, 0],
                    changed_vs_G=counts[i, j, 1],
                    changed_vs_frozen=counts[i, j, 15],
                ),
                "Changed ranking count",
            )
        check(all(counts[i, j] == 0 for j in (0, 13, 14)), "Command-only score depends on scene")


def independent_cross_check(d, errors):
    diag = signed(at("repeatability"))
    check(
        diag["scope"] == sha(at("diagnostic-scope"))
        and diag["primary"] == sha(at("results"))
        and stamp(diag) > stamp(d["results"]),
        "Wrong diagnostic source",
    )
    obs = d["test-hands"]["records"]
    v = {}
    for pair in d["results"]["results"]["pairs"]:
        if not pair["matched"]:
            continue
        i, j = pair["free"], pair["flat2"]
        delta = [
            q - p
            for x, y in zip(obs[i]["code"], obs[j]["code"], strict=True)
            for p, q in zip(x, y, strict=True)
        ]
        views = dict(observed=delta)
        for k, diet in enumerate(DIETS):
            for z, name in enumerate(NAMES):
                # Residual difference plus observed change reconstructs forecast change.
                views[diet + "/" + name] = [
                    a + b - c
                    for a, b, c in zip(delta, errors[j][k][z], errors[i][k][z], strict=True)
                ]
        v.setdefault((pair["parent"], pair["command"]), {})[pair["layout"]] = views
    common = sorted(k for k, x in v.items() if set(x) == {"IO", "OI"})
    check(diag["n"] == len(common) and diag["max_groups"] == 28, "Changed repeatability mask")
    scores = defaultdict(list)
    loss = defaultdict(lambda: defaultdict(list))
    for k, item in zip(common, diag["items"], strict=True):
        check(k == (item["parent"], item["command"]), "Different transfer parent")
        x, y = v[k]["IO"], v[k]["OI"]
        for key in x:
            a, b = x[key], y[key]
            den = sum(t * t for t in a + b)
            num = 2 * sum(l * r for l, r in zip(a, b, strict=True))
            sim = num / den if den > 1e-21 else 0.0
            check(
                math.isclose(sim, item["agreement"][key], abs_tol=1e-9),
                "Wrong cross-view agreement",
            )
            scores[key].append(sim)
            if key == "observed":
                continue
            error = mean(
                (p - t) ** 2 for p, t in zip(a + b, y["observed"] + x["observed"], strict=True)
            )
            check(math.isclose(error, item["loss"][key], abs_tol=1e-10), "Wrong cross-view loss")
            loss[key][k[0]].append(error)
        for name in ("dino", "rgb_height", "free_G", "free_P", "balanced_G", "balanced_P"):
            value = item["agreement"][name]
            check(-1.0000001 < value < 1.0000001, "Out-of-range consistency")
            scores[name].append(value)
    if not common:
        check(not diag["summary"], "Non-empty diagnosis on empty pairs")
        return 0
    for key, values in scores.items():
        stats = diag["summary"][key]
        check(
            math.isclose(stats["median"], median(values), abs_tol=1e-9)
            and stats["positive"] == sum(x > 0 for x in values),
            "Wrong repeatability summary",
        )
        if key in loss:
            check(
                math.isclose(
                    stats["error"], mean(mean(row) for row in loss[key].values()), abs_tol=1e-10
                ),
                "Wrong transfer weighting",
            )
    return len(common)


def inspect():
    rows, a = design()
    d, receipts = commitments(rows, a)
    n = population(d, rows)
    errors = extract(d)
    summary = d["results"]["results"]
    check(
        summary["scope"] == sha(at("fit-scope"))
        and summary["test"] == sha(at("test-hands"))
        and summary["predictions"] == sha(at("predictions"))
        and tuple(summary["names"]) == NAMES
        and tuple(summary["diets"]) == DIETS
        and summary["train_counts"] == {k: n for k in DIETS}
        and summary["interrupted"] == d["lineage"]["interrupted"]
        and sorted(errors) == summary["factual_ids"]
        and not (summary["promotion"] or summary["placements"] or summary["autonomous_credit"]),
        "Changed denominators or permissions",
    )
    test = rows[84:]
    recover(
        summary["primary"]["total"], list(errors.values()), [test[i]["ordinal"] for i in errors]
    )
    diff = []
    groups = []
    obs = d["test-hands"]["records"]
    check(
        sorted(i for p in summary["pairs"] for i in (p["free"], p["flat2"])) == list(range(112)),
        "Wrong paired coverage",
    )
    for p in summary["pairs"]:
        i, j = p["free"], p["flat2"]
        f, g = test[i], test[j]
        check(
            f["ordinal"] == g["ordinal"] == p["parent"]
            and f["group"] == g["group"]
            and f["layout"] == g["layout"] == p["layout"]
            and f["goal"] == g["goal"] == PANEL[p["command"]]
            and (f["mode"], g["mode"]) == ("free", "flat2")
            and p["available"] == (i in errors and j in errors),
            "Bad pair",
        )
        if not p["available"]:
            check(not p["matched"], "Missing pair credited")
            continue
        a1, a2 = obs[i], obs[j]
        xy = 1000 * math.dist(a1["xyz"][:2], a2["xyz"][:2])
        angle = math.degrees(
            math.acos(
                min(1.0, abs(sum(x * y for x, y in zip(a1["axis"], a2["axis"], strict=True))))
            )
        )
        joints = max(
            abs(x - y) for x, y in zip(a1["initial_joints"], a2["initial_joints"], strict=True)
        )
        check(
            p["matched"] == (xy <= 2.0 and angle <= 2.0 and joints <= 0.0001),
            "Post-action matching",
        )
        if not p["matched"]:
            continue
        diff.append(
            [
                [[v - u for u, v in zip(x, y, strict=True)] for x, y in zip(l, r, strict=True)]
                for l, r in zip(errors[i], errors[j], strict=True)
            ]
        )
        groups.append(f["ordinal"])
    recover(summary["paired"]["total"], diff, groups)
    shadow_check(d)
    cross_rack = independent_cross_check(d, errors)
    from training.revision_v226_redesign import attribution

    spec = d["attribution-scope"].copy()
    spec.pop("stamp")
    part = signed(at("attribution"))
    check(
        spec == attribution.definition()
        and stamp(part) > stamp(d["results"])
        and part["authority"] == sha(at("attribution-scope"))
        and part["results"] == sha(at("results"))
        and part["decomposition"] == attribution.split(summary, obs, errors),
        "Wrong split of residual errors",
    )
    images = signed(at("render-health"))
    check(
        stamp(images) > stamp(d["results"])
        and images["study"] == sha(at("results"))
        and images["lineage"] == sha(at("v226-redesign-sources"))
        and images["stride"] == 3
        and [a["slot"] for a in images["records"]] == [r["slot"] for r in rows]
        and images["mismatched"] == sum(not v["cadence"] for v in images["records"])
        and images["duplicate"] == sum(len(v["repeated"]) for v in images["records"])
        and images["frames"] == sum(v["count"] for v in images["records"]),
        "Camera audit changed",
    )
    for warning in images["alarms"]:
        x = warning["second"] * 1_000_000_000
        expected = [
            i + 1
            for i, r in enumerate(receipts)
            if r["begun"] < x + 1_000_000_000 and r["finished"] >= x
        ]
        check(
            warning["line"] in images["errors"]
            and [r["attempt"] for r in warning["affected"]] == expected,
            "Sensor warning unaccounted for",
        )
    counts = verification(d, rows, receipts)
    return dict(
        assigned=len(rows),
        fit=84,
        evaluation=112,
        parents=8,
        examples_per_arm=n,
        observed=len(errors),
        pairs=len(diff),
        cross_rack=cross_rack,
        interruptions=d["lineage"]["interrupted"],
        writes=counts["carry"] + counts["grasp"],
        render_warnings=len(images["alarms"]),
        cadence_mismatches=images["mismatched"],
        repeated_packets=images["duplicate"],
        placement=0,
        autonomous_credit=False,
        promotion=False,
    )


def validate(full=False):
    prior.validate()
    manifest = signed(MANIFEST)
    check(manifest["files"] == files() and manifest["evidence"] == inspect(), "Package drift")
    from training.revision_v226_redesign import inspection, interpret

    check(at("interpretation").read_text() == interpret.display(), "Changed descriptive arithmetic")

    check(
        inspection.TARGET.read_bytes() == inspection.page(inspection.payload()).encode(),
        "Changed display data",
    )
    if full:
        from training.revision_v226_redesign import (
            protocol as h,
            metrics,
            motors,
            run,
            evaluate,
            shadow,
            diagnostic,
            framecheck,
        )

        run.verify()
        h.practice(replay=True)
        h.train(replay=True)
        evaluate.extract(replay=True)
        evaluate.infer(replay=True)
        shadow.run(again=True)
        evaluate.open_hands(replay=True)
        metrics.run(replay=True)
        diagnostic.run(replay=True)
        framecheck.run(replay=True)
        motors.replay(again=True)
    return dict(manifest["evidence"], full=full)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true")
    print(json.dumps(validate(p.parse_args().full), sort_keys=True))
