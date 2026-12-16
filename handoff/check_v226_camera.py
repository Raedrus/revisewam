"""Verify I-03 through I-05 and their predecessor. The optional full pass needs local raw data."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from handoff.check_v226 import read, sha, serial, check, PANEL
from handoff import check_v226_integration as prior

KEY = Ed25519PublicKey.from_public_bytes(
    bytes.fromhex("5fbcce4e9720f652ae36a1d0d1f2bf02da2ba75ee64aaf73441dfce77b44b8da")
)
HEAD = "678d8143fce39d4f967ea5c6f88a13c802520948459d4f559f267c7f68d440f7"
CAM = ROOT / "reports/revision-v226-camera-20261216"
FIT = ROOT / "reports/revision-v226-release-20261216"
SEAL = CAM / "manifest.json"


def files():
    items = [
        Path(__file__).resolve(),
        prior.OUT / "manifest.json",
        *(
            ROOT / "plans" / ("revision-v226-" + x + ".json")
            for x in ("camera", "factor-audit", "release-diagnostic", "release-controls")
        ),
    ]
    for folder, pattern in (
        (CAM, "*"),
        (FIT, "*"),
        (ROOT / "training/revision_v226_camera", "*.py"),
        (ROOT / "training/revision_v226_release", "*.py"),
    ):
        items.extend(p for p in folder.rglob(pattern) if p.is_file() and p != SEAL)
    check(
        all(not p.is_symlink() and p.resolve().is_relative_to(ROOT) for p in items),
        "Untrusted link",
    )
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(items)}


def signed(path):
    x = read(path)
    KEY.verify(bytes.fromhex(x["signature"]), serial(x["body"]))
    return x["body"]


def inspect():
    cfg = json.loads((ROOT / "plans/revision-v226-camera.json").read_bytes())
    check(cfg["panel_mm"] == PANEL and not any(cfg["scope"].values()), "Altered comparison")
    line = read(CAM / "lineage.json")
    roster = read(CAM / "assignments.json")["rows"]
    source = read(CAM / "v226-camera-sources.json")
    KEY.verify(bytes.fromhex(source.pop("signature")), serial(source))
    check(
        line["head"] == source["head"] == HEAD
        and len(source["records"]) == 24
        and source["allocation"] == sha(CAM / "v226-camera-allocation.json")
        and Counter(r["group"] for r in roster) == Counter({r["group"]: 4 for r in roster})
        and len({r["group"] for r in roster}) == 6,
        "Altered population",
    )
    ready = signed(CAM / "predictor-lock.json")
    predictions = signed(CAM / "predictions.json")
    check(
        ready["head"] == HEAD
        and predictions["stamp"] > ready["stamp"]
        and predictions["predictor"] == sha(CAM / "predictor-lock.json"),
        "Missing prediction commitment",
    )
    check(
        [r["slot"] for r in predictions["records"]] == sorted(r["slot"] for r in roster),
        "Changed screen rows",
    )
    exposure = []
    for record in predictions["records"]:
        check(len(record["frames"]) == 3, "Incomplete exposures")
        for x in record["frames"]:
            exposure.append(x["observation"])
            check(
                x["first"] == record["frames"][0]["observation"] and len(x["members"]) == 3,
                "Wrong episode",
            )
            for a in cfg["arms"]:
                scores = [sum(m["values"][a][i] for m in x["members"]) / 3 for i in range(7)]
                check(max(scores) > 0 and scores.index(max(scores)) == 0, "Changed factual winner")
    check(len(set(exposure)) == 72, "Reused exposure")
    grid = signed(CAM / "cross-predictions.json")
    scope = signed(CAM / "cross-lock.json")
    check(
        grid["authority"] == sha(CAM / "cross-lock.json")
        and grid["stamp"] > scope["stamp"]
        and grid["parity"]["max_abs"] < 1e-5,
        "Unreproduced crossed forecasts",
    )
    manifest = signed(FIT / "source.json")
    fit = signed(FIT / "fit-scope.json")
    result = signed(FIT / "predictions.json")
    check(
        fit["source"] == sha(FIT / "source.json")
        and result["scope"] == sha(FIT / "fit-scope.json")
        and manifest["source_role"] == "B_old_fit"
        and len(manifest["inputs"]) == 56
        and len(result["folds"]) == 4,
        "Wrong fit source",
    )
    held = []
    for k, (split, fold) in enumerate(zip(manifest["folds"], result["folds"], strict=True)):
        path = FIT / f"fold-{k}.json"
        note = signed(path)
        check(
            fold["commit"] == sha(path)
            and fit["stamp"] < note["stamp"] < result["stamp"]
            and note["state"] == fold["state"]
            and note["fold"] == k,
            "Broken fit commitment",
        )
        check(
            len(split["held"]) == 14
            and len(split["fit"]) == 42
            and sorted(split["fit"] + split["held"]) == list(range(56))
            and all(
                (x["parent"] == split["parent"]) == (i in split["held"])
                for i, x in enumerate(manifest["inputs"])
            ),
            "Parent overlap",
        )
        held.extend(split["held"])
    check(sorted(held) == list(range(56)), "Incomplete development folds")
    stats = read(FIT / "metrics.json")
    controls = read(FIT / "shortcuts.json")
    check(
        stats["predictions"] == sha(FIT / "predictions.json")
        and controls["scores"] == sha(FIT / "metrics.json")
        and not stats["fresh_evaluation"]
        and controls["ranking_pairs"] == 76,
        "Invalid result boundary",
    )
    return dict(
        positions=6,
        stationary_captures=len(exposure),
        old_fit=56,
        folds=4,
        ranking_pairs=controls["ranking_pairs"],
        rack_order_ceiling=controls["rack_orders_ceiling"],
        motion=False,
        seating=False,
        updates=0,
    )


def validate(full=False):
    prior.validate()
    manifest = signed(SEAL)
    check(manifest["files"] == files() and manifest["evidence"] == inspect(), "Inventory drift")
    if full:
        from training.revision_v226_camera.verify import verify_local
        from training.revision_v226_release.inspect import render, HTML

        verify_local(full=True)
        check(HTML.read_bytes() == render(), "Inspection view mismatch")
    return dict(manifest["evidence"], full_replay=full)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    print(json.dumps(validate(parser.parse_args().full), sort_keys=True))
