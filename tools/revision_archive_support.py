"""Descriptive same-command overlap with the 144 original training pickups.

No fitting, threshold selection or outcome filtering. Keep audit strata and all
arrival measurements outside policy inputs. Distances are within reader seeds.
"""
from collections import defaultdict
from importlib.util import module_from_spec, spec_from_file_location

import cv2
import numpy as np
import torch

from training.revision_qualification.protocol import COMMANDS, ROOT, Study, digest, read, require, verify
from training.revision_stage2.predict import SEEDS, _arrival, load_panel
from training.revision_study.pairs import inventory
from tools.revision_qualification_audit import output

POOL = ROOT / "outputs/pool-a-v1"
ESTIMATOR = "outputs/mini-pilot-v2/held_offset.py"


def load_offset():
    verify(ROOT, {ESTIMATOR: "17aa7e0fb50079864789e125764ae8f2f20cded24d53ca50e46f62b7be41e6af"})
    spec = spec_from_file_location("archive_offset", ROOT / ESTIMATOR)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.held_offset


def measure(offset, path):
    with np.load(path / "encoders.npz", allow_pickle=False) as enc:
        q = enc["q_arrival_hist"][-1]
    bgr = cv2.imread(str(path / "arrival-wrist.png"))
    require(bgr is not None, "Missing wrist image")
    return offset((None, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), q))


def training(panel, offset):
    picked = [t for t in inventory().pickups.values() if t.split == "train"]
    jobs = {j["trial_id"]: j for g in read(POOL / "audit/jobs.json")
            if g["split"] == "train" for j in g["jobs"]}
    require(len(picked) == len(jobs) == 144 and set(jobs) == {t.trial_id for t in picked},
            "Pool A training membership mismatch")
    hands = [_arrival(t.folder) for t in picked]
    rgb = torch.stack([h.wrist for h in hands])
    fingers = torch.stack([h.fingers for h in hands])
    codes = {s: panel[s].teacher.reader(rgb, fingers).numpy() for s in SEEDS}
    rows = []
    groups = defaultdict(list)
    for i, t in enumerate(picked):
        job = jobs[t.trial_id]
        require(read(t.folder / "record.json")["arrived_encoder"], "Incomplete arrival")
        groups[t.side, t.command].append(i)
        rows.append(dict(trial_id=t.trial_id, session=t.session, side=t.side,
                         command_mm=t.command, stop=job["stop_condition"],
                         authored_gap_mm=job["stop_gap_mm"], arrival_offset_mm=measure(offset, t.folder)))
    require(len(groups) == 6 and all(len(v) == 24 for v in groups.values()), "Unexpected strata")
    refs = {}
    for key, idx in groups.items():
        sessions = np.array([picked[i].session for i in idx])
        require(len(set(sessions)) == 8, "Missing training session")
        for seed in SEEDS:
            r = codes[seed][idx].astype(float)
            dist = np.linalg.norm(r[:, None] - r[None, :], axis=-1)
            dist[sessions[:, None] == sessions[None, :]] = np.inf
            nn = dist.min(axis=1)
            require(np.isfinite(nn).all(), "Missing session-independent reference")
            refs[key, seed] = (r, nn, [picked[i].trial_id for i in idx])
            for i, value in zip(idx, nn, strict=True):
                rows[i][f"seed_{seed}_nearest_other_session_l2"] = value
    output("archive-training.csv", rows)
    return refs


def compare(name, refs):
    study = Study(name)
    out = study.out
    study.choices(study.plan())
    require(read(out / "closed.json")["evaluation"] == digest(out / "evaluated.sha256.json"),
            "Missing evaluation seal")
    verify(out, read(out / "evaluated.sha256.json"))
    for row in read(out / "results/rows.json"):
        for i, cmd in enumerate(COMMANDS):
            observed = row["outcomes"][i]
            require(observed["arrived"] and observed["trial_id"] == row["branches"][str(cmd)],
                    "Unmatched arrival")
            for seed in SEEDS:
                codes, baseline, ids = refs[(row["side"], cmd), seed]
                code = row["observed"][str(seed)]["code"][i]
                distances = np.linalg.norm(codes - code, axis=1)
                require(np.isfinite(distances).all(), "Invalid code")
                nearest = int(np.argmin(distances))
                yield dict(study=name, reset=row["reset"], side=row["side"], lip=row["lip"],
                           layout=row.get("layout", "B"), variant=row.get("variant", "base"),
                           trial_id=observed["trial_id"], command_mm=cmd,
                           arrival_offset_mm=observed["held_offset"], seed=seed,
                           nearest_train_id=ids[nearest], nearest_l2=distances[nearest],
                           training_loo_median=np.median(baseline),
                           training_loo_max=baseline.max(),
                           n_training_loo_closer=int((baseline < distances[nearest]).sum()))


@torch.no_grad()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    panel = load_panel()
    refs = training(panel, load_offset())
    rows = [r for name in ("coverage", "guide", "nuisance") for r in compare(name, refs)]
    require(len(rows) == len({(r["trial_id"], r["seed"]) for r in rows}) == 126 * len(SEEDS),
            "Duplicate or missing development trial")
    for model in panel.values():
        model.assert_frozen()
    output("archive-distance.csv", rows)
    print("Verified 144 archived training pickups and 126 development arrivals across three readers.")


if __name__ == "__main__":
    main()
