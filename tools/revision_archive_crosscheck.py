"""Recompute grip distances in batches of three and test pooling across commands."""
import csv

import cv2
import numpy as np
import torch

from tools.revision_archive_support import load_offset, measure
from tools.revision_qualification_audit import REPORT, output
from training.revision_qualification.protocol import Study, require
from training.revision_stage2.predict import SEEDS, _arrival, load_panel
from training.revision_study.pairs import inventory


def table(name):
    with (REPORT / name).open(newline="") as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    train = table("archive-training.csv")
    dev = table("archive-distance.csv")
    trials = train + [r for r in dev if r["seed"] == "0"]
    index = {r["trial_id"]: i for i, r in enumerate(trials)}
    require(len(train) == 144 and len(dev) == 378 and len(index) == len(trials) == 270,
            "Unexpected arrival count")
    folder = {tid: item.folder for tid, item in inventory().pickups.items() if item.split == "train"}
    folder.update({r["trial_id"]: Study(r["study"]).out / "trials" / r["trial_id"] for r in dev})
    require(set(folder) == set(index), "Training inventory mismatch")
    offset = load_offset()
    for r in trials[144:]:
        value = measure(offset, folder[r["trial_id"]])
        require(abs(value - float(r["arrival_offset_mm"])) < 1e-6, "Wrist estimate mismatch")
    hands = [_arrival(folder[r["trial_id"]]) for r in trials]
    output_rows = []
    max_error = 0
    panel = load_panel()
    for seed in SEEDS:
        model = panel[seed]
        codes = []
        for i in range(0, len(hands), 3):
            batch = hands[i:i+3]
            codes.extend(model.teacher.reader(torch.stack([h.wrist for h in batch]),
                                              torch.stack([h.fingers for h in batch])).double().numpy())
        model.assert_frozen()

        def distance(i, j):
            return float(np.linalg.norm(codes[i] - codes[j]))

        for same_command in (True, False):
            def candidates(row):
                return [j for j, r in enumerate(train) if row["side"] == r["side"]
                        and (not same_command or row["command_mm"] == r["command_mm"])]

            baseline = []
            for i, row in enumerate(train):
                nearest = min(distance(i, j) for j in candidates(row)
                              if row["session"] != train[j]["session"])
                baseline.append(nearest)
                if same_command:
                    ref = float(row[f"seed_{seed}_nearest_other_session_l2"])
                    require(abs(nearest - ref) < 1e-5, "Training scale mismatch")
            for row in dev:
                if int(row["seed"]) != seed:
                    continue
                i = index[row["trial_id"]]
                refs = candidates(row)
                near = min(distance(i, j) for j in refs)
                maximum = max(baseline[j] for j in refs)
                if same_command:
                    max_error = max(max_error, abs(near - float(row["nearest_l2"])))
                    require((near > maximum) == (int(row["n_training_loo_closer"]) == len(refs)),
                            "Same-command comparison changed")
                else:
                    output_rows.append({**{k: row[k] for k in ("study", "reset", "side", "layout",
                                                               "trial_id", "command_mm", "seed")},
                                        "pooled_nearest_l2": near, "pooled_training_loo_max": maximum,
                                        "pooled_n_training_loo_closer": sum(baseline[j] < near for j in refs)})
    require(max_error < 1e-5 and len(output_rows) == len(dev), "Arrival crosscheck failed")
    output("archive-pooled.csv", output_rows)
    print("Reproduced all 126 wrist estimates and 378 comparisons. Maximum distance error", max_error)


if __name__ == "__main__":
    main()
