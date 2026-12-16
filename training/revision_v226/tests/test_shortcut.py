import json

import pytest
import torch

from training.revision_v226 import shortcut_replay as replay


def test_initial_reconstruction_support_and_independent_endpoints():
    v = replay.audit()
    json.dumps(v, allow_nan=False)
    all_rows = v["all"]
    assert all_rows["n"] == all_rows["multiple_supported"] == 32
    assert all_rows["exact_deployed_ties"] == 5
    assert all_rows["possible_flips"] == all_rows["uniform_flips"] == 0
    assert all_rows["single_seed_min"] > .05
    assert all_rows["margin_by_layout"] == pytest.approx({"IO": .16180, "OI": .10358}, abs=5e-6)
    assert max(all_rows["max_error"].values()) <= 1e-6
    assert v["nearest_preparation_rgb_then_readers"] == [28, 19, 20, 21]
    assert v["matched"]["n"] == 8
    assert v["matched"]["oi_reader_margin"] == pytest.approx([.0022, .0043], abs=5e-5)
    assert [all_rows["matches"][k] for k in ("uniform", "rgb_only", "reader_only", "swapped")] == [
        32, 31, 32, 0]
    for row in v["captures"]:
        assert row["selected"] == row["exact_maximizers"][0] == row["winners"][row["arm"]]
        assert [sum(mask) for mask in row["support"]] == [4] * 7
        assert all(len(members) == 3 and all(len(score) == 7 for score in members)
                   for members in row["per_seed"].values())
        assert row["bounds"]["gap"] > 0 and not row["bounds"]["possible_flip"]


def test_replay_rejects_substituted_weights_and_exact_tie_winner():
    records, _ = replay._inputs()
    bank = torch.load(replay.BANK, map_location="cpu", weights_only=True)
    row = next(r for r in records if r["arm"] == "direct" and r["layout"] == "IO"
               and r["draw"] == 3)
    row["first"]["selected"] = 3
    row["choice"] = row["first"]["intent"] = replay.GOALS[3]
    with pytest.raises(ValueError, match="winner"):
        replay._capture(row, bank)
    comp = row["first"]["details"]["grasp"][0]["comparison"]
    comp["distribution"] = comp["distribution"][1:] + comp["distribution"][:1]
    with pytest.raises(ValueError, match="conditional support"):
        replay._capture(row, bank)
