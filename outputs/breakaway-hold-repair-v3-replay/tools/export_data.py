"""Export the original forecasts and replay provenance for the local viewer."""
import json
from pathlib import Path

from training.breakaway_hold_repair_v3.common import OUT, read, verify
from training.breakaway_hold_repair_v3.pickup_policy import DEST

HERE = Path(__file__).resolve().parent.parent
verify(DEST, read(DEST / "decisions.sha256.json"))
verify(OUT, read(OUT / "results/verification.json")["results"])
report = read(OUT / "results/prepickup.json")
decisions = read(DEST / "decisions.json")
labels = read(HERE / "replay-review-v2.json")["labels"]
scenes = {}
for scene in report["scenes"].values():
    if scene["reset"] != 0 or scene["pickup_condition"] != "close":
        continue
    s = scene["setting"]
    scene_id = scene["scene_id"]
    replays = {}
    for command in sorted(scene["outcomes"], key=int):
        folder = f"{s.lower()}-{int(command):+d}"
        provenance = read(HERE / "media" / folder / "provenance.json")
        assert provenance["scene_id"] == scene_id
        replays[command] = dict(folder=folder, result=labels[folder], archived=provenance["archived_label"])
    scenes[s] = dict(id=scene_id, decisions=decisions[scene_id]["seeds"], replays=replays)
performance = {
    arm: [
        dict(seats=run["methods"][arm]["forecast"]["weighted"]["overall"]["seats"],
             oi_close_margin=run["methods"][arm]["forecast"]["weighted"]["cells"]["OI/close"]["median_margin"])
        for run in report["seeds"].values()
    ]
    for arm in ("rvq-v3", "vq-v3-frozen-r", "rvq-v2", "prev-vq", "original")
}
(HERE / "replay-data.js").write_text("window.REPLAY = " + json.dumps(dict(scenes=scenes, performance=performance),
                                                                      ensure_ascii=False) + ";\n")
