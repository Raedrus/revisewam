"""Publish the unchanged center-command reference photos for every C0 condition."""

from itertools import product
from training.revision_v22.contracts import check, digest, load, publish
from training.revision_v226_camera.readout import signed
from . import registration as r, observe, external, contrast

INDEX = r.REPORT / "camera-index.json"
PHOTOS = ("start-workspace.png", "arrival-wrist.png", "settled-workspace.png")


def copy(path, data):
    if not path.exists():
        publish(path, data)
    check(path.read_bytes() == data, "Reference photograph drift")


def run():
    grades = signed(external.FILE)
    obs = signed(observe.FILE)["records"]
    rows = load(r.REG)["rows"]
    ix = {contrast.cellkey(row): i for i, row in enumerate(rows)}
    views = []
    for p, l, f in product((0, 1), contrast.TRACKS, contrast.FEEDS):
        i = ix[p, l, f, (0, 13), 0]
        t = obs[i]
        check(
            t["slot"] == rows[i]["slot"] == grades["records"][i]["slot"], "Inconsistent reference"
        )
        out = dict(index=i, parent=p, rack=l, mode=f, photos={})
        if t["status"] != "interrupted":
            folder = r.STORE / t["slot"]
            seal = folder / "seal.json"
            check(digest(seal) == t["source"], "Unknown recording")
            stored = load(seal)
            subdir = f"camera/{i+1:03}"
            out["seal"] = subdir + "/seal.json"
            copy(r.REPORT / out["seal"], seal.read_bytes())
            for name in PHOTOS:
                if name not in stored:
                    check(name != "start-workspace.png", "No initial view")
                    continue
                raw = (folder / name).read_bytes()
                check(digest(raw) == stored[name], "Corrupt camera view")
                out["photos"][name] = subdir + "/" + name
                copy(r.REPORT / out["photos"][name], raw)
        views.append(out)
    doc = dict(
        rows=views,
        goal=[0, 13],
        repeat=0,
        observations=digest(observe.FILE),
        after=digest(external.FILE),
    )
    if not INDEX.exists():
        publish(INDEX, doc)
    check(load(INDEX) == doc, "Camera roster mismatch")
    print("Reference photographs", len(views), sum(len(v["photos"]) for v in views), flush=True)


if __name__ == "__main__":
    run()
