"""Anonymize arrivals and terminal views, then publish separate reviews."""
import argparse
import itertools
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .protocol import (COMPARISONS, HOLDS, LEGACY, OUT, PYTHON, digest, load_stage, read,
                       record_command, seal, stage_root, verify, write)
from training.world_model.dataset import WRIST_HAND_CROP_FRAC

sys.path.append(str(LEGACY))
import review as pool_review

FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)


def completed(folder, sessions):
    for session in sessions:
        for job in session["jobs"]:
            tid = job["trial_id"]
            receipt = read(folder / "audit/attempts" / tid / "receipt.json")
            if (receipt["trial_id"], receipt["session_id"], receipt["manifest_sha256"]) != (
                tid, session["session_id"], digest(folder / "manifest.sha256.json")
            ):
                raise ValueError(f"Completed receipt identity disagrees with {tid}")
            verify(folder, receipt["files_sha256"])


def arrival_pairs(sessions, comparisons):
    pairs = set()
    for session in sessions:
        index = {(j["lip_x_mm"], tuple(j["magnitude_set_mm"]), j["setting"], j["grasp_offset_mm"]):
                 j["trial_id"] for j in session["jobs"]}
        for lip, magnitudes in {(key[0], key[1]) for key in index}:
            for (a, b), hold in itertools.product(comparisons, HOLDS):
                if (lip, magnitudes, a, hold) in index and (lip, magnitudes, b, hold) in index:
                    pairs.add(tuple(sorted((index[lip, magnitudes, a, hold], index[lip, magnitudes, b, hold]))))
    return sorted(pairs)


def stage_arrivals(folder, manifest, sessions):
    comparisons = [manifest["selection"]["comparison"]] if manifest["selection"] else COMPARISONS
    pairs = arrival_pairs(sessions, comparisons)
    rng = random.Random(manifest["randomization_seed"] + 33151)
    rng.shuffle(pairs)
    order = [rng.sample(pair, 2) for pair in pairs]
    root = folder / "audit/blind-arrivals"
    root.mkdir()
    write(folder / "audit/blind-arrivals-key.json", order)
    for pos in range(0, len(order), 5):
        batch = order[pos:pos + 5]
        image = Image.new("RGB", (1090, len(batch) * 239), "#f7f7f2")
        draw = ImageDraw.Draw(image)
        for index, pair in enumerate(batch, start=pos + 1):
            y = (index - pos - 1) * 239
            draw.text((12, y + 10), f"{index:02}", font=FONT, fill="#1b2e37")
            for x, trial in zip((62, 580), pair, strict=True):
                trial_dir = folder / "trials" / trial
                with Image.open(trial_dir / "arrival-wrist.png") as wrist:
                    bounds = [round(f * d) for f, d in zip(WRIST_HAND_CROP_FRAC, wrist.size * 2, strict=True)]
                    view = wrist.crop(bounds)
                    view.thumbnail((484, 185), Image.Resampling.LANCZOS)
                    image.paste(view, (x, y + 4))
                with np.load(trial_dir / "encoders.npz", allow_pickle=False) as data:
                    fingers = data["q_arrival_hist"][:, 7:] * 1000
                values = "  ".join(f"{left:.2f}/{right:.2f}" for left, right in fingers)
                draw.text((x, y + 192), "Finger ticks in mm, left/right", font=FONT, fill="#1b2e37")
                draw.text((x, y + 213), values, font=FONT, fill="#1b2e37")
        image.save(root / f"panel-{pos // 5 + 1:02}.png")
    paths = ["audit/blind-arrivals-key.json"] + [
        str(p.relative_to(folder)) for p in sorted(root.glob("panel-*.png"))
    ]
    write(folder / "audit/blind-arrivals-input.json", seal(folder, paths))


def publish_arrivals(folder, reviewed):
    key = read(folder / "audit/blind-arrivals-key.json")
    verify(folder, read(folder / "audit/blind-arrivals-input.json"))
    labels = [line.split(maxsplit=2) for line in reviewed.read_text().splitlines() if line.strip()]
    if len(labels) != len(key) or any(
        len(row) != 3 or int(row[0]) != i or row[1] not in ("comparable", "shifted", "unreadable")
        for i, row in enumerate(labels, 1)
    ):
        raise ValueError("Arrival review must contain one ordered status and reason per panel row")
    write(folder / "audit/arrival-review-receipt.json", dict(
        review=str(reviewed.relative_to(folder)), sha256=digest(reviewed), review_count=len(key),
        input_sha256=digest(folder / "audit/blind-arrivals-input.json"),
    ))


def arrival_labels(folder):
    receipt = read(folder / "audit/arrival-review-receipt.json")
    verify(folder, {"audit/blind-arrivals-input.json": receipt["input_sha256"],
                    receipt["review"]: receipt["sha256"]})
    verify(folder, read(folder / "audit/blind-arrivals-input.json"))
    key = read(folder / "audit/blind-arrivals-key.json")
    labels = [line.split(maxsplit=2) for line in (folder / receipt["review"]).read_text().splitlines()
              if line.strip()]
    return {tuple(sorted(pair)): (status, reason)
            for pair, (_, status, reason) in zip(key, labels, strict=True)}


def terminal_paths(folder):
    return folder / "scoring/blind-review/labels.txt"


def stage_terminal(folder):
    arrival_labels(folder)
    pool_review.stage(folder)
    scoring = folder / "scoring"
    files = ["blind-review-key.json"] + [
        str(p.relative_to(scoring)) for p in sorted((scoring / "blind-review").glob("panel-*.png"))
    ]
    write(scoring / "blind-review-input.json", seal(scoring, files))


def terminal_labels(folder, sessions):
    scoring = folder / "scoring"
    verify(scoring, read(scoring / "blind-review-input.json"))
    receipt = read(scoring / "review-receipt.json")
    verify(scoring, {"blind-review/labels.txt": receipt["review_sha256"],
                     "blind-review-key.json": receipt["key_sha256"]})
    verify(scoring / "blind-review", receipt["panel_sha256"])
    ids = read(scoring / "blind-review-key.json")
    if receipt["review_count"] != len(ids) or set(ids) != {
        j["trial_id"] for s in sessions for j in s["jobs"]
    }:
        raise ValueError("Terminal review differs from the collection manifest")
    result = {}
    labels = [line.split(maxsplit=2)[1] for line in terminal_paths(folder).read_text().splitlines()
              if line.strip()]
    for tid, label in zip(ids, labels, strict=True):
        if read(folder / "trials" / tid / "labels.json") != {"visual_seat": label}:
            raise ValueError(f"Public label mismatches its review for {tid}")
        result[tid] = label
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("qualification", "confirmation", "train", "development", "locked"))
    parser.add_argument("action", choices=("arrivals", "publish-arrivals", "terminal", "publish-terminal"))
    args = parser.parse_args()
    folder = stage_root(args.stage)
    if args.stage == "locked" and not (OUT / "models/selection.json").is_file():
        raise ValueError("Locked observations remain sealed through checkpoint selection")
    manifest, sessions = load_stage(folder)
    completed(folder, sessions)
    if args.action == "arrivals":
        stage_arrivals(folder, manifest, sessions)
    elif args.action == "publish-arrivals":
        publish_arrivals(folder, folder / "audit/blind-arrivals/labels.txt")
    elif args.action == "terminal":
        stage_terminal(folder)
    else:
        verify(folder / "scoring", read(folder / "scoring/blind-review-input.json"))
        pool_review.publish(folder, terminal_paths(folder))
        terminal_labels(folder, sessions)


if __name__ == "__main__":
    record_command(OUT, [PYTHON, "-m", "training.guide_reversal.review", *sys.argv[1:]])
    main()
