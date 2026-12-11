"""Prepare shuffled, anonymous settled RGB panels and attach sealed reviews."""
import argparse
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont
import numpy as np

from plan import digest, read, write
from training.rack_skills import workspace_camera

CAMERA = workspace_camera(1280, 960)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)


def stage(root):
    scoring = root / "scoring"
    review = scoring / "blind-review"
    if review.exists():
        raise FileExistsError(review)
    records = sorted((root / "trials").glob("*/record.json"))
    assert len(records) == read(root / "manifest.json")["count"]
    order = [record.parent.name for record in records]
    random.Random(read(root / "manifest.json")["randomization_seed"] + 784209).shuffle(order)
    review.mkdir()
    write(scoring / "blind-review-key.json", order)
    for pos in range(0, len(order), 5):
        ids = order[pos:pos + 5]
        canvas = Image.new("RGB", (1230, 36 + len(ids) * 241), "#f7f7f2")
        draw = ImageDraw.Draw(canvas)
        for x, label in ((51, "Settled far-end"), (466, "Settled workspace crop"),
                         (850, "Settled workspace")):
            draw.text((x, 6), label, font=FONT, fill="#1b2e37")
        for index, id_ in enumerate(ids, start=pos + 1):
            folder = scoring / id_
            goal = read(root / "trials" / id_ / "record.json")["carry_goal_pose"]
            with Image.open(folder / "settled-outcome.png") as image:
                end = image.crop((354, 160, 893, 675))
            with Image.open(folder / "settled-workspace.png") as image:
                u, v = CAMERA.project(np.r_[goal[:2], .01]).astype(int)
                close = image.crop((u - 165, v - 189, u + 165, v + 110))
                full = image.copy()
            y = 36 + (index - pos - 1) * 241
            draw.text((6, y + 8), str(index), font=FONT, fill="#1b2e37")
            for x, img, width in ((51, end, 407), (466, close, 376), (850, full, 375)):
                img.thumbnail((width, 233), Image.Resampling.LANCZOS)
                canvas.paste(img, (x + (width - img.width) // 2, y))
        canvas.save(review / f"panel-{pos // 5 + 1:02}.png", compress_level=2)


def publish(root, reviewed):
    scoring = root / "scoring"
    lines = [line.split(maxsplit=2) for line in reviewed.read_text().splitlines() if line.strip()]
    ids = read(scoring / "blind-review-key.json")
    assert [int(line[0]) for line in lines] == list(range(1, len(ids) + 1))
    assert all(len(line) == 3 and line[1] in ("seated", "missed", "unknown") for line in lines)
    receipt = scoring / "review-receipt.json"
    panel_hashes = {p.name: digest(p) for p in (scoring / "blind-review").glob("panel-*.png")}
    assert len(panel_hashes) == (len(ids) + 4) // 5
    write(receipt, dict(review_sha256=digest(reviewed), key_sha256=digest(scoring / "blind-review-key.json"),
                        panel_sha256=panel_hashes, review_count=len(ids), scoring_views=2))
    for trial, (_, label, _) in zip(ids, lines, strict=True):
        write(root / "trials" / trial / "labels.json", {"visual_seat": label})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--publish", type=Path)
    options = parser.parse_args()
    if options.publish is None:
        stage(options.dataset)
    else:
        publish(options.dataset, options.publish)
