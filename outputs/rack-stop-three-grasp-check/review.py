"""Assemble anonymous RGB review sheets and score the specified grasp policies."""
import csv
import itertools
import json
import random
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent
PROTOCOL = json.loads((OUT / "protocol.json").read_text())
OFFSETS = PROTOCOL["grasp_offsets_mm"]
PLAN = PROTOCOL["hypothesized_winners"]


def panel(folders):
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    tags = ("lift-wrist", "arrival-wrist", "settled-nest", "settled-outcome")
    names = ("Lift wrist", "Arrival wrist", "Settled workspace", "Settled far-end RGB")
    for base in range(0, len(folders), 6):
        group = folders[base:base + 6]
        image = Image.new("RGB", (1016, 28 + 165 * len(group)), "#f7f7f2")
        draw = ImageDraw.Draw(image)
        for j, name in enumerate(names):
            draw.text((39 + 244 * j, 5), name, font=font, fill="#1b2e37")
        for row, d in enumerate(group):
            y = 28 + row * 165
            draw.text((6, y+9), str(base + row + 1), font=font, fill="#1b2e37")
            for j, tag in enumerate(tags):
                file = d / f"{tag}.png"
                if not file.is_file():
                    continue
                with Image.open(file) as frame:
                    if tag == "settled-outcome":
                        frame = frame.crop((400, 350, 883, 666))
                    frame.thumbnail((240, 161), Image.Resampling.LANCZOS)
                    image.paste(frame, (39 + 244*j + (240-frame.width)//2, y))
        image.save(OUT / f"review-{base // 6 + 1}.jpg", quality=95)


def visible_conditions(folder):
    full = cv2.imread(str(folder / "start-workspace.png"))
    hsv = cv2.cvtColor(full[325:590, 285:655], cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 65, 38), (90, 255, 255))
    green_contours, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    green_area = max((cv2.contourArea(c) for c in green_contours), default=0.)
    stop = green_area > 150

    nest = cv2.imread(str(folder / "start-nest.png"))
    hsv = cv2.cvtColor(nest, cv2.COLOR_BGR2HSV)
    steel = cv2.inRange(hsv, (85, 25, 30), (125, 180, 220))
    steel_contours, _ = cv2.findContours(steel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, w, h = cv2.boundingRect(max(steel_contours, key=cv2.contourArea))
    brass = cv2.inRange(hsv[y:y+h, x:x+w], (20, 48, 65), (40, 255, 255))
    brass_contours, _ = cv2.findContours(brass, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = cv2.moments(max(brass_contours, key=cv2.contourArea))
    near = m["m01"] / m["m00"] / h - .5 > -.061751496049180316
    return stop, "near" if near else "far"


def settled_grid(folders, rows):
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
    bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    cells = ("free-near", "free-far", "stop-near", "stop-far")
    names = ("No stop, near lip", "No stop, far lip", "Stop present, near lip", "Stop present, far lip")
    index = {(r["trial"].rsplit("-r", 1)[0], r["grasp_offset_mm"]): (folder, r)
             for folder, r in zip(folders, rows) if r["repeat"] == 1}
    if len(index) != len(cells) * len(OFFSETS):
        return
    board = Image.new("RGB", (1016, 846), "#f6f6f2")
    draw = ImageDraw.Draw(board)
    draw.text((16, 9), "Fixture A · first matched block · RGB after withdrawal", font=bold, fill="#1b2e37")
    for col, offset in enumerate(OFFSETS):
        draw.text((274 + 248 * col, 41), f"{offset:+d} mm command", font=font, fill="#1b2e37")
    for row, (cell, name) in enumerate(zip(cells, names)):
        y = 68 + 193 * row
        draw.text((13, y + 23), name, font=font, fill="#1b2e37")
        for col, offset in enumerate(OFFSETS):
            folder, result = index[cell, offset]
            x = 267 + 248 * col
            path = folder / "settled-outcome.png"
            if path.exists():
                with Image.open(path) as image:
                    image = image.crop((410, 180, 887, 670))
                    image.thumbnail((244, 157), Image.Resampling.LANCZOS)
                    board.paste(image, (x + (244 - image.width)//2, y))
            label = result["terminal_rgb"].capitalize()
            draw.text((x + (244 - draw.textlength(label, font=font))/2, y + 160), label, font=bold if result["confirmed_seat"] else font, fill="#1b2e37")
    board.save(OUT / "settled-grid.jpg", quality=96)


def score(folders, labels):
    rows = []
    for i, d in enumerate(folders, start=1):
        r = json.loads((d / "receipt.json").read_text())
        lift_rgb, arrival_rgb, terminal = labels[str(i)]
        r.update(lift_rgb=lift_rgb, arrival_rgb=arrival_rgb, terminal_rgb=terminal)
        r["confirmed_lift"] = r["lifted_encoder"] and lift_rgb == "held"
        r["confirmed_arrival"] = r.get("arrived_encoder", False) and arrival_rgb == "held"
        r["confirmed_seat"] = r.get("released", False) and terminal == "seated"
        r["review_id"] = i
        stop, lip = visible_conditions(d)
        r["visible_stop"] = stop
        r["visible_lip"] = lip
        target = -12 if lip == "near" else 12
        r["rigid_choice"] = target
        r["stop_aware_choice"] = min(OFFSETS, key=lambda a: abs(a - (24 if stop else 0) - target))
        rows.append(r)

    with (OUT / "reviewed-results.csv").open("w", newline="") as file:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    settled_grid(folders, rows)
    cells = {}
    for r in rows:
        key = ("stop" if r["stop_present"] else "free") + "-" + r["lip"]
        cells.setdefault((r["repeat"], key), []).append(r)
    print("CLEAN SEATS", {key: sorted(r["grasp_offset_mm"] for r in rr if r["confirmed_seat"]) for key, rr in sorted(cells.items())})
    if not all(len(rr)==len(OFFSETS) for rr in cells.values()):
        return
    expected = [r for (_,key), rr in cells.items() for r in rr if r["grasp_offset_mm"] == PLAN[key]]
    print("Expected choices", sum(r["confirmed_seat"] for r in expected), len(expected))
    for field in ("rigid_choice", "stop_aware_choice"):
        selected = [r for rr in cells.values() for r in rr if r["grasp_offset_mm"] == r[field]]
        print(field, sum(r["confirmed_seat"] for r in selected), len(cells))
    for field, keys in ((None, (None,)), ("lip", ("near", "far")), ("stop_present", (False, True))):
        best = max(
            sum(r["confirmed_seat"] for r in rows if r["grasp_offset_mm"] == rule[r.get(field)])
            for result in itertools.product(OFFSETS, repeat=len(keys))
            for rule in [dict(zip(keys, result))]
        )
        print(field or "constant", best, len(cells))


if __name__ == "__main__":
    folders = sorted(file.parent for file in (OUT / "trials").glob("*/receipt.json"))
    random.Random(46082).shuffle(folders)
    panel(folders)
    (OUT / "review-key.json").write_text(json.dumps([d.name for d in folders], indent=2))
    if (OUT/"rgb-labels.json").exists():
        score(folders, json.loads((OUT/"rgb-labels.json").read_text()))
