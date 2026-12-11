"""Blind review of every matched arrival and terminal placement."""
import argparse
import random

import numpy as np
from PIL import Image, ImageDraw

from training.guide_reversal.review import (
    FONT, arrival_labels, completed, pool_review, publish_arrivals, stage_terminal, terminal_labels, terminal_paths,
)
from training.guide_reversal.physical import cells, collect_rows, comparable
from training.world_model.dataset import WRIST_HAND_CROP_FRAC

from .common import DEEP_HOLDS, OUT, SETTINGS, WINNERS, log, read, seal, verify, write
from .protocol import THRESHOLDS, load_stage


def stage_arrivals(folder, manifest, sessions):
    pairs = []
    for session in sessions:
        lookup = {(j["setting"], j["grasp_offset_mm"]): j["trial_id"] for j in session["jobs"]}
        for hold in sorted({hold for _, hold in lookup}):
            pairs.append([lookup["OI", hold], lookup["IO", hold]])
    rng = random.Random(manifest["randomization_seed"] + 33151)
    rng.shuffle(pairs)
    pairs = [rng.sample(pair, 2) for pair in pairs]
    dest = folder/"audit/blind-arrivals"
    dest.mkdir()
    write(folder/"audit/blind-arrivals-key.json", pairs)
    for start in range(0, len(pairs), 5):
        batch = pairs[start:start+5]
        image = Image.new("RGB", (1090, len(batch)*239), "#f7f7f2")
        draw = ImageDraw.Draw(image)
        for i, pair in enumerate(batch):
            y = i*239
            draw.text((12,y+10), f"{start+i+1:02}", font=FONT, fill="#1b2e37")
            for x,tid in zip((62,580),pair,strict=True):
                source = folder/"trials"/tid
                with Image.open(source/"arrival-wrist.png") as wrist:
                    bounds = [round(f*d) for f,d in zip(WRIST_HAND_CROP_FRAC, wrist.size*2, strict=True)]
                    crop = wrist.crop(bounds)
                    crop.thumbnail((484,185), Image.Resampling.LANCZOS)
                    image.paste(crop,(x,y+4))
                with np.load(source/"encoders.npz",allow_pickle=False) as data:
                    fingers = data["q_arrival_hist"][:,7:]*1000
                ticks = "  ".join(f"{left:.2f}/{right:.2f}" for left,right in fingers)
                draw.text((x,y+192),"Finger ticks in mm, left/right",font=FONT,fill="#1b2e37")
                draw.text((x,y+213),ticks,font=FONT,fill="#1b2e37")
        image.save(dest/f"panel-{start//5+1:02}.png")
    names=["audit/blind-arrivals-key.json", *[str(p.relative_to(folder)) for p in sorted(dest.glob("panel-*.png"))]]
    write(folder/"audit/blind-arrivals-input.json",seal(folder,names))


def join(stage, folder, manifest, sessions):
    rows = collect_rows(folder,manifest,sessions,terminal_labels(folder,sessions))
    matches = arrival_labels(folder)
    blocks = []
    holds = DEEP_HOLDS
    for (ident,_,_), settings in sorted(cells(rows).items()):
        outcomes = {setting:{str(h):settings[setting][h]["label"] for h in holds} for setting in SETTINGS}
        checks = {str(h):comparable(settings["OI"][h],settings["IO"][h],matches) for h in holds}
        target = {s:{str(h):"seated" if h==WINNERS[s] else "missed" for h in holds} for s in SETTINGS}
        blocks.append(dict(session_id=ident,outcomes=outcomes,arrival_matching=checks,
                           physical_support=outcomes==target and all(c["comparable"] for c in checks.values())))
    arrived=sum(row["arrived"] for row in rows)
    readable=sum(row["label"]!="unknown" for row in rows)
    support=sum(block["physical_support"] for block in blocks)
    passed=(arrived >= THRESHOLDS["train_arrived"] and readable >= THRESHOLDS["train_readable"]
            if stage=="deep_train" else support>=THRESHOLDS["physical_blocks"])
    result=dict(passed=passed,arrived=arrived,readable=readable,physical_blocks=support,blocks=blocks,trials=rows,
                receipts=seal(folder,["audit/arrival-review-receipt.json","scoring/review-receipt.json",
                                      "manifest.sha256.json"]))
    write(OUT/"results"/f"{stage}.json",result)
    print({k:v for k,v in result.items() if k not in ("blocks","trials","receipts")},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("deep_train","dev_deep"))
    parser.add_argument("action",choices=("arrivals","publish-arrivals","terminal","publish-terminal","join"))
    args=parser.parse_args()
    log("review")
    folder, manifest, sessions=load_stage(args.stage)
    completed(folder,sessions)
    if not hasattr(pool_review,"stage"):
        raise RuntimeError("Expected the production pool scorer")
    if args.action=="arrivals":
        stage_arrivals(folder,manifest,sessions)
    elif args.action=="publish-arrivals":
        publish_arrivals(folder,folder/"audit/blind-arrivals/labels.txt")
    elif args.action=="terminal":
        stage_terminal(folder)
    elif args.action=="publish-terminal":
        verify(folder/"scoring",read(folder/"scoring/blind-review-input.json"))
        pool_review.publish(folder,terminal_paths(folder))
        terminal_labels(folder,sessions)
    else:
        join(args.stage,folder,manifest,sessions)
