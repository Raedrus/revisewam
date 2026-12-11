"""Inspect frozen scores and the corresponding RGB holds, with no parameter updates."""
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from training.world_model.dataset import (
    WRIST_HAND_CROP_FRAC, PoolADataset, PoolBDataset, group_split_ids,
)
from training.world_model.models import FixtureEncoder, GripReader, SeatingScorer

OUT = Path(__file__).resolve().parent
PILOT = OUT.parent


def read(path):
    return json.loads(path.read_text())


def orange_extent(wrist_path):
    """Approximate visual feature for diagnostic comparison, never used by R."""
    hsv = cv2.cvtColor(cv2.imread(str(wrist_path)), cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (12, 60, 85), (20, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    _, y, _, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return [y, y+h-1]


def img(path):
    frame = Image.open(path).convert("RGB")
    w, h = frame.size
    x0,y0,x1,y1 = WRIST_HAND_CROP_FRAC
    return frame.crop((round(x0*w),round(y0*h),round(x1*w),round(y1*h)))


def review(matches, b_meta):
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
    for part in range(2):
        rows = matches[part*9:part*9+9]
        sheet = Image.new("RGB", (856, 48+len(rows)*161), "#f6f6f2")
        draw = ImageDraw.Draw(sheet)
        draw.text((12,6),"Frozen reader · exact wrist crop shown before resizing",font=bold,fill="#1b2e37")
        draw.text((260,28),"Tray arrival",font=font,fill="#1b2e37")
        draw.text((584,28),"Reader's nearest rack arrival",font=font,fill="#1b2e37")
        for i, row in enumerate(rows):
            y=48+i*161
            a_id, b_id = row["tray_trial"], row["nearest_rack_trial"]
            draw.text((12,y+14),a_id[:8],font=bold,fill="#1b2e37")
            text = f'{row["grasp_offset_mm"]:+d} mm · {row["stop_condition"]}'
            draw.text((12,y+36),text,font=font,fill="#1b2e37")
            draw.text((12,y+59),f'Rack ref {b_id[:8]}',font=font,fill="#1b2e37")
            for col, (pool, key) in enumerate((("pool_a_tray",a_id),("pool_b_rack",b_id))):
                frame=img(PILOT/pool/"trials"/key/"arrival-wrist.png")
                frame.thumbnail((320,149))
                sheet.paste(frame,(260+col*324,y))
        sheet.save(OUT/f"cross-pool-review-{part+1}.jpg",quality=95)


@torch.no_grad()
def run():
    checkpoint=torch.load(OUT/"reader_bundle.pt",map_location="cpu",weights_only=True)
    cfg=checkpoint["config"]
    reader=GripReader(c_dim=cfg["c_dim"]).requires_grad_(False).eval()
    fixture=FixtureEncoder(v_dim=cfg["v_dim"]).requires_grad_(False).eval()
    scorer=SeatingScorer(c_dim=cfg["c_dim"],v_dim=cfg["v_dim"],use_base_z=False).requires_grad_(False).eval()
    for key, mod in (("reader",reader),("fixture_enc",fixture),("scorer",scorer)):
        mod.load_state_dict(checkpoint[key])

    pool_a=PoolADataset(PILOT/"pool_a_tray",augment=False)
    all_b=PoolBDataset(PILOT/"pool_b_rack",augment=False)
    _, groups=group_split_ids(all_b.groups,val_frac=cfg["val_frac"],seed=checkpoint["seed"])
    dev=PoolBDataset(PILOT/"pool_b_rack",split_groups=groups,augment=False)
    a=next(iter(DataLoader(pool_a,batch_size=len(pool_a))))
    b=next(iter(DataLoader(dev,batch_size=len(dev))))
    a_c=reader(a["wr_arr"],a["finger_arr"])
    b_c=reader(b["wr_arr"],b["finger_arr"])
    v=fixture(b["nest_crop"])

    def score_grid(c):
        holds, nests = len(c),len(v)
        c_rep = c[:,None,:].expand(holds,nests,-1).reshape(holds*nests,-1)
        v_rep = v[None,:,:].expand(holds,nests,-1).reshape(holds*nests,-1)
        return torch.sigmoid(scorer(c_rep,v_rep)).reshape(holds,nests).numpy()

    a_scores, b_scores=score_grid(a_c),score_grid(b_c)
    # Labels and metadata below organize the post-hoc audit only.
    b_meta={key:read(PILOT/"pool_b_rack"/"trials"/key/"audit_meta.json") for key in b["trial_id"]}
    near_cols=[i for i,key in enumerate(b["trial_id"]) if b_meta[key]["lip"]=="near"]
    far_cols=[i for i,key in enumerate(b["trial_id"]) if b_meta[key]["lip"]=="far"]
    labels=b["seat_label"].flatten().numpy().astype(int)
    diag=np.diag(b_scores)
    expected=read(OUT/"mini_pilot_report.json")["cross_pool_tray_to_rack"]["matches"]
    match_by_id={rec["tray_trial"]:rec for rec in expected}
    rows=[]
    for i,key in enumerate(a["trial_id"]):
        dir_a=PILOT/"pool_a_tray"/"trials"/key
        meta=read(dir_a/"audit_meta.json")
        match=match_by_id[key]
        b_key=match["nearest_rack_trial"]
        rows.append(dict(tray_trial=key, nearest_rack_trial=b_key, side=meta["side"],
                         stop_condition=meta["stop_condition"],grasp_offset_mm=meta["grasp_offset_mm"],
                         tray_rgb_y_extent=orange_extent(dir_a/"arrival-wrist.png"),
                         rack_rgb_y_extent=orange_extent(PILOT/"pool_b_rack"/"trials"/b_key/"arrival-wrist.png"),
                         near_score=float(a_scores[i,near_cols].mean()),far_score=float(a_scores[i,far_cols].mean())))
    with (OUT/"frozen_tray_scores.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summary=dict(dev_sides=dict(Counter(meta["side"] for meta in b_meta.values())),
                 dev_label_counts={"seated":int(labels.sum()),"missed":int(len(labels)-labels.sum())},
                 dev_predicted_seated_at_05=int((diag>=.5).sum()),
                 dev_score_span=[float(diag.min()),float(diag.max())],
                 matched_reference_counts=dict(Counter(row["nearest_rack_trial"] for row in rows)),
                 matched_reference_prepared_commands={r:b_meta[r]["grasp_offset_mm"] for r in set(row["nearest_rack_trial"] for row in rows)},
                 tray_fixed_nest_probability_ranges=np.ptp(a_scores,axis=0).tolist(),
                 tray_fixed_nest_max_probability_range=float(np.ptp(a_scores,axis=0).max()),
                 tray_plus12=[row for row in rows if row["grasp_offset_mm"]==12])
    (OUT/"frozen_diagnostics.json").write_text(json.dumps(summary,indent=2)+"\n")
    review(rows,b_meta)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
