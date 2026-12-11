"""Rank observed rack and tray holds against shared near/far nest crops."""

import csv
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from training.world_model.dataset import (
    WRIST_HAND_CROP_FRAC, _augment_rgb, _finger_features_seq, _load_rgb,
)
from training.world_model.models import FixtureEncoder, GripReader, SeatingScorer
from training.world_model.train import set_seed

OUT = Path(__file__).resolve().parent
PILOT = OUT.parent
SIDES = ('left', 'right')
LIPS = ('near', 'far')
SEEDS = (0, 1, 2)
EPOCHS = 100
TIE = 1e-7


@dataclass
class Observation:
    trial: str
    group: str
    side: str
    wrist: np.ndarray
    fingers: np.ndarray
    nest: np.ndarray | None = None
    seated: bool | None = None
    visual_key: float | None = None


def load_observations(pool):
    rack = pool == 'pool_b_rack'
    rows = []
    for path in sorted((PILOT / pool / 'trials').glob('*/record.json')):
        record = json.loads(path.read_text())
        if not rack and record['grasp_offset_mm'] != 12:
            continue
        assert record['arrived_encoder']
        folder = path.parent
        wrist_path = folder / 'arrival-wrist.png'
        with np.load(folder / 'encoders.npz', allow_pickle=False) as encoders:
            joints = encoders['q_arrival_hist']
        assert joints.shape == (4, 9)
        side = 'right' if record['carry_goal_pose'][1] > 0 else 'left'
        group = record['matched_hold_group' if rack else 'session_group']
        row = Observation(folder.name, group, side, _load_rgb(wrist_path, WRIST_HAND_CROP_FRAC),
                          _finger_features_seq(joints))
        if rack:
            nest_path = folder / 'prepickup-nest-crop.png'
            row.nest = _load_rgb(nest_path)
            label = json.loads((folder / 'labels.json').read_text())['visual_seat']
            assert label in ('seated', 'missed')
            row.seated = label == 'seated'
            # Calibrated crop x increases in world x. The near lip is the positive-x stop.
            hsv = cv2.cvtColor(cv2.imread(str(nest_path)), cv2.COLOR_BGR2HSV)
            _, xs = np.nonzero(cv2.inRange(hsv, (15, 120, 110), (45, 255, 255)))
            assert len(xs) > 500
            row.visual_key = float(np.median(xs))
            assert abs(row.visual_key - 192) >= 10
        else:
            hsv = cv2.cvtColor(cv2.imread(str(wrist_path)), cv2.COLOR_BGR2HSV)
            ys, _ = np.nonzero(cv2.inRange(hsv, (12, 60, 85), (20, 255, 255)))
            row.visual_key = float(np.quantile(ys, .99))
        rows.append(row)
    return rows


def organize(b, a):
    groups = defaultdict(dict)
    for row in b:
        lip = 'near' if row.visual_key > 192 else 'far'
        assert lip not in groups[row.group]
        groups[row.group][lip] = row
    by_winner = defaultdict(list)
    for group, pair in sorted(groups.items()):
        assert set(pair) == set(LIPS)
        assert pair['near'].side == pair['far'].side
        signature = tuple(lip for lip in LIPS if pair[lip].seated)
        by_winner[(pair['near'].side, signature)].append(group)
    assert len(groups) == 12
    assert all(len(by_winner[side, sig]) == 2 for side, sig in product(SIDES, [(), ('near',), ('far',)]))
    trays = {}
    for side in SIDES:
        clips = sorted((r for r in a if r.side == side), key=lambda r: r.visual_key)
        assert len(clips) == 3 and len({r.group for r in clips}) == 1
        assert clips[1].visual_key - clips[0].visual_key < 5
        assert clips[2].visual_key - clips[1].visual_key > 100
        trays[side] = ([clips[2]], clips[:2])
    return groups, by_winner, trays


def variance_hinge(code):
    return F.relu(0.5 - torch.sqrt(code.var(dim=0, unbiased=False) + 1e-4)).mean()


def fit(train, device, seed):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    reader = GripReader().to(device)
    fixture = FixtureEncoder().to(device)
    scorer = SeatingScorer().to(device)
    no_grip_fixture, no_grip_scorer = deepcopy(fixture), deepcopy(scorer)
    grip_opt = torch.optim.AdamW([*reader.parameters(), *fixture.parameters(), *scorer.parameters()],
                                lr=1e-3, weight_decay=1e-4)
    no_grip_opt = torch.optim.AdamW([*no_grip_fixture.parameters(), *no_grip_scorer.parameters()],
                                   lr=1e-3, weight_decay=1e-4)
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=5e-5)
                  for opt in (grip_opt, no_grip_opt)]
    labels = torch.tensor([[r.seated] for r in train], dtype=torch.float32, device=device)
    pos_weight = ((len(train) - labels.sum()) / labels.sum()).clamp(1, 6)
    fingers = torch.from_numpy(np.stack([r.fingers for r in train])).to(device)
    for _ in range(EPOCHS):
        wrist = torch.from_numpy(np.stack([_augment_rgb(r.wrist, rng, strong_color_scale=True)
                                           for r in train])).to(device)
        nest = torch.from_numpy(np.stack([_augment_rgb(r.nest, rng, strong_color_scale=True)
                                          for r in train])).to(device)
        c, v = reader(wrist, fingers), fixture(nest)
        n_v = no_grip_fixture(nest)
        grip_logits = scorer(c, v)
        no_grip_logits = no_grip_scorer(torch.zeros_like(c), n_v)
        grip_loss = (F.binary_cross_entropy_with_logits(grip_logits, labels, pos_weight=pos_weight)
                     + .15 * (variance_hinge(c) + variance_hinge(v)))
        no_grip_loss = (F.binary_cross_entropy_with_logits(no_grip_logits, labels, pos_weight=pos_weight)
                        + .15 * variance_hinge(n_v))
        for opt, loss, scheduler in zip((grip_opt, no_grip_opt), (grip_loss, no_grip_loss), schedulers):
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt.param_groups[0]['params'], 5.)
            opt.step()
            scheduler.step()
    modules = (reader, fixture, scorer, no_grip_fixture, no_grip_scorer)
    return tuple(m.requires_grad_(False).eval() for m in modules)


@torch.inference_mode()
def score(modules, candidates, nests, device):
    reader, fixture, scorer, no_grip_fixture, no_grip_scorer = modules
    wrist = torch.from_numpy(np.stack([r.wrist for r in candidates])).to(device)
    fingers = torch.from_numpy(np.stack([r.fingers for r in candidates])).to(device)
    crops = torch.from_numpy(np.stack([r.nest for r in nests])).to(device)
    c = reader(wrist, fingers)
    v = fixture(crops)
    nc, nv = len(c), len(v)
    grid_c = c.repeat_interleave(nv, dim=0)
    grip_p = scorer(grid_c, v.repeat(nc, 1)).sigmoid().reshape(nc, nv)
    no_grip_v = no_grip_fixture(crops)
    no_grip_p = no_grip_scorer(torch.zeros_like(c[:1]).expand(nv, -1), no_grip_v).sigmoid().flatten()
    return {'grip': grip_p.cpu().numpy(),
            'no_grip': no_grip_p.expand(nc, nv).cpu().numpy()}


def compare(modules, candidate_sets, near_pair, far_pair, device, tags):
    first, second = candidate_sets
    crops = [pair[lip] for lip in LIPS for pair in (near_pair, far_pair)]
    predictions = score(modules, first + second, crops, device)
    rows = []
    for model, matrix in predictions.items():
        first_p = matrix[:len(first)].astype(float).mean(axis=0)
        second_p = matrix[len(first):].astype(float).mean(axis=0)
        delta = first_p - second_p
        rows.append(dict(tags, model=model,
                         near_margin=float(delta[:2].mean()), far_margin=float(-delta[2:].mean()),
                         candidate_a=[r.trial for r in first], candidate_b=[r.trial for r in second],
                         nest_trials=[r.trial for r in crops],
                         candidate_a_scores=first_p.tolist(), candidate_b_scores=second_p.tolist()))
    return rows


def summarize(rows):
    bins = defaultdict(list)
    for row in rows:
        bins[(row['source'], row['side'], row['model'])].append(row)
    report = []
    for (source, side, model), subset in sorted(bins.items()):
        near = np.array([row['near_margin'] for row in subset])
        far = np.array([row['far_margin'] for row in subset])
        report.append(dict(source=source, side=side, model=model, n=len(subset),
                           correct_near=int((near > TIE).sum()), correct_far=int((far > TIE).sum()),
                           correct_reversals=int(((near > TIE) & (far > TIE)).sum()),
                           wrong_way_reversals=int(((near < -TIE) & (far < -TIE)).sum()),
                           tied_near=int((abs(near) <= TIE).sum()), tied_far=int((abs(far) <= TIE).sum()),
                           median_near_margin_pp=float(np.median(near)*100),
                           median_far_margin_pp=float(np.median(far)*100)))
    return report


def main():
    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rack, tray = (load_observations(pool) for pool in ('pool_b_rack', 'pool_a_tray'))
    groups, winners, trays = organize(rack, tray)
    rows, split_records = [], []
    for near_idx, far_idx in product(range(2), repeat=2):
        fold = f'{near_idx}{far_idx}'
        test_groups = {side: (winners[side, ('near',)][near_idx], winners[side, ('far',)][far_idx])
                       for side in SIDES}
        held_out = {g for pair in test_groups.values() for g in pair}
        train = [row for row in rack if row.group not in held_out]
        assert len(train) == 16 and len(held_out) == 4
        split_records.append(dict(fold=fold, train_groups=sorted({r.group for r in train}),
                                  test_groups=test_groups))
        for seed in SEEDS:
            modules = fit(train, device, seed)
            for side, (near_id, far_id) in test_groups.items():
                near_pair, far_pair = groups[near_id], groups[far_id]
                tags = dict(fold=fold, seed=seed, side=side)
                for source_lip in LIPS:
                    rows.extend(compare(modules, ([near_pair[source_lip]], [far_pair[source_lip]]),
                                        near_pair, far_pair, device,
                                        dict(tags, source='rack', wrist_source=source_lip)))
                rows.extend(compare(modules, trays[side], near_pair, far_pair, device,
                                    dict(tags, source='tray', wrist_source='open_tabletop')))
            print(f'Finished fold {fold}, seed {seed}', flush=True)

    report = dict(device=str(device), seeds=SEEDS, epochs=EPOCHS, splits=split_records,
                  training_inputs=['arrival-wrist RGB', 'finger encoder history', 'pre-pickup nest RGB'],
                  labels='existing visual seating review', tie_epsilon=TIE,
                  tray_selection={side: [r.trial for subset in trays[side] for r in subset] for side in SIDES},
                  summary=summarize(rows))
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    with (OUT / 'scores.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
