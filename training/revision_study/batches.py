"""Resolve a frozen schedule once. Only the forward tuple reaches a student."""
from dataclasses import dataclass
from time import perf_counter

import torch

from .contracts import (Hand, Lift, Start, TeacherCross, command, image, load_start, load_supervision,
                        check, RGB)
from .teacher_cache import TeacherCache

TRANSFORM = "canonical-v1:128:public-crops:float32:no-augmentation"


@dataclass(frozen=True)
class Batch:
    inputs: tuple
    nest: torch.Tensor
    code: torch.Tensor
    soft: torch.Tensor
    lift_code: torch.Tensor
    lift_observed: torch.Tensor
    transport: torch.Tensor


def chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


class Examples:
    """Materialize only scheduled train/development rows, never a confirmation directory."""

    @torch.no_grad()
    def __init__(self, data, teacher, rows, split):
        started = perf_counter()
        self.split = split
        self.teacher = teacher
        self.data = data
        if split not in ("train", "development") or not rows:
            raise ValueError("No supported examples for declared split")
        self.starts: dict[str, Start] = {}
        self.hands: dict[str, Hand] = {}
        self.lifts: dict[str, Lift] = {}
        self.nests = {}
        self.features = {}
        self.targets = {}
        pairs = {}
        for row in rows:
            pid, nid = row["pickup_id"], row["nest_id"]
            p, n = data.pickups[pid], data.nests[nid]
            if (row["teacher_digest"] != teacher.digest or p.split != split or n.split != split
                    or p.stratum != n.stratum):
                raise ValueError("Teacher, split or convention mismatch")
            pairs[pid, nid] = None
            if pid not in self.starts:
                self.starts[pid] = load_start(p.folder, p.goal, n.folder)
                self.hands[pid], self.lifts[pid] = load_supervision(p.folder)
                self.nests[nid] = self.starts[pid].nest_crop
            if nid not in self.nests:
                self.nests[nid] = image(n.folder / "prepickup-nest-crop.png")
                check(self.nests[nid], RGB, unit=True)
        for ids in chunks(list(self.starts), 16):
            starts = [self.starts[i] for i in ids]
            lifts = [self.lifts[i] for i in ids]
            base = teacher.base
            z = base.encode_start(*(torch.stack([getattr(s, k) for s in starts])
                                    for k in ("ws_pickup", "wr_start", "q_start", "tip_start")))
            cmd = torch.stack([command(data.pickups[i].command) for i in ids])
            pred = base.rollout(z, cmd, torch.stack([s.carry_goal for s in starts]))
            transport = pred["logit_lift"].sigmoid() * pred["logit_arr"].sigmoid()
            wrist = torch.stack([x.hand.wrist for x in lifts])
            observed = base.encode_lift(wrist, torch.stack([x.q for x in lifts]), torch.stack([x.tip for x in lifts]))
            lift_code = teacher.reader(wrist, torch.stack([x.hand.fingers for x in lifts]))
            for j, pid in enumerate(ids):
                self.features[pid] = z[j], pred["z_lift"][j], cmd[j], lift_code[j], observed[j], transport[j]
        cache = TeacherCache(teacher)
        for group in chunks(list(pairs), 64):
            code, logit = cache.query_many(
                [f"{data.pickups[i].source}/{i}" for i, _ in group],
                [f"{data.nests[j].source}/{j}" for _, j in group],
                torch.stack([self.hands[i].wrist for i, _ in group]),
                torch.stack([self.hands[i].fingers for i, _ in group]),
                torch.stack([self.nests[j] for _, j in group]), TRANSFORM)
            for k, key in enumerate(group):
                self.targets[key] = TeacherCross(code[k:k+1], logit[k:k+1])
        self.cost = dict(split=split, scheduled=len(rows), distinct_crosses=cache.misses,
                         reused=len(rows)-cache.misses, base_rollouts=len(self.starts),
                         lift_reads=len(self.starts), teacher_batches=(cache.misses+63)//64,
                         preparation_seconds=perf_counter()-started)

    def batch(self, rows, device):
        ids = [r["pickup_id"] for r in rows]
        starts = [self.starts[i] for i in ids]
        def stack(values):
            return torch.stack(list(values)).to(device)
        z, zl, cmd, cl, observed, transport = map(stack, zip(*(self.features[i] for i in ids)))
        ws, wr, q, goal = (stack(getattr(s, k) for s in starts)
                           for k in ("ws_pickup", "wr_start", "q_start", "carry_goal"))
        targets = [self.targets[r["pickup_id"], r["nest_id"]] for r in rows]
        return Batch((ws, wr, q, z, zl, cmd, goal), stack(self.nests[r["nest_id"]] for r in rows),
                     stack(x.code[0] for x in targets), stack(x.logit for x in targets).sigmoid(),
                     cl, observed, transport)

    @torch.no_grad()
    def parity(self):
        """Two distinct training crops. Independently compose the frozen scorer."""
        if self.split != "train":
            raise ValueError("Training-only check")
        checked = []
        for (pid, nid), target in self.targets.items():
            if any(torch.equal(self.nests[nid], self.nests[x["nest_id"]]) for x in checked):
                continue
            hand = self.hands[pid]
            code = self.teacher.reader(hand.wrist[None], hand.fingers[None])
            head = self.teacher.head
            v = head.fixture(self.nests[nid][None])
            logit = head.scorer(code, v).flatten()
            torch.testing.assert_close(logit, target.logit, rtol=0, atol=1e-5)
            torch.testing.assert_close(code, target.code, rtol=0, atol=1e-5)
            mm = self.data.pickups[pid].command
            checked.append(dict(pickup_id=pid, nest_id=nid, command_mm=mm,
                                normalized=self.features[pid][2].item(), code=code.tolist(),
                                teacher_logit=logit.item(), soft_target=logit.sigmoid().item(),
                                max_logit_error=(logit-target.logit).abs().item()))
            if len(checked) == 2:
                return checked
        raise ValueError("Need two distinct training nest crops")
